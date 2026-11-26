#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
original_impl.py — оригинальная (scipy-эталонная) реализация
Scalar-Torsion модели. Используется ТОЛЬКО для сравнения с JAX-версией
(см. test_equivalence.py). Оптимизатор (mealpy) и ESR здесь опциональны.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import sympy as sp
from scipy.optimize import brentq
from scipy.integrate import quad
import warnings
import time
import random
import re
from datetime import datetime
from dataclasses import dataclass
import sys
import multiprocessing as mp
import logging

warnings.filterwarnings("ignore")

# ---- опциональные зависимости: не валим импорт, только предупреждаем ----
_HAVE_MEALPY = True
try:
    from mealpy.evolutionary_based.SHADE import OriginalSHADE as SHADE
    from mealpy import FloatVar, Problem
    from mealpy.utils.termination import Termination
    logging.getLogger('mealpy').setLevel(logging.ERROR)
except ImportError:
    _HAVE_MEALPY = False
    warnings.warn("mealpy не установлен — SHADEOptimizer недоступен")

_HAVE_ESR = True
try:
    from esr.fitting.likelihood import Likelihood
    from esr.fitting.sympy_symbols import sympy_locs
    class MSE(Likelihood):
        def __init__(self, runname):
            super().__init__('feynman_I_6_2a.tsv', 'None', runname)
            self.is_mse = True
        def negloglike(self, a, eq_numpy, **kwargs):
            return 0
except ImportError:
    _HAVE_ESR = False
    warnings.warn("ESR не установлен")
    sympy_locs = {}
    # Заглушка, чтобы main() не выдавал NameError
    class MSE:
        def __init__(self, *args, **kwargs): pass


# ========== КОНСТАНТЫ (ACT DR6) ==========
OBS_NS                = 0.9743
OBS_NS_SIGMA          = 0.0034
OBS_R_SIGMA           = 0.019
OBS_AS_LOG            = 3.060
OBS_AS_SIGMA          = 0.011
OBS_RUNNING_NS        = 0.0062
OBS_RUNNING_NS_SIGMA  = 0.0052

TARGET_N  = 60
CHI2_BAD  = 1e15

LAMBDA_MIN_LOG = -20
LAMBDA_MAX_LOG = -3
N_MIN = -0.98
N_MAX = 5
A0_MIN_LOG = np.log10(0.0001)
A0_MAX_LOG = np.log10(20.0)
A1_MIN = -9
A1_MAX = 10

PHI_MIN = 1e-12
PHI_MAX = 1e5


def _sym_key(s):
    m = re.search(r'\d+', s.name)
    return (re.sub(r'\d+', '', s.name), int(m.group()) if m else 0)


def is_valid_equation(eq_str):
    s = str(eq_str).strip()
    if 'zoo' in s or 'nan' in s: return False
    if 'Abs' in s: return False
    if 'x' not in s: return False
    s_clean = re.sub(r'\ba\d+\b', '', s)
    if re.search(r'(?<![\w.])[-]?\d*[2-9]\d*(\.\d+)?', s_clean): return False
    if re.search(r'[\*\/]\s*[-]?\d', s_clean): return False
    return True


@dataclass
class HubbleParams:
    hubble_params: np.ndarray
    n: float
    lambda_param: float


class ScalarTorsionModel:
    def __init__(self, hubble_expr_str, name=""):
        self.name = name
        self.H_symbolic = sp.sympify(hubble_expr_str, locals=sympy_locs)

        # КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ SYMPY:
        free_symbols = list(self.H_symbolic.free_symbols)
        x_syms = [s for s in free_symbols if s.name == 'x']
        if not x_syms: raise ValueError("Нет переменной x")
        self.x_sym = x_syms[0]

        self.dH_sym = sp.diff(self.H_symbolic, self.x_sym)
        self.d2H_sym = sp.diff(self.dH_sym, self.x_sym)

        param_symbols = sorted([s for s in free_symbols if s.name != 'x'], key=_sym_key)
        self.param_syms = param_symbols
        self.n_hubble_params = len(param_symbols)

        self.H_func = sp.lambdify((self.x_sym, *param_symbols), self.H_symbolic, 'numpy')
        self.dH_func = sp.lambdify((self.x_sym, *param_symbols), self.dH_sym, 'numpy')
        self.d2H_func = sp.lambdify((self.x_sym, *param_symbols), self.d2H_sym, 'numpy')

        self.phi_E_cache = {}
        self.phi_I_cache = {}

    def _param_key(self, params):
        return tuple([round(float(params.lambda_param), 10), round(float(params.n), 8)] +
                     [round(float(p), 10) for p in params.hubble_params])

    def H_value(self, phi, params):
        return float(self.H_func(phi, *params.hubble_params))

    def epsilon(self, phi, params):
        H = self.H_value(phi, params)
        dH = float(self.dH_func(phi, *params.hubble_params))
        if H <= 0: raise ValueError("H <= 0")
        return 2.0 * (dH / H) ** 2

    def delta(self, phi, params):
        H = self.H_value(phi, params)
        d2H = float(self.d2H_func(phi, *params.hubble_params))
        if H <= 0: raise ValueError("H <= 0")
        return 2.0 * d2H / H

    def ns_value(self, phi, params):
        eps = self.epsilon(phi, params)
        delta = self.delta(phi, params)
        return 1 + (params.n - 4) * eps + 2 * delta

    def running_ns(self, phi, params, eps_frac=1e-6):
        dphi = max(eps_frac * abs(phi), 1e-9)
        ns_plus = self.ns_value(phi + dphi, params)
        ns_minus = self.ns_value(phi - dphi, params)
        dns_dphi = (ns_plus - ns_minus) / (2.0 * dphi)
        eps_I = self.epsilon(phi, params)
        dH = float(self.dH_func(phi, *params.hubble_params))
        sign_H_prime = np.sign(dH) if abs(dH) > 1e-12 else 1.0
        return -sign_H_prime * np.sqrt(2.0 * eps_I) * dns_dphi

    def running_nt(self, phi, params):
        eps = self.epsilon(phi, params)
        delta = self.delta(phi, params)
        return 2.0 * (params.n - 2) * eps * (eps - delta)

    def find_phi_E(self, params):
        key = self._param_key(params)
        if key in self.phi_E_cache: return self.phi_E_cache[key]

        def f(phi):
            return self.epsilon(phi, params) - 1.0

        for sign in [1.0, -1.0]:
            phi = 1.0
            for _ in range(300):
                left = sign * phi * 0.01
                right = sign * phi * 100.0
                try:
                    if self.H_value(left, params) > 0 and self.H_value(right, params) > 0:
                        if f(left) * f(right) < 0:
                            res = brentq(f, min(left, right), max(left, right), xtol=1e-12)
                            self.phi_E_cache[key] = res
                            return res
                except ValueError:
                    pass
                phi *= 2.0
        raise ValueError("φ_E не найден")

    def integrand_N(self, phi, params):
        eps = max(self.epsilon(phi, params), 1e-20)
        return 1.0 / np.sqrt(2.0 * eps)

    def compute_N(self, phi_I, phi_E, params):
        if abs(phi_I - phi_E) < 1e-14: return 0.0
        a, b = min(phi_I, phi_E), max(phi_I, phi_E)
        res, _ = quad(self.integrand_N, a, b, args=(params,), epsabs=1e-10, limit=5000)
        return res

    def find_phi_I(self, phi_E, params):
        key = self._param_key(params)
        if key in self.phi_I_cache: return self.phi_I_cache[key]

        def f(phi):
            return self.compute_N(phi, phi_E, params) - TARGET_N

        for direction in [-1, 1]:
            left = phi_E * (0.5 if direction == -1 else 1.0)
            right = phi_E * (1.0 if direction == -1 else 10.0)
            for _ in range(400):
                try:
                    if self.H_value(left, params) > 0 and self.H_value(right, params) > 0:
                        if f(left) * f(right) < 0:
                            res = brentq(f, min(left, right), max(left, right), xtol=1e-12)
                            self.phi_I_cache[key] = res
                            return res
                except ValueError:
                    pass

                if direction == -1: left *= 0.5
                else: right *= 2.0
        raise ValueError("φ_I не найден")

    def chi_squared(self, params):
        params._observables = None
        try:
            phi_E = self.find_phi_E(params)
            phi_I = self.find_phi_I(phi_E, params)
            eps_I = self.epsilon(phi_I, params)
            delta_I = self.delta(phi_I, params)
            H_I = self.H_value(phi_I, params)

            ns = 1 + (params.n - 4) * eps_I + 2 * delta_I
            r = 16 * (params.n + 1) * eps_I

            As = (params.lambda_param ** params.n * H_I ** (2 - params.n)) / \
                 (8 * np.pi ** 2 * (params.n + 1) * eps_I)
            if As <= 0: return CHI2_BAD
            log_As = np.log(1e10 * As)

            chi2 = ((ns - OBS_NS) ** 2) / (OBS_NS_SIGMA ** 2) + \
                   (r ** 2) / (OBS_R_SIGMA ** 2) + \
                   ((log_As - OBS_AS_LOG) ** 2) / (OBS_AS_SIGMA ** 2) + \
                   ((self.running_ns(phi_I, params) - OBS_RUNNING_NS) ** 2) / (OBS_RUNNING_NS_SIGMA ** 2)

            params._observables = {'ns': ns, 'r': r, 'log_As': log_As,
                                   'running_ns': self.running_ns(phi_I, params),
                                   'running_nt': self.running_nt(phi_I, params),
                                   'phi_E': phi_E, 'phi_I': phi_I, 'N': self.compute_N(phi_I, phi_E, params),
                                   'epsilon_I': eps_I, 'delta_I': delta_I}
            return chi2
        except Exception:
            return CHI2_BAD


class SHADEOptimizer:
    def __init__(self, hubble_expr, name):
        if not _HAVE_MEALPY:
            raise RuntimeError("mealpy не установлен")
        self.model = ScalarTorsionModel(hubble_expr, name)
        self.best_chi2 = CHI2_BAD
        self.best_result = None
        self.n_hubble = self.model.n_hubble_params

    def _objective(self, x):
        try:
            if hasattr(x, 'solution'): x = x.solution
            elif hasattr(x, 'position'): x = x.position
            x = np.asarray(x, dtype=float).flatten()
            log_lam, n = x[0], x[1]
            hubble_raw = x[2:]
            if n <= -0.98: return CHI2_BAD
            lam = 10.0 ** log_lam
            hubble_vals = [10.0 ** val if i == 0 else val for i, val in enumerate(hubble_raw)]
            params = HubbleParams(np.array(hubble_vals), n, lam)
            chi2 = self.model.chi_squared(params)
            if np.isnan(chi2) or np.isinf(chi2): return CHI2_BAD
            if chi2 < self.best_chi2:
                self.best_chi2 = chi2
                self.best_result = {'lambda': lam, 'n': n, 'hubble_params': hubble_vals,
                                    'chi2': chi2, 'params': params}
            return chi2
        except Exception:
            return CHI2_BAD

    def optimize(self):
        bounds = [FloatVar(LAMBDA_MIN_LOG, LAMBDA_MAX_LOG, name="logλ"),
                  FloatVar(N_MIN, N_MAX, name="n")]
        if self.n_hubble > 0:
            bounds.append(FloatVar(A0_MIN_LOG, A0_MAX_LOG, name="log a0"))
            for i in range(1, self.n_hubble):
                bounds.append(FloatVar(A1_MIN, A1_MAX, name=f"a{i}"))

        problem = Problem(obj_func=self._objective, bounds=bounds, minmax="min")
        termination = Termination(max_early_stop=10)
        model = SHADE(epoch=300, pop_size=250)
        result = model.solve(problem, termination=termination)

        if self.best_result and self.best_result['chi2'] < result.target.fitness:
            best = self.best_result
        else:
            best_x = result.solution
            log_lam, n = best_x[0], best_x[1]
            hubble_raw = best_x[2:]
            hubble_vals = [10.0 ** val if i == 0 else val for i, val in enumerate(hubble_raw)]
            best = {'lambda': 10.0 ** log_lam, 'n': n, 'hubble_params': hubble_vals,
                    'chi2': result.target.fitness}

        if best['chi2'] >= CHI2_BAD: return None

        params = HubbleParams(np.array(best['hubble_params']), best['n'], best['lambda'])
        chi2_final = self.model.chi_squared(params)
        obs = params._observables
        if obs is None: return None

        return {
            'lambda': best['lambda'], 'n': best['n'], 'hubble_params': best['hubble_params'],
            'chi2': chi2_final, 'chi2_shade': best['chi2'], 'chi2_final': chi2_final,
            'chi2_diff': abs(best['chi2'] - chi2_final),
            'chi2_status': "OK" if abs(best['chi2'] - chi2_final) < 1e-4 else "MISMATCH",
            **obs, 'hubble_expr': self.model.name
        }


# =========================================================
# ФУНКЦИЯ ДЛЯ ПАРАЛЛЕЛЬНОГО ЗАПУСКА (ВНЕ MAIN ДЛЯ SPAWN)
# =========================================================
def run_all_attempts_for_eq(args):
    idx, eq_str, res_dir, t_name, max_att = args
    best_res_local = None
    fttemps_file = os.path.join(res_dir, f"fttemps_eq{idx}.txt")

    with open(fttemps_file, 'w', encoding='utf-8') as fa:
        fa.write(f"# Уравнение: {eq_str}\n{'='*70}\n\n")

    for attempt in range(max_att):
        np.random.seed(attempt)
        random.seed(attempt)
        optimizer = SHADEOptimizer(eq_str, f"Eq_{idx}")
        res = optimizer.optimize()

        if res is not None and res['chi2'] < (best_res_local['chi2'] if best_res_local else CHI2_BAD):
            best_res_local = res

        with open(fttemps_file, 'a', encoding='utf-8') as fa:
            if res is not None:
                fa.write(f"Attempt {attempt+1}: chi2={res['chi2']:.4f}\n")
            else:
                fa.write(f"Attempt {attempt+1}: BAD\n")

    return idx, eq_str, best_res_local


def main():
    if not _HAVE_ESR or not _HAVE_MEALPY:
        print("❌ main() требует esr и mealpy")
        return

    print("=" * 90)
    print("SCALAR-TORSION ОПТИМИЗАТОР (ПАРАЛЛЕЛЬНЫЙ + SPAWN)")
    print("=" * 90)

    comp = 4
    runname = 'core_maths'
    likelihood = MSE(runname)

    import esr.fitting.test_all
    fcn_list, _, _ = esr.fitting.test_all.get_functions(comp=comp, likelihood=likelihood, unique=True)

    n_before = len(fcn_list)
    fcn_list = [eq for eq in fcn_list if is_valid_equation(eq)]
    n_after = len(fcn_list)
    print(f"\n🔍 Фильтр на входе: {n_before} → {n_after} уравнений")

    result_dir_base = f"result_24_mnogo_shade_mnogo_a_parralel/core_{comp}"
    os.makedirs(result_dir_base, exist_ok=True)
    filter_file = os.path.join(result_dir_base, "filtered_equations_list.txt")
    with open(filter_file, 'w', encoding='utf-8') as ff:
        ff.write(f"# ОТФИЛЬТРОВАННЫЙ СПИСОК УРАВНЕНИЙ (comp={comp})\n")
        ff.write(f"# Всего осталось: {n_after}\n\n")
        for i, eq in enumerate(fcn_list):
            ff.write(f"#{i:3d}: {eq}\n")
    print(f"📄 Список отфильтрованных формул сохранен в: {filter_file}")

    START_IDX = 0
    N_TEST = 3
    MAX_ATTEMPTS = 3

    test_equations = fcn_list[START_IDX:START_IDX + N_TEST]
    end_idx = START_IDX + N_TEST - 1

    print(f"\n📋 Выбранные уравнения (индексы {START_IDX}..{end_idx}):")
    for i, eq in enumerate(test_equations, start=START_IDX):
        print(f"  #{i}: {eq}")

    result_dir = f"result_24_mnogo_shade_mnogo_a_parralel/core_{comp}/ceperat__{START_IDX}_{end_idx}"
    os.makedirs(result_dir, exist_ok=True)

    text_name = datetime.now().strftime("%Y%m%d_%H%M%S")

    all_results = []
    MAX_CORES = min(4, os.cpu_count() or 1)
    print(f"⚙️ Запуск на {MAX_CORES} ядрах (через spawn)...")
    print(f"⏳ Каждая формула запустится {MAX_ATTEMPTS} раз(а). Ждите...\n")

    full_tasks = [(idx, eq, result_dir, text_name, MAX_ATTEMPTS)
                  for idx, eq in enumerate(test_equations, start=START_IDX)]

    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=MAX_CORES) as pool:
        for idx, eq, best_res in pool.imap_unordered(run_all_attempts_for_eq, full_tasks):
            print(f"✅ Формула #{idx} завершена: {eq}")
            if best_res:
                print(f"   χ² = {best_res['chi2']:.4f} | ns={best_res['ns']:.4f} | r={best_res['r']:.4f}")
                all_results.append(best_res)
            else:
                print(f"   ❌ BAD")

    results_file = os.path.join(result_dir, f"summary_{text_name}.txt")
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write(f"# СВОДКА\n\n")
        all_results.sort(key=lambda x: x['chi2'])
        for i, r in enumerate(all_results):
            f.write(f"ПОТЕНЦИАЛ #{i}\nУравнение: {r['hubble_expr']}\nchi2 = {r['chi2']:.4f}\n"
                    f"ns = {r['ns']:.6f}, r = {r['r']:.6f}\n\n")

    print(f"\n{'='*90}\nТОП-5 ЛУЧШИХ МОДЕЛЕЙ\n{'='*90}")
    for i, r in enumerate(all_results[:5]):
        print(f"{i+1:2d}. χ²={r['chi2']:.4f}  |  {r['hubble_expr']}")
        print(f"    ns={r['ns']:.6f}  r={r['r']:.5f}")

    print(f"\n📄 Сводка сохранена в: {results_file}")


# if __name__ == "__main__":   <-- УБРАНО специально, чтобы test_equivalence мог импортировать
#     start = time.time()
#     main()
#     print(f"\n⏱️  Полное время: {time.time()-start:.1f} сек")