#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from jax import lax, jit, vmap, random
import numpy as np
import sympy as sp
import warnings, time, random as py_random, re, json, sys, logging
from datetime import datetime
from dataclasses import dataclass

try:
    from esr.fitting.likelihood import Likelihood
    from esr.fitting.sympy_symbols import sympy_locs
except ImportError:
    print("❌ ESR не найден"); sys.exit(1)

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

DEBUG_RAISE = os.environ.get("JAX_DEBUG_RAISE", "0") == "1"

OBS_NS                = 0.9743
OBS_NS_SIGMA          = 0.0034
OBS_R_SIGMA           = 0.019
OBS_AS_LOG            = 3.060
OBS_AS_SIGMA          = 0.011
OBS_RUNNING_NS        = 0.0062
OBS_RUNNING_NS_SIGMA  = 0.0052

TARGET_N  = 60.0
CHI2_BAD  = 1e15
# V31: версия формата кэша. При изменении логики bic/k/overfit — увеличивать.
CHECKPOINT_VERSION = 31

LAMBDA_MIN_LOG = -20.0
LAMBDA_MAX_LOG = -3.0
N_MIN, N_MAX   = -0.98, 5.0
A0_MIN_LOG     = float(np.log10(0.0001))
A0_MAX_LOG     = float(np.log10(20.0))
A1_MIN, A1_MAX = -9.0, 10.0

F_INF_PHI_MAX    = 1e5

def _sym_key(s):
    m = re.search(r'\d+', s.name)
    return (re.sub(r'\d+', '', s.name), int(m.group()) if m else 0)

@dataclass
class HubbleParams:
    hubble_params: np.ndarray
    n: float
    lambda_param: float

def brentq_jax(f, a, b, n_iter=60):
    fa = f(a)
    fb = f(b)
    both_finite = jnp.isfinite(fa) & jnp.isfinite(fb)

    def body(_, carry):
        a_, b_, fa_, fb_, moved = carry
        m_  = 0.5 * (a_ + b_)
        fm_ = f(m_)
        valid_m = jnp.isfinite(fm_)
        same = (fa_ * fm_) > 0
        
        a_new  = jnp.where(valid_m & same,  m_, a_)
        b_new  = jnp.where(valid_m & ~same, m_, b_)
        fa_new = jnp.where(valid_m & same,  fm_, fa_)
        fb_new = jnp.where(valid_m & ~same, fm_, fb_)
        moved_new = moved | valid_m
        return (a_new, b_new, fa_new, fb_new, moved_new)

    a, b, fa, fb, moved = lax.fori_loop(0, n_iter, body, 
                                       (a, b, fa, fb, jnp.zeros((), dtype=jnp.bool_)))
    straddle = jnp.isfinite(fa) & jnp.isfinite(fb) & (fa * fb <= 0)
    return jnp.where(both_finite & moved & straddle, 0.5 * (a + b), jnp.nan)

_GL_NODES_NP, _GL_WEIGHTS_NP = np.polynomial.legendre.leggauss(64)
GL_NODES   = jnp.array(_GL_NODES_NP)
GL_WEIGHTS = jnp.array(_GL_WEIGHTS_NP)

def gl_integral_64(f, a, b):
    mid  = 0.5 * (a + b)
    half = 0.5 * (b - a)
    nodes = mid + half * GL_NODES
    return half * jnp.sum(GL_WEIGHTS * f(nodes))

class ScalarTorsionModelJAX:
    def __init__(self, hubble_expr_str, name=""):
        self.name = name
        self.H_symbolic = sp.sympify(hubble_expr_str, locals=sympy_locs)

        free = list(self.H_symbolic.free_symbols)
        x_syms = [s for s in free if s.name == 'x']
        if not x_syms:
            raise ValueError("Нет переменной x")
        self.x_sym   = x_syms[0]
        self.dH_sym  = sp.diff(self.H_symbolic, self.x_sym)
        self.d2H_sym = sp.diff(self.dH_sym, self.x_sym)

        params = sorted([s for s in free if s.name != 'x'], key=_sym_key)
        self.param_syms     = params
        self.n_hubble_params = len(params)

        self.H_func   = sp.lambdify((self.x_sym, *params), self.H_symbolic, 'jax')
        self.dH_func  = sp.lambdify((self.x_sym, *params), self.dH_sym,    'jax')
        self.d2H_func = sp.lambdify((self.x_sym, *params), self.d2H_sym,   'jax')

        self._chi2_jit = jit(self._chi2_impl)
        # A1: jitted wrappers для compute_observables (обход eager overhead)
        self._find_phi_E_stacked_jit = jit(lambda params: jnp.stack(self._find_phi_E(params)))
        self._find_phi_I_jit = jit(lambda phi_E, params: self._find_phi_I(phi_E, params))

    def _eps(self, phi, *params):
        H  = self.H_func(phi, *params)
        dH = self.dH_func(phi, *params)
        safe = (H > 1e-30) & (H < 1e300)
        H_s  = jnp.where(safe, H, 1.0)
        eps  = 2.0 * (dH / H_s) ** 2
        return jnp.where(safe, eps, jnp.inf)

    def _delta(self, phi, *params):
        H   = self.H_func(phi, *params)
        d2H = self.d2H_func(phi, *params)
        safe = (H > 1e-30) & (H < 1e300)
        H_s  = jnp.where(safe, H, 1.0)
        d    = 2.0 * d2H / H_s
        return jnp.where(safe, d, jnp.nan)

    def _ns_at(self, phi, params, n):
        eps   = self._eps(phi, *params)
        delta = self._delta(phi, *params)
        return 1.0 + (n - 4.0) * eps + 2.0 * delta

    def _integrand_N(self, phi, params):
        H = self.H_func(phi, *params)
        dH = self.dH_func(phi, *params)
        safe = (H > 1e-30) & (H < 1e300)
        H_s = jnp.where(safe, H, 1.0)
        eps = 2.0 * (dH / H_s)**2
        eps = jnp.maximum(eps, 1e-20)
        val = 1.0 / jnp.sqrt(2.0 * eps)
        return jnp.where(safe, val, jnp.nan)

    def _find_phi_E(self, params):
        # V31: добавлены точки 1e-10, 1e-9 — закрыта дырка (0, 1e-8)
        _near = jnp.array([1e-10, 1e-9])
        phi_pos = jnp.concatenate([_near, jnp.geomspace(1e-8, 1e5, 500)])
        phi_grid = jnp.concatenate([-phi_pos[::-1], jnp.array([0.0]), phi_pos])
        
        H_g = self.H_func(phi_grid, *params)
        dH_g = self.dH_func(phi_grid, *params)
        
        safe = (H_g > 1e-30) & (H_g < 1e300)
        H_s = jnp.where(safe, H_g, 1.0)
        f_E = jnp.where(safe, 2.0 * (dH_g / H_s)**2 - 1.0, jnp.nan)
        
        valid_f = jnp.isfinite(f_E)
        mask = valid_f[:-1] & valid_f[1:] & ((f_E[:-1] * f_E[1:]) < 0)
        
        # V25: убрали ошибочный boundary-fix (V23) — при H→0+ eps→+∞, корня нет.
        # При H→0+ eps=2(dH/H)² → +∞, f_E → +∞, корня eps=1 там быть не может.
        mask_combined = mask
        a_use = phi_grid[:-1]
        b_use = phi_grid[1:]
        
        def f_eps(phi):
            H = self.H_func(phi, *params)
            dH = self.dH_func(phi, *params)
            safe = (H > 1e-30) & (H < 1e300)
            H_s = jnp.where(safe, H, 1.0)
            return jnp.where(safe, 2.0 * (dH / H_s)**2 - 1.0, jnp.nan)
            
        roots = []
        for i in range(4):
            idx = jnp.argmax(mask_combined)
            has = jnp.any(mask_combined)
            a = jnp.take(a_use, idx)
            b = jnp.take(b_use, idx)
            root = lax.cond(has, lambda: brentq_jax(f_eps, a, b, n_iter=60), lambda: jnp.nan)
            roots.append(root)
            mask_combined = mask_combined.at[idx].set(False)
            
        return roots

    def _find_phi_I(self, phi_E, params):
        def f_N(phi):
            N_val = gl_integral_64(lambda p: self._integrand_N(p, params), jnp.minimum(phi, phi_E), jnp.maximum(phi, phi_E))
            return N_val - TARGET_N
        v_f_N = jax.vmap(f_N)
        
        # ОПТИМИЗАЦИЯ: f_N(phi_E) всегда = -60, кэшируем это
        f_E = f_N(phi_E)
        
        # ОПТИМИЗАЦИЯ: 20 точек вместо 400
        lefts = phi_E * jnp.geomspace(0.01, 1.0, 20)
        valid_L = (self.H_func(lefts, *params) > 1e-30) & (self.H_func(phi_E, *params) > 1e-30)
        f_l = v_f_N(lefts)
        mask_L = valid_L & jnp.isfinite(f_l) & (f_l * f_E < 0)
        has_L = jnp.any(mask_L)
        idx_L = jnp.argmax(mask_L)
        a_L, b_L = lefts[idx_L], phi_E
        
        rights2 = phi_E * jnp.geomspace(1.0, 100.0, 20)
        valid_R = (self.H_func(phi_E, *params) > 1e-30) & (self.H_func(rights2, *params) > 1e-30)
        f_r2 = v_f_N(rights2)
        mask_R = valid_R & jnp.isfinite(f_r2) & (f_r2 * f_E < 0)
        has_R = jnp.any(mask_R)
        idx_R = jnp.argmax(mask_R)
        a_R, b_R = phi_E, rights2[idx_R]
        
        use_L = has_L
        valid = has_L | has_R
        a = jnp.where(use_L, a_L, a_R)
        b = jnp.where(use_L, b_L, b_R)
        
        phi_init = brentq_jax(f_N, a, b, n_iter=50)
        
        def newton_step(phi):
            N_val = gl_integral_64(lambda p: self._integrand_N(p, params), jnp.minimum(phi, phi_E), jnp.maximum(phi, phi_E))
            f_phi = self._integrand_N(phi, params)
            dN = jnp.where(phi > phi_E, f_phi, -f_phi)
            phi_new = phi - (N_val - TARGET_N) / dN
            
            lo_L = jnp.minimum(phi_E, phi_E * 1e-12)
            hi_L = jnp.maximum(phi_E, phi_E * 1e-12)
            lo_R = jnp.minimum(phi_E, phi_E * 1e8)
            hi_R = jnp.maximum(phi_E, phi_E * 1e8)
            
            lo = jnp.where(use_L, lo_L, lo_R)
            hi = jnp.where(use_L, hi_L, hi_R)
            return jnp.clip(phi_new, lo, hi)

        phi_1 = newton_step(phi_init)
        phi_1 = jnp.where(jnp.isfinite(phi_1), phi_1, phi_init)
        phi_2 = newton_step(phi_1)
        phi_2 = jnp.where(jnp.isfinite(phi_2), phi_2, phi_init)
        
        rel_err = jnp.abs((phi_2 - phi_init) / jnp.maximum(jnp.abs(phi_init), 1e-300))
        phi_final = jnp.where(rel_err < 1e-2, phi_2, phi_init)
        
        H_check = self.H_func(jnp.where(jnp.isfinite(phi_final), phi_final, 1.0), *params)
        valid = valid & jnp.isfinite(phi_final) & (H_check > 1e-30)
        
        return jnp.where(valid, phi_final, jnp.nan)

    def _observables_impl(self, phi_I_s, params, lam, n):
        """V24 (A2): единый расчёт физики для _chi2_impl и compute_observables."""
        H_I   = self.H_func(phi_I_s, *params)
        dH_I  = self.dH_func(phi_I_s, *params)
        d2H_I = self.d2H_func(phi_I_s, *params)
        H_I_s   = jnp.where(H_I > 0, H_I, 1.0)
        eps_I   = 2.0 * (dH_I / H_I_s) ** 2
        delta_I = 2.0 * d2H_I / H_I_s
        ns = 1.0 + (n - 4.0) * eps_I + 2.0 * delta_I
        r  = 16.0 * (n + 1.0) * eps_I
        As   = (lam ** n * H_I_s ** (2.0 - n)) / (8.0 * jnp.pi ** 2 * (n + 1.0) * eps_I)
        As_s = jnp.where(As > 0, As, 1.0)
        log_As = jnp.log(1e10 * As_s)
        dphi = jnp.maximum(1e-6 * jnp.abs(phi_I_s), 1e-9)
        ns_p = self._ns_at(phi_I_s + dphi, params, n)
        ns_m = self._ns_at(phi_I_s - dphi, params, n)
        dns_dphi = (ns_p - ns_m) / (2.0 * dphi)
        sign_Hp = jnp.where(jnp.abs(dH_I) > 1e-12, jnp.sign(dH_I), 1.0)
        running_ns = -sign_Hp * jnp.sqrt(2.0 * eps_I) * dns_dphi
        chi2_r = jnp.where(r >= 0, (r / OBS_R_SIGMA) ** 2, CHI2_BAD)
        chi2 = ((ns - OBS_NS) ** 2) / (OBS_NS_SIGMA ** 2) \
             + chi2_r \
             + ((log_As - OBS_AS_LOG) ** 2) / (OBS_AS_SIGMA ** 2) \
             + ((running_ns - OBS_RUNNING_NS) ** 2) / (OBS_RUNNING_NS_SIGMA ** 2)
        return {
            'H_I': H_I, 'H_I_s': H_I_s,
            'eps_I': eps_I, 'delta_I': delta_I,
            'ns': ns, 'r': r, 'As': As, 'log_As': log_As,
            'running_ns': running_ns,
            'running_nt': 2.0 * (n - 2.0) * eps_I * (eps_I - delta_I),
            'chi2': chi2,
        }

    def _chi2_impl(self, x):
        log_lam = x[0]
        n       = x[1]
        lam     = 10.0 ** log_lam
        if self.n_hubble_params > 0:
            a0      = 10.0 ** x[2]
            a_rest  = [x[i] for i in range(3, 2 + self.n_hubble_params)]
            params  = (a0, *a_rest)
        else:
            params = ()
        n_ok = n > -0.98
        
        roots = self._find_phi_E(params)
        
        def calc_chi2(phi_E):
            def do_calc(_):
                phi_I = self._find_phi_I(phi_E, params)
                vE = jnp.isfinite(phi_E)
                vI = jnp.isfinite(phi_I)
                H_I_check = self.H_func(jnp.where(vI, phi_I, 1.0), *params)
                vI = vI & (H_I_check > 1e-30)
                phi_I_s = jnp.where(vI, phi_I, 1.0)
                obs = self._observables_impl(phi_I_s, params, lam, n)
                valid = (n_ok & vE & vI & (obs['As'] > 0)
                         & jnp.isfinite(obs['chi2']) & jnp.isfinite(obs['ns'])
                         & jnp.isfinite(obs['r']) & jnp.isfinite(obs['log_As']))
                return jnp.where(valid, jnp.minimum(obs['chi2'], CHI2_BAD), CHI2_BAD)
            return lax.cond(jnp.isfinite(phi_E), do_calc, lambda _: jnp.float64(CHI2_BAD), None)
            
        chi2_vals = [calc_chi2(r) for r in roots]
        best_chi2 = jnp.inf
        for c in chi2_vals:
            best_chi2 = jnp.minimum(best_chi2, c)
        return best_chi2

    def chi2(self, x):
        x_arr = np.asarray(x, dtype=np.float64).flatten()
        expected_len = 2 + self.n_hubble_params
        if len(x_arr) != expected_len:
            raise ValueError(f"Ожидалось {expected_len} параметров, получено {len(x_arr)}")
        return self._chi2_jit(jnp.asarray(x_arr))

    def chi2_py(self, x):
        return float(self.chi2(np.asarray(x, dtype=np.float64).flatten()))

    def compute_f_inf(self, lam, n, params):
        H_inf = self.H_func(jnp.float64(F_INF_PHI_MAX), *params)
        H_inf = jnp.where(H_inf > 1e-30, H_inf, jnp.nan)
        result = (H_inf / jnp.float64(lam)) ** jnp.float64(n)
        result = jnp.where(jnp.isfinite(result) & (jnp.abs(result) < 1e30), result, jnp.nan)
        return float(result)

    def compute_observables(self, x):
        x = np.asarray(x, dtype=np.float64).flatten()
        log_lam = float(x[0]); n = float(x[1])
        if n <= -0.98:
            return None
        lam = float(10.0 ** log_lam)
        
        if self.n_hubble_params > 0:
            # V31: 10**x всегда > 0 — проверка a0>0 избыточна
            a0 = float(10.0 ** x[2])
            a_rest = [float(v) for v in x[3:2 + self.n_hubble_params]]
            params = (a0, *a_rest)
        else:
            params = ()
            
        roots = self._find_phi_E_stacked_jit(params)
        
        def get_obs_for_root(pe):
            if not np.isfinite(pe): return None, np.inf
            pi = self._find_phi_I_jit(pe, params)
            if not np.isfinite(pi): return None, np.inf
            
            obs_jax = self._observables_impl(pi, params, lam, n)
            chi2_val = float(obs_jax['chi2'])
            As_val = float(obs_jax['As'])
            if As_val <= 0 or not np.isfinite(As_val): return None, np.inf
            if not np.isfinite(chi2_val) or chi2_val >= CHI2_BAD: return None, np.inf
            
            obs = {
                'lambda': lam, 'n': n, 'hubble_params': list(params),
                'phi_E': float(pe), 'phi_I': float(pi),
                'ns': float(obs_jax['ns']),
                'r': float(obs_jax['r']),
                'log_As': float(obs_jax['log_As']),
                'running_ns': float(obs_jax['running_ns']),
                'running_nt': float(obs_jax['running_nt']),
                'epsilon_I': float(obs_jax['eps_I']),
                'delta_I': float(obs_jax['delta_I']),
                'f_inf': self.compute_f_inf(lam, n, params),
            }
            return obs, chi2_val

        candidates = []
        for r in roots:
            obs, chi2 = get_obs_for_root(r)
            if obs is not None:
                candidates.append((obs, chi2))
        
        if not candidates:
            return None
            
        best_obs, _ = min(candidates, key=lambda x: x[1])
        return best_obs

def jax_shade_optimize(chi2_func, bounds_min, bounds_max, pop_size=150, max_gens=300, key=random.PRNGKey(0), extra_args=()):
    D = bounds_min.shape[0]
    NP = pop_size
    
    key, subkey = random.split(key)
    pop = random.uniform(subkey, (NP, D)) * (bounds_max - bounds_min) + bounds_min
    fitness = vmap(lambda x: chi2_func(x, *extra_args))(pop)
    
    H = 10
    mem_F = jnp.full((H,), 0.5)
    mem_CR = jnp.full((H,), 0.5)
    mem_k = 0
    
    best_idx = jnp.argmin(fitness)
    best_x = pop[best_idx]
    best_f = fitness[best_idx]
    
    def body_fun(carry, _):
        pop, fitness, mem_F, mem_CR, mem_k, key, best_x, best_f = carry
        key, *subkeys = random.split(key, 9)
        
        r_idx = random.randint(subkeys[0], (NP,), 0, H)
        F = random.normal(subkeys[1], (NP,)) * 0.1 + mem_F[r_idx]
        F = jnp.clip(F, 0.1, 1.0)
        CR = random.normal(subkeys[2], (NP,)) * 0.1 + mem_CR[r_idx]
        CR = jnp.clip(CR, 0.0, 1.0)
        
        p = max(2, int(NP * 0.1))
        sorted_idx = jnp.argsort(fitness)
        pbest_pool = pop[sorted_idx[:p]]
        
        r1_idx = random.randint(subkeys[3], (NP,), 0, NP)
        r2_idx = random.randint(subkeys[4], (NP,), 0, NP)
        
        x_r1 = pop[r1_idx]
        x_r2 = pop[r2_idx]
        x_pbest = pbest_pool[random.randint(subkeys[5], (NP,), 0, p)]
        
        v = pop + F[:, None] * (x_pbest - pop) + F[:, None] * (x_r1 - x_r2)
        v = jnp.where(v < bounds_min, bounds_min + (bounds_min - v), v)
        v = jnp.where(v > bounds_max, bounds_max - (v - bounds_max), v)
        # jnp.clip(v, bounds_min, bounds_max)  <- Удалено, чтобы bounce-back работал
        
        cross_mask = random.uniform(subkeys[6], (NP, D)) < CR[:, None]
        j_rand = random.randint(subkeys[7], (NP,), 0, D)
        cross_mask = cross_mask.at[jnp.arange(NP), j_rand].set(True)
        u = jnp.where(cross_mask, v, pop)
        
        f_u = vmap(lambda x: chi2_func(x, *extra_args))(u)
        improved = f_u < fitness
        
        new_pop = jnp.where(improved[:, None], u, pop)
        new_fitness = jnp.where(improved, f_u, fitness)
        
        current_best_idx = jnp.argmin(new_fitness)
        current_best_f = new_fitness[current_best_idx]
        current_best_x = new_pop[current_best_idx]
        
        is_new_global_best = current_best_f < best_f
        best_x = jnp.where(is_new_global_best, current_best_x, best_x)
        best_f = jnp.where(is_new_global_best, current_best_f, best_f)
        
        succ_F = jnp.where(improved, F, 0.0)
        succ_CR = jnp.where(improved, CR, 0.0)
        n_succ = jnp.sum(improved)
        
        # Lehmer mean для F (дает больший вес большим F, ускоряя сходимость)
        sum_F = jnp.sum(succ_F)
        mean_F = jnp.sum(succ_F ** 2) / jnp.maximum(sum_F, 1e-12)
        # Арифметическое среднее для CR (как в оригинальном SHADE)
        mean_CR = jnp.sum(succ_CR) / jnp.maximum(n_succ, 1)
        
        has_succ = n_succ > 0
        mem_F = jnp.where(has_succ, mem_F.at[mem_k].set(mean_F), mem_F)
        mem_CR = jnp.where(has_succ, mem_CR.at[mem_k].set(mean_CR), mem_CR)
        mem_k = jnp.where(has_succ, (mem_k + 1) % H, mem_k)
        
        return (new_pop, new_fitness, mem_F, mem_CR, mem_k, key, best_x, best_f), None

    init_carry = (pop, fitness, mem_F, mem_CR, mem_k, key, best_x, best_f)
    final_carry, _ = lax.scan(body_fun, init_carry, None, length=max_gens)
    
    return final_carry[6], final_carry[7]

class SHADEOptimizerJAX:
    def __init__(self, hubble_expr, name):
        self.model       = ScalarTorsionModelJAX(hubble_expr, name)
        self.n_hubble    = self.model.n_hubble_params
        # V32: компилируем SHADE один раз (3× ускорение на рестартах).
        def _run_shade(b_min, b_max, rng_key):
            return jax_shade_optimize(
                self.model._chi2_impl, b_min, b_max,
                pop_size=150, max_gens=300, key=rng_key,
            )
        self._jitted_run_shade = jax.jit(_run_shade)

    def optimize(self, key=random.PRNGKey(0), eq_str=""):
        b_min = [LAMBDA_MIN_LOG, N_MIN]
        b_max = [LAMBDA_MAX_LOG, N_MAX]
        if self.n_hubble > 0:
            b_min.append(A0_MIN_LOG)
            b_max.append(A0_MAX_LOG)
            for i in range(1, self.n_hubble):
                b_min.append(A1_MIN)
                b_max.append(A1_MAX)
                
        bounds_min = jnp.array(b_min, dtype=jnp.float64)
        bounds_max = jnp.array(b_max, dtype=jnp.float64)
        
        best_x, best_f = self._jitted_run_shade(bounds_min, bounds_max, key)
        
        best_x_np = np.asarray(best_x, dtype=np.float64)
        best_chi2 = float(best_f)
        
        if best_chi2 >= CHI2_BAD:
            return None
            
        obs = self.model.compute_observables(best_x_np)
        if obs is None:
            return None
            
        k = 2 + self.n_hubble
        n_data = 4
        dof = n_data - k
        
        chi2_final = float(self.model.chi2(best_x_np))
        chi2_for_stats = chi2_final if np.isfinite(chi2_final) else best_chi2
        
        # V30: BIC для всех k — модели с k>n_data не выпадают из отбора.
        # Флаг overfit=True для прозрачности (интерпретация с оговоркой).
        bic = chi2_for_stats + k * np.log(n_data)
        overfit = (dof <= 0)

        return {
            **obs,
            'chi2': best_chi2,
            'chi2_shade': best_chi2,
            'chi2_final': chi2_final,
            'hubble_expr': self.model.name,
            'eq_str': eq_str,
            'bic': bic,
            'k': k,
            'dof': dof,
            'overfit': overfit,
        }

def sanitize_for_json(obj):
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    elif isinstance(obj, (float, np.floating)):
        obj = float(obj)
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    elif isinstance(obj, (np.ndarray, jnp.ndarray)):
        return sanitize_for_json(obj.tolist())
    elif isinstance(obj, np.integer):
        return int(obj)
    return obj

def _load_checkpoint(path):
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception:
        return {}
    if data.get('_v', 0) >= CHECKPOINT_VERSION:
        return data
    # Миграция V29/V30 → V31: точечно инвалидируем только «застрявшие» записи
    # (bic=999999, k>4, no overfit). Валидные записи сохраняем — не теряем прогоны.
    new_data = {'_v': CHECKPOINT_VERSION}
    for _k, _v in data.items():
        if _k == '_v':
            continue
        if isinstance(_v, dict):
            # V31.1: V29 sentinel был РОВНО 999999.0 (не CHI2_BAD!),
            # и записывался при dof<=0, т.е. k>=4 (не k>4).
            # Точное сравнение с 999999.0 безопасно: chi2 + k*log(4)
            # = 999999.0 требует chi2 ≈ 999993.45 — практически невозможно.
            stuck = (_v.get('bic', -1) == 999999.0
                     and _v.get('k', 0) >= 4
                     and not _v.get('overfit', False))
            if stuck:
                continue
        new_data[_k] = _v
    return new_data

def _save_checkpoint(path, ckpt):
    # V33: не мутируем входной ckpt — иначе caller видит добавленный '_v'
    # (ломает test_checkpoint_idempotency и любые сравнения до/после save).
    ckpt_to_save = dict(ckpt)
    ckpt_to_save['_v'] = CHECKPOINT_VERSION
    tmp = path + '.tmp'
    clean_ckpt = sanitize_for_json(ckpt_to_save)
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(clean_ckpt, f, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(tmp, path)

def run_all_attempts_for_eq(args):
    idx, eq_str, res_dir, t_name, max_att, ckpt_path = args
    best_local = None
    fttemps    = os.path.join(res_dir, f"fttemps_eq{idx}.txt")

    ckpt = _load_checkpoint(ckpt_path)
    cached = ckpt.get(str(idx))
    if (cached and 
        cached.get('eq_str') == eq_str and
        cached.get('chi2', CHI2_BAD) < CHI2_BAD and
        ('bic' in cached or 'aicc' in cached)):
        if 'bic' not in cached and 'aicc' in cached:
            cached['bic'] = cached['aicc']
        return idx, eq_str, cached

    with open(fttemps, 'w', encoding='utf-8') as f:
        f.write(f"# Уравнение: {eq_str}\n{'='*70}\n\n")

    # V32: оптимизатор создаём ОДИН раз — jit кэшируется между попытками.
    try:
        opt = SHADEOptimizerJAX(eq_str, f"Eq_{idx}")
    except Exception as e:
        if DEBUG_RAISE: raise
        opt = None

    for attempt in range(max_att):
        if opt is None:
            res = None
        else:
            try:
                attempt_key = random.PRNGKey(attempt + 42)
                res = opt.optimize(key=attempt_key, eq_str=eq_str)
            except Exception as e:
                if DEBUG_RAISE: raise
                res = None

        if res is not None and (best_local is None or res['chi2'] < best_local['chi2']):
            best_local = res

        with open(fttemps, 'a', encoding='utf-8') as f:
            if res is not None:
                f.write(f"Attempt {attempt+1}: chi2={res['chi2']:.6f} ns={res['ns']:.6f} r={res['r']:.6f}\n")
            else:
                f.write(f"Attempt {attempt+1}: BAD\n")

    ckpt = _load_checkpoint(ckpt_path)
    if best_local is not None:
        ckpt[str(idx)] = best_local
    else:
        ckpt[str(idx)] = {'chi2': CHI2_BAD, 'hubble_expr': eq_str, 'eq_str': eq_str}
    _save_checkpoint(ckpt_path, ckpt)

    return idx, eq_str, best_local

def main():
    print("=" * 90)
    print("SCALAR-TORSION OPTIMIZER (JAX core, SHADE v2 - lax.scan)")
    print(f"x64 = {jax.config.x64_enabled}  |  device = {jax.devices()[0]}")
    print("=" * 90)

    comp = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    runname = sys.argv[1] if len(sys.argv) > 1 else 'torsion_maths'

    eq_file = f"artifacts/{runname}/comp_{comp}/equations.txt"
    if not os.path.exists(eq_file):
        print(f"❌ Файл с формулами не найден: {eq_file}")
        return
    with open(eq_file, 'r', encoding='utf-8') as f:
        fcn_list = [line.strip() for line in f if line.strip()]
    print(f"📋 Успешно загружено {len(fcn_list)} формул из {eq_file}")

    n_after  = len(fcn_list)
    result_dir_base = f"result_jax_v2/{runname}/core_{comp}"
    os.makedirs(result_dir_base, exist_ok=True)
    
    filter_file = os.path.join(result_dir_base, "filtered_equations_list.txt")
    with open(filter_file, 'w', encoding='utf-8') as f:
        f.write(f"# ОТФИЛЬТРОВАННЫЕ УРАВНЕНИЯ (comp={comp})\n# Всего: {n_after}\n\n")
        for i, eq in enumerate(fcn_list):
            f.write(f"#{i:3d}: {eq}\n")
    print(f"📄 Список: {filter_file}")

    START_IDX = 900
    N_TEST = 50
    MAX_ATTEMPTS = 3
    MAX_CORES   = 1

    end_idx = START_IDX + N_TEST - 1
    test_eqs = fcn_list[START_IDX:START_IDX + N_TEST]
    result_dir = os.path.join(result_dir_base, f"ceperat__{START_IDX}_{end_idx}")
    os.makedirs(result_dir, exist_ok=True)
    ckpt_path  = os.path.join(result_dir, "checkpoint.json")
    ts         = datetime.now().strftime("%Y%m%d_%H%M%S")

    full_tasks = [
        (idx, eq, result_dir, ts, MAX_ATTEMPTS, ckpt_path)
        for idx, eq in enumerate(test_eqs, start=START_IDX)
    ]

    all_results = []
    print(f"\n⚙️ Запуск на 1 ядре (V2 JAX inner loop)")
    
    for task_idx, task in enumerate(full_tasks):
        idx, eq, best = run_all_attempts_for_eq(task)
        print(f"✅ #{idx} готов: {eq}")
        if best is not None:
            bic_val = best.get('bic', 999999.0)
            print(f"   χ²={best['chi2']:.4f} | ns={best['ns']:.4f} | r={best['r']:.4f} | BIC={bic_val:.2f}")
            all_results.append(best)
        else:
            print(f"   ❌ BAD")

    results_file = os.path.join(result_dir, f"summary_{ts}.txt")
    all_results.sort(key=lambda x: x.get('bic', 999999.0))
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write(f"# СВОДКА (JAX v2, SHADE lax.scan)\n{'='*90}\n")
        f.write(f"# timestamp: {ts}\n# comp: {comp}\n")
        f.write(f"# x64: {jax.config.x64_enabled}\n# device: {jax.devices()[0]}\n")
        f.write(f"{'='*90}\n\n")
        for i, r in enumerate(all_results):
            f.write(f"ПОТЕНЦИАЛ #{i}\n")
            f.write(f"Уравнение : {r['hubble_expr']}\n")
            f.write(f"chi2      = {r['chi2']:.6f}\n")
            f.write(f"BIC       = {r.get('bic', 999999.0):.6f}\n")
            f.write(f"k, dof    = {r.get('k', -1)}, {r.get('dof', -1)}\n")
            if r.get('overfit', False):
                f.write(f"overfit   = TRUE (k>n_data; BIC — для ранжирования)\n")
            f.write(f"λ         = {r['lambda']:.6e}\n")
            f.write(f"n         = {r['n']:.6f}\n")
            f.write(f"a0,...    = {r['hubble_params']}\n")
            f.write(f"ns        = {r['ns']:.6f}\n")
            f.write(f"r         = {r['r']:.6f}\n\n")

    print(f"\n{'='*90}\nТОП-5\n{'='*90}")
    for i, r in enumerate(all_results[:5]):
        bic_val = r.get('bic', 999999.0)
        print(f"{i+1:2d}. χ²={r['chi2']:.4f} | BIC={bic_val:.2f} | {r['hubble_expr']}")
    print(f"\n📄 Сводка: {results_file}")

if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\n⏱️  Полное время: {time.time()-t0:.1f} сек")
