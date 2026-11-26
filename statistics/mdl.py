#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os, sys, re, glob, argparse
import numpy as np
import jax
import jax.numpy as jnp
import sympy as sp
from physics.model import (ScalarTorsionModelJAX, CHI2_BAD,
    LAMBDA_MIN_LOG, LAMBDA_MAX_LOG, N_MIN, N_MAX,
    A0_MIN_LOG, A0_MAX_LOG, A1_MIN, A1_MAX)

try:
    from katz.prior import KatzPrior
    import esr
    HAS_KATZ = True
except ImportError:
    HAS_KATZ = False

def init_katz():
    if not HAS_KATZ:
        return None
    
    # МЕГА-БАЗИС: все функции, которые только могут встретиться в природе
    basis = [["x", "a"], 
             ["inv", "square", "sqrt", "exp", "log", "log10", "log2", 
              "sin", "cos", "tan", "cot", "sec", "csc", 
              "asin", "acos", "atan", 
              "sinh", "cosh", "tanh", "coth", 
              "arcsin", "arccos", "arctan", "arcsinh", "arccosh", "arctanh", 
              "abs"], 
             ["+", "*", "-", "/", "pow"]]
    
    # Используем корпус из Encyclopaedia Inflationaris
    corpus_path_1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "EncyclopaediaInflationaris.csv")
    corpus_path_2 = None
    out_file = "/kaggle/working/katz_standardised_encyclopaedia.csv"
    
    if not os.path.exists(corpus_path_1):
        print(f"⚠️ Файл {corpus_path_1} не найден. Используется заглушка.")
        return None
        
    try:
        # --- AUTO-FIX CSV: гарантируем формат Katz независимо от того, кто писал файл
        import pandas as _pd
        _df = _pd.read_csv(corpus_path_1)
        if "Filename" not in _df.columns or "Number" not in _df.columns:
            print(f"⚠️ CSV без колонок Katz ({_df.columns.tolist()}) — восстанавливаю формат")
            if "Filename" not in _df.columns:
                _df.insert(0, "Filename", [f"infl_model_{i:03d}" for i in range(1, len(_df) + 1)])
            if "Number" not in _df.columns:
                _df.insert(1, "Number", range(1, len(_df) + 1))
            if "v1_name" not in _df.columns:
                _df["v1_name"] = "x"
            _df.to_csv(corpus_path_1, index=False)
            print(f"✅ CSV починен на месте: {len(_df)} строк, колонки {_df.columns.tolist()}")
        del _pd, _df
        kp = KatzPrior(2, basis, corpus_path_1, out_file)
        print("✅ Katz Prior успешно инициализирован с МЕГА-БАЗИСОМ!")
        return kp
    except Exception as e:
        import traceback
        print("⚠️ Ошибка при создании KatzPrior:")
        traceback.print_exc()
        return None


# --- РЕЗОЛВЕР: Eq_N -> настоящая формула ---
def _build_equation_map_from_summary(filepath):
    """Метки Eq_N присваиваются main_jax.py по индексу строки equations.txt.
    Первичный источник — filtered_equations_list.txt рядом с summary (точные индексы),
    фолбэк — artifacts/{runname}/{comp}/equations.txt с 0-индексацией."""
    eq_map = {}
    sdir = os.path.dirname(filepath)

    filt = os.path.join(sdir, "filtered_equations_list.txt")
    if os.path.exists(filt):
        for ln in open(filt, encoding='utf-8', errors='ignore'):
            m = re.match(r'^#\s*(\d+)\s*:\s*(.+)$', ln.strip())
            if m:
                eq_map[f"Eq_{int(m.group(1))}"] = m.group(2).strip()

    if not eq_map:
        parts = os.path.abspath(filepath).replace('\\', '/').split('/')
        try:
            ridx = parts.index('result_jax_v2')
            runname = parts[ridx + 1]
            comp = parts[ridx + 2].replace('core_', 'comp_')
            for base in ('.', '/kaggle/working'):
                eqf = os.path.join(base, 'artifacts', runname, comp, 'equations.txt')
                if os.path.exists(eqf):
                    for i, ln in enumerate(open(eqf, encoding='utf-8', errors='ignore')):
                        if ln.strip():
                            eq_map[f"Eq_{i}"] = ln.strip()
                    break
        except (ValueError, IndexError):
            pass
    return eq_map

def parse_summary(filepath, top_n=20):

    models = []
    current = {}
    EQUATION_MAP = _build_equation_map_from_summary(filepath)
    if EQUATION_MAP:
        preview = ", ".join(f"{k} -> {v}" for k, v in sorted(EQUATION_MAP.items())[:4])
        print(f"✅ Маппинг формул: {len(EQUATION_MAP)} меток ({preview}...)")
    if not os.path.exists(filepath):
        return []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line.startswith("Уравнение :"):
                eq_name = line.split(":", 1)[1].strip()
                # Eq_N — метка; резолвим в настоящую формулу
                if eq_name in EQUATION_MAP:
                    current['label'] = eq_name
                    current['eq'] = EQUATION_MAP[eq_name]
                else:
                    current['eq'] = eq_name
            elif line.startswith("chi2"):
                current['chi2'] = float(line.split("=")[1].strip())
            elif line.startswith("k, dof"):
                parts = line.split("=")[1].split(",")
                current['k'] = int(parts[0].strip())
            elif line.startswith("λ"):
                current['log_lam'] = np.log10(float(line.split("=")[1].strip()))
            elif line.startswith("n "):
                current['n'] = float(line.split("=")[1].strip())
            elif line.startswith("a0,..."):
                import ast as _ast
                arr_str = line.split("=")[1].strip()
                try:
                    arr = [float(x) for x in _ast.literal_eval(arr_str)]
                except (ValueError, SyntaxError) as _e:
                    raise ValueError(f"Не разобрать a0,... = {arr_str!r}: {_e}")
                current['hubble_params'] = arr
                
                if len(arr) > 0:
                    x_opt = [current['log_lam'], current['n'], np.log10(arr[0])] + arr[1:]
                else:
                    x_opt = [current['log_lam'], current['n']]
                current['x_opt'] = np.array(x_opt)
                
                models.append(current)
                current = {}
    return models[:top_n]


def compute_fd_hessian(model, x_opt, eps=1e-4):
    from physics.model import LAMBDA_MIN_LOG, LAMBDA_MAX_LOG, N_MIN, N_MAX, A0_MIN_LOG, A0_MAX_LOG, A1_MIN, A1_MAX
    n = len(x_opt)
    x0 = np.asarray(x_opt, dtype=float)

    b_min = [LAMBDA_MIN_LOG, N_MIN]
    b_max = [LAMBDA_MAX_LOG, N_MAX]
    if n > 2:
        b_min.append(A0_MIN_LOG)
        b_max.append(A0_MAX_LOG)
        for _ in range(n - 3):
            b_min.append(A1_MIN)
            b_max.append(A1_MAX)

    eps_vec = eps * np.maximum(1.0, np.abs(x0))
    H = np.zeros((n, n))
    c0 = float(model.chi2(x0))
    for i in range(n):
        ei = eps_vec[i]
        for j in range(n):
            ej = eps_vec[j]
            if i == j:
                x_p = x0.copy(); x_p[i] = min(max(x0[i] + ei, b_min[i]), b_max[i])
                x_m = x0.copy(); x_m[i] = min(max(x0[i] - ei, b_min[i]), b_max[i])
                c_p, c_m = float(model.chi2(x_p)), float(model.chi2(x_m))
                if max(c_p, c_m) >= CHI2_BAD:
                    H[i, j] = np.nan
                    continue
                clamped_up = (x_p[i] - x0[i]) < 1e-12
                clamped_dn = (x0[i] - x_m[i]) < 1e-12
                if clamped_up:
                    # параметр на верхней границе: вторая разность внутрь
                    x_2m = x0.copy(); x_2m[i] = min(max(x0[i] - 2*ei, b_min[i]), b_max[i])
                    c_2m = float(model.chi2(x_2m))
                    if c_2m >= CHI2_BAD:
                        H[i, j] = np.nan
                    else:
                        H[i, j] = (c0 - 2.0 * c_m + c_2m) / (ei ** 2)
                elif clamped_dn:
                    # параметр на нижней границе: вторая разность внутрь
                    x_2p = x0.copy(); x_2p[i] = min(max(x0[i] + 2*ei, b_min[i]), b_max[i])
                    c_2p = float(model.chi2(x_2p))
                    if c_2p >= CHI2_BAD:
                        H[i, j] = np.nan
                    else:
                        H[i, j] = (c_2p - 2.0 * c_p + c0) / (ei ** 2)
                else:
                    h_eff = x_p[i] - x_m[i]
                    if h_eff <= 1e-15:
                        H[i, j] = np.nan
                    else:
                        H[i, j] = (c_p - 2.0 * c0 + c_m) / (h_eff ** 2)
            else:
                x_pp = x0.copy(); x_pp[i] = min(max(x0[i] + ei, b_min[i]), b_max[i]); x_pp[j] = min(max(x0[j] + ej, b_min[j]), b_max[j])
                x_pm = x0.copy(); x_pm[i] = min(max(x0[i] + ei, b_min[i]), b_max[i]); x_pm[j] = min(max(x0[j] - ej, b_min[j]), b_max[j])
                x_mp = x0.copy(); x_mp[i] = min(max(x0[i] - ei, b_min[i]), b_max[i]); x_mp[j] = min(max(x0[j] + ej, b_min[j]), b_max[j])
                x_mm = x0.copy(); x_mm[i] = min(max(x0[i] - ei, b_min[i]), b_max[i]); x_mm[j] = min(max(x0[j] - ej, b_min[j]), b_max[j])
                c_pp, c_pm = float(model.chi2(x_pp)), float(model.chi2(x_pm))
                c_mp, c_mm = float(model.chi2(x_mp)), float(model.chi2(x_mm))
                if max(c_pp, c_pm, c_mp, c_mm) >= CHI2_BAD:
                    H[i, j] = np.nan
                    continue
                dx_i = x_pp[i] - x_mp[i]
                dx_j = x_pp[j] - x_pm[j]
                if abs(dx_i * dx_j) < 1e-15:
                    H[i, j] = np.nan
                else:
                    H[i, j] = (c_pp - c_pm - c_mp + c_mm) / (dx_i * dx_j)
    # Регуляризация: плоские/вырожденные направления
    H = 0.5 * (H + H.T)
    try:
        w, V = np.linalg.eigh(H)
        wfin = w[np.isfinite(w)]
        wmax = float(np.max(wfin)) if wfin.size else 0.0
        floor = max(1e-12, 1e-12 * max(wmax, 1.0))
        w = np.maximum(w, floor)
        H = (V * w) @ V.T
    except np.linalg.LinAlgError:
        pass
    return H

def _get_prior_widths(x_opt):
    """V26: prior width для каждого параметра — для Sousa MDL, Fisher-penalty."""
    widths = [LAMBDA_MAX_LOG - LAMBDA_MIN_LOG, N_MAX - N_MIN]
    if len(x_opt) > 2:
        widths.append(A0_MAX_LOG - A0_MIN_LOG)
        for _ in range(len(x_opt) - 3):
            widths.append(A1_MAX - A1_MIN)
    return widths[:len(x_opt)]


def calculate_mdl(model, kp, compute_fisher=True, use_katz=False, fisher_cache=None):
    """MDL строго по paper 1 (Sousa et al., Eq. 18).

    Модификации (задокументированы):
    - prior_width_i вместо |theta_i| (параметры ненормированы)
    - Fisher в log-пространстве (log_lam, log_a0)
    - Katz только метка, не входит в MDL

    Возвращает: (mdl, k_nodes, log_prior, fisher, katz_failed, fisher_failed)
    """
    eq = model['eq']
    chi2 = model['chi2']
    p = len(model['x_opt'])
    _n_data = 4

    try:
        expr = sp.sympify(eq)
        k_nodes = len(list(sp.preorder_traversal(expr)))
        ops = set()
        for node in sp.preorder_traversal(expr):
            if node.is_Add: ops.add('+')
            elif node.is_Mul: ops.add('*')
            elif node.is_Pow: ops.add('^')
            elif node.is_Function: ops.add(node.func.__name__)
        n_unique = max(len(ops), 2)

        c_j_sum = 0.0
        for node in sp.preorder_traversal(expr):
            if isinstance(node, sp.Integer) and node > 1:
                c_j_sum += np.log(float(node))
            elif isinstance(node, sp.Rational):
                num = float(node.p); den = float(node.q)
                if num > 1: c_j_sum += np.log(num)
                if den > 1: c_j_sum += np.log(den)
    except Exception:
        k_nodes = p + 2
        n_unique = 2
        c_j_sum = 0.0

    fisher_penalty = 0.0
    fisher_failed = False
    if compute_fisher:
        cache_key = eq
        if fisher_cache is not None and cache_key in fisher_cache:
            fisher_penalty, fisher_failed = fisher_cache[cache_key]
        else:
            try:
                model_obj = ScalarTorsionModelJAX(eq, "mdl_calc")
                hessian = compute_fd_hessian(model_obj, model['x_opt'])
                diag = np.diag(hessian)
                if not np.all(np.isfinite(diag)) or np.any(diag <= 0):
                    raise ValueError("Non-positive or NaN Fisher diagonal")
                prior_widths = _get_prior_widths(model['x_opt'])
                for i, I_ii in enumerate(diag):
                    I_fisher = float(I_ii) / 2.0
                    theta_val = max(abs(prior_widths[i]), 1e-6)
                    fisher_penalty += 0.5 * np.log(I_fisher) + np.log(theta_val)
            except Exception:
                fisher_penalty = (p / 2.0) * np.log(_n_data)
                fisher_failed = True
            if fisher_cache is not None:
                fisher_cache[cache_key] = (fisher_penalty, fisher_failed)

    log_prior = None
    katz_failed = False
    if kp is not None:
        try:
            log_prior = float(kp.logprior(eq))
        except Exception:
            katz_failed = True
    else:
        katz_failed = True

    # Paper 1 Eq. 18:
    #  use_katz=False -> structure = k*log(n)   (universal MDL)
    #  use_katz=True  -> structure = -log P_Katz (заменяет k*log(n))
    #                     fallback на k*log(n), если Katz не посчитался
    if use_katz and log_prior is not None and not katz_failed:
        structure_term = -log_prior
    else:
        structure_term = k_nodes * np.log(n_unique)
    
    mdl = chi2/2.0 + structure_term - (p/2.0)*np.log(3.0) + c_j_sum + fisher_penalty
    return mdl, k_nodes, log_prior, fisher_penalty, katz_failed, fisher_failed

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runname", type=str)
    parser.add_argument("comp", type=int)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--katz-mode", choices=['no_katz', 'katz', 'both'], default='no_katz',
                        help="MDL вариант: no_katz (paper1 v1), katz (paper1 v2), both (оба)")
    args = parser.parse_args()
    
    kp = init_katz()
    if kp is None:
        print("⚠️ Katz не загружен. Доступен только режим no_katz.")
    
    base_dir = f"result_jax_v2/{args.runname}/core_{args.comp}"
    summary_files = [f for f in glob.glob(os.path.join(base_dir, "*", "summary_*.txt"))
                     if "MDL" not in os.path.basename(f)]
    
    if not summary_files:
        print(f"❌ Не найдено файлов summary.txt в {base_dir}")
        sys.exit(1)
    
    print(f"📄 Найдено {len(summary_files)} файлов summary от батчей.")
    
    # Читаем ВСЕ файлы и собираем модели в один список
    all_models = []
    seen_eqs = set()
    for sf in summary_files:
        batch_models = parse_summary(sf, top_n=1000) # Берем все из батча
        for m in batch_models:
            # Убираем дубликаты по названию уравнения
            eq_key = m.get('eq', '')
            if eq_key not in seen_eqs:
                seen_eqs.add(eq_key)
                all_models.append(m)
                
    print(f"📊 Всего уникальных моделей собрано из всех батчей: {len(all_models)}")
    
    # Сортируем по chi2 и берем top_n (если задан --top)
    all_models.sort(key=lambda x: x.get('chi2', 1e15))
    models = all_models[:args.top]
    if not models:
        print("❌ Не удалось распарсить ни одной модели.")
        sys.exit(1)
    
    print(f"📊 Загружено {len(models)} моделей")
    
    # Определяем режимы
    modes = []
    if args.katz_mode in ('no_katz', 'both'):
        modes.append(('no_katz', False))
    if args.katz_mode in ('katz', 'both'):
        if kp is None:
            print(f"⚠️ Режим 'katz' пропущен: Katz не загружен")
        else:
            modes.append(('katz', True))
    
    if not modes:
        print("❌ Нет доступных режимов. Выход.")
        sys.exit(1)
    
    # Fisher — один раз на модель
    print(f"\n🔬 Предвычисление Fisher ({len(models)} моделей)...")
    fisher_cache = {}
    for i, m in enumerate(models):
        print(f"  [{i+1}/{len(models)}] {m['eq']}...")
        calculate_mdl(m, kp, compute_fisher=True, use_katz=False, fisher_cache=fisher_cache)
    
    dir_name = base_dir
    base_name = f"combined_{args.comp}"
    
    # Обработка режимов
    for mode_name, use_katz in modes:
        print(f"\n{'='*60}")
        print(f"MDL РЕЖИМ: {mode_name.upper()}")
        print(f"{'='*60}")
        
        results = []
        n_katz_failed = 0
        n_fisher_failed = 0
        
        for m in models:
            mdl, k_nodes, log_prior, fisher, katz_failed, fisher_failed = \
                calculate_mdl(m, kp, compute_fisher=True, 
                             use_katz=use_katz, fisher_cache=fisher_cache)
            m_result = dict(m)
            m_result['mdl'] = mdl
            m_result['k_nodes'] = k_nodes
            m_result['katz'] = log_prior
            m_result['fisher'] = fisher
            m_result['katz_failed'] = katz_failed
            m_result['fisher_failed'] = fisher_failed
            results.append(m_result)
            if katz_failed: n_katz_failed += 1
            if fisher_failed: n_fisher_failed += 1
        
        print(f"  Katz failed: {n_katz_failed}/{len(models)}")
        print(f"  Fisher failed: {n_fisher_failed}/{len(models)}")
        
        results.sort(key=lambda x: x['mdl'])
        
        out_file = os.path.join(dir_name, f"summary_MDL_{mode_name}_{base_name}")
        with open(out_file, 'w', encoding='utf-8') as f:
            f.write(f"# СВОДКА MDL (режим: {mode_name})\n{'='*60}\n")
            if use_katz:
                f.write("# Формула: chi2/2 - log P_Katz - (p/2)log(3) + sum log c_j + Fisher\n")
            else:
                f.write("# Формула: chi2/2 + k*log(n) - (p/2)log(3) + sum log c_j + Fisher\n")
            f.write("\n")
            for i, m in enumerate(results):
                f.write(f"МЕСТО #{i+1}\n")
                f.write(f"Уравнение : {m['eq']}\n")
                f.write(f"chi2      = {m['chi2']:.4f}\n")
                f.write(f"Comp_Score= {m['mdl']:.4f}\n")
                f.write(f"k_nodes   = {m['k_nodes']}\n")
                katz_str = f"{m['katz']:.4f}" if m['katz'] is not None else "N/A"
                f.write(f"Katz      = {katz_str}\n")
                fisher_marker = "⚠️  " if m.get('fisher_failed', False) else ""
                f.write(f"{fisher_marker}Fisher    = {m['fisher']:.4f}\n\n")
        
        print(f"  ✅ Сохранено: {out_file}")
        print(f"  🏆 ТОП-3:")
        for i, m in enumerate(results[:3]):
            print(f"     {i+1}. {m['eq']} | MDL={m['mdl']:.2f}")
    
    print(f"\n{'='*60}\n✅ ГОТОВО\n{'='*60}")
