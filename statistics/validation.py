#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os, sys, re, glob, argparse
import numpy as np
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg') # Для работы без дисплея на Kaggle
import matplotlib.pyplot as plt
from physics.model import ScalarTorsionModelJAX, CHI2_BAD


def _build_equation_map_from_summary(filepath):
    """Переводит Eq_N в реальные формулы из equations.txt."""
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

def parse_summary(filepath, top_n=3):
    """Читает summary.txt и возвращает список словарей с параметрами топ-N моделей."""
    if not os.path.exists(filepath):
        print(f"❌ Файл {filepath} не найден!")
        return []
        

    models = []
    current = {}
    EQUATION_MAP = _build_equation_map_from_summary(filepath)
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line.startswith("Уравнение :"):
                eq_name = line.split(":", 1)[1].strip()
                if eq_name in EQUATION_MAP:
                    current['label'] = eq_name
                    current['eq'] = EQUATION_MAP[eq_name]
                else:
                    current['eq'] = eq_name
            elif line.startswith("chi2"):
                # V33: унифицировали с model_selection.parse_summary —
                # оба парсера должны выдавать одинаковый набор полей.
                current['chi2'] = float(line.split("=")[1].strip())
            elif line.startswith("k, dof"):
                _parts = line.split("=")[1].split(",")
                current['k'] = int(_parts[0].strip())
            elif line.startswith("λ"):
                current['log_lam'] = np.log10(float(line.split("=")[1].strip()))
            elif line.startswith("n ") or line.startswith("n="):
                current['n'] = float(line.split("=")[1].strip())
            elif line.startswith("a0,..."):
                import ast as _ast
                arr_str = line.split("=")[1].strip()
                try:
                    arr = [float(x) for x in _ast.literal_eval(arr_str)]
                except (ValueError, SyntaxError) as _e:
                    raise ValueError(f"Не разобрать a0,... = {arr_str!r}: {_e}")
                current['hubble_params'] = arr
                
                # Собираем x_opt
                if len(arr) > 0:
                    x_opt = [current['log_lam'], current['n'], np.log10(arr[0])] + arr[1:]
                else:
                    x_opt = [current['log_lam'], current['n']]
                current['x_opt'] = np.array(x_opt)
                
                models.append(current)
                current = {}
                
    return models[:top_n]


def compute_fd_hessian(model, x_opt, eps=1e-4):
    # V31: относительный шаг — параметры разных масштабов
    # (log_lam ∈ [-20,-3], n ∈ [-1,5], log_a0 ∈ [-4,1.3]).
    n = len(x_opt)
    x0 = np.asarray(x_opt, dtype=float)
    eps_vec = eps * np.maximum(1.0, np.abs(x0))
    H = np.zeros((n, n))
    for i in range(n):
        ei = eps_vec[i]
        for j in range(n):
            ej = eps_vec[j]
            x_pp = x0.copy(); x_pp[i] += ei; x_pp[j] += ej
            x_pm = x0.copy(); x_pm[i] += ei; x_pm[j] -= ej
            x_mp = x0.copy(); x_mp[i] -= ei; x_mp[j] += ej
            x_mm = x0.copy(); x_mm[i] -= ei; x_mm[j] -= ej
            c_pp = float(model.chi2(x_pp)); c_pm = float(model.chi2(x_pm))
            c_mp = float(model.chi2(x_mp)); c_mm = float(model.chi2(x_mm))
            if max(c_pp, c_pm, c_mp, c_mm) >= CHI2_BAD:
                H[i, j] = np.nan
            else:
                H[i, j] = (c_pp - c_pm - c_mp + c_mm) / (4.0 * ei * ej)
    return H

def analyze_model(model_data, plot_dir):
    eq = model_data['eq']
    x_opt = model_data['x_opt']
    print(f"\n🔬 Анализ модели: {eq}")
    
    try:
        model = ScalarTorsionModelJAX(eq, "test")
        params = ()
        if len(x_opt) > 2:
            a0 = 10.0 ** x_opt[2]
            a_rest = [x_opt[i] for i in range(3, len(x_opt))]
            params = (a0, *a_rest)
            
        # 1. ФИШЕР (Идентифицируемость)
        try:
            hessian = compute_fd_hessian(model, x_opt)
            if np.all(np.isfinite(hessian)):
                cond = float(np.linalg.cond(hessian))
            else:
                cond = np.inf
            
            if cond < 1e5:
                fisher_status = f"GOOD (cond={cond:.1e})"
            elif cond < 1e7:
                fisher_status = f"DEGENERATE (cond={cond:.1e})"
            else:
                fisher_status = f"BAD (cond={cond:.1e})"
        except Exception as e:
            fisher_status = f"ERROR ({type(e).__name__})"
            cond = 999999.0
            
        # 2. Физические параметры
        obs = model.compute_observables(x_opt)
        
        if obs is None:
            print("   ❌ Модель не дала физических наблюдаемых (None)")
            return
            
        phi_E = obs['phi_E']
        phi_I = obs['phi_I']
        
        # Trans-Planckian (Скачок поля > 1 в планковских единицах)
        delta_phi = abs(phi_I - phi_E)
        trans_planckian = "TRUE" if delta_phi > 1.0 else "FALSE"
        
        # Graceful Exit (eps = 1)
        eps_E = float(model._eps(phi_E, *params))
        graceful_exit = "OK" if abs(eps_E - 1.0) < 1e-3 else f"FAILED (eps={eps_E:.3f})"
        
        # 3. Потенциал (Boundedness)
        # V30: центрируем на [phi_E, phi_I] + широкий фон.
        # Было linspace(-10,10) — при phi_I~100 ложный OK (V<0 за пределами).
        _lo = min(phi_E, phi_I)
        _hi = max(phi_E, phi_I)
        _margin = max(2.0, 0.5 * (_hi - _lo))
        _scale = max(abs(_lo), abs(_hi), 10.0)
        _core = np.linspace(_lo - _margin, _hi + _margin, 150)
        _bg = np.linspace(-20.0 * _scale, 20.0 * _scale, 100)
        phi_grid = np.unique(np.concatenate([_core, _bg]))
        phi_grid = phi_grid[np.isfinite(phi_grid)]
        V_vals = np.empty(len(phi_grid))
        n_val = x_opt[1]
        lam = 10.0 ** x_opt[0]
        
        for i, p in enumerate(phi_grid):
            H_p = float(model.H_func(p, *params))
            eps_p = float(model._eps(p, *params))
            # Правильный потенциал (Chervon-Fomin)
            if H_p > 0:
                V_vals[i] = (H_p ** (n_val + 2) / (lam ** n_val)) * (3.0 - (n_val + 1) * eps_p)
            else:
                V_vals[i] = np.nan
                
        finite_mask = np.isfinite(V_vals)
        n_invalid = int(np.sum(~finite_mask))
        if not np.any(finite_mask):
            bounded_v = f"N/A (no finite H; {n_invalid}/{len(V_vals)} pts)"
        elif np.all(V_vals[finite_mask] > 0):
            bounded_v = "OK" if n_invalid == 0 else f"OK ({n_invalid}/{len(V_vals)} pts H<=0)"
        else:
            n_neg = int(np.sum(V_vals[finite_mask] <= 0))
            bounded_v = f"FAILED (V<=0 at {n_neg}/{len(V_vals)} pts)"
        
        # 4. Строим график
        plt.figure(figsize=(8, 5))
        plt.plot(phi_grid, V_vals, color='blue', lw=2)
        plt.title(f"Потенциал V(phi) для {eq}")
        plt.xlabel("phi")
        plt.ylabel("V(phi)")
        plt.grid(True, alpha=0.3)
        
        import hashlib
        # Добавляем хэш, чтобы избежать совпадений имен (a0/x и a0*x)
        eq_hash = hashlib.md5(eq.encode()).hexdigest()[:6]
        safe_eq_name = re.sub(r'[^a-zA-Z0-9]', '_', eq)[:20]
        plot_path = os.path.join(plot_dir, f"potential_{safe_eq_name}_{eq_hash}.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        # Вывод в консоль
        print(f"   Fisher Matrix  : {fisher_status}")
        print(f"   Graceful Exit  : {graceful_exit}")
        print(f"   Boundedness    : {bounded_v}")
        print(f"   Trans-Planckian: {trans_planckian} (delta_phi={delta_phi:.2f})")
        print(f"   📈 График сохранен: {plot_path}")
        
    except Exception as e:
        print(f"   ❌ Ошибка при анализе: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runname", type=str, help="Имя базиса (например, torsion_maths)")
    parser.add_argument("comp", type=int, help="Сложность (например, 4)")
    parser.add_argument("--top", type=int, default=3, help="Сколько топ-моделей анализировать")
    parser.add_argument("--run", type=str, default=None, help="Чанк, например ceperat__100_149")
    parser.add_argument("--eq", type=str, default=None, help="Анализировать только эту формулу")
    args = parser.parse_args()
    
    # Ищем последний summary.txt
    base_dir = f"result_jax_v2/{args.runname}/core_{args.comp}"
    summary_files = [f for f in glob.glob(os.path.join(base_dir, "**", "summary_*.txt"), recursive=True)
                     if "MDL" not in os.path.basename(f)]
    if getattr(args, "run", None):
        summary_files = [f for f in summary_files if args.run in f]
    if not summary_files:
        print(f"   подсказка: в result_jax_v2 есть: {sorted(os.listdir(chr(114)+chr(101)+chr(115)+chr(117)+chr(108)+chr(116)+chr(95)+chr(106)+chr(97)+chr(120)+chr(95)+chr(118)+chr(50)))}")
    
    if not summary_files:
        print(f"❌ Не найдено файлов summary.txt в {base_dir}")
        sys.exit(1)
        
    latest_summary = max(summary_files, key=os.path.getctime)
    print(f"📄 Читаем файл: {latest_summary}")
    
    # Создаем папку для графиков
    plot_dir = os.path.join(os.path.dirname(latest_summary), "plots")
    os.makedirs(plot_dir, exist_ok=True)
    
    # Парсим и анализируем
    models = parse_summary(latest_summary, top_n=100 if args.eq else args.top)
    if args.eq:
        norm = lambda s: (s or "").replace(" ", "")
        want = norm(args.eq)
        models = [m for m in models if want in {norm(m.get("eq")), norm(m.get("label"))}]
        print(f"Фильтр --eq: осталось {len(models)} моделей")
        if not models:
            print(f"Формула {args.eq} не найдена в этом summary — проверьте чанк")
            sys.exit(1)
    print(f"📊 Найдено {len(models)} моделей для анализа.")
    
    for m in models:
        analyze_model(m, plot_dir)
        
    print("\n✅ Анализ завершен!")
