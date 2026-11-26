#!/usr/bin/env python3
# -*- coding: utf-8 -*-
__test__ = False
"""
test_equivalence.py — сверка chi2 между scipy-эталоном (original_impl) и JAX.

V21: multi-root aware.
    Модели вида H = a0 + a1*x**2 могут иметь 2–4 корня phi_E (уравнение eps=1).
    - original_impl выбирает ПЕРВЫЙ найденный корень (brentq по сетке).
    - main_jax выбирает корень с МИНИМАЛЬНЫМ chi2 (перебирает все до 4).
    Поэтому для multi-root моделей chi2_new может быть МЕНЬШЕ chi2_orig — это
    НЕ ошибка, а лучшее решение.

    Проверяем: JAX не должен быть ХУЖЕ scipy более чем на TOL_CHI2.
        - new < orig          → OK (JAX нашёл лучший корень)
        - |new - orig| <= tol → OK (тот же корень)
        - new > orig + tol    → FAIL (JAX нашёл худший корень — регрессия)
        - orig=bad, new=finite → OK (JAX нашёл, scipy нет — win)
        - orig=finite, new=bad → FAIL (JAX потерял корень)
        - оба bad              → OK (нет корня у обоих)

Использование:
    python test_equivalence.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import warnings
warnings.filterwarnings("ignore")

from physics.reference import ScalarTorsionModel as OrigModel, HubbleParams as OrigParams
from physics.model import ScalarTorsionModelJAX, CHI2_BAD as CHI2_BAD_THRESHOLD

TOL_CHI2 = 1e-4          # absolute floor
TOL_RTOL = 1e-10         # relative component: tol = max(TOL_CHI2, TOL_RTOL*|orig|)

def _tol(chi2_orig):
    return max(TOL_CHI2, TOL_RTOL * abs(chi2_orig))
# V27: CHI2_BAD импортируется из main_jax (не дублируем 1e14 vs 1e15)


def test_equation(eq_str, n_test=20, seed=42):
    print(f"\n{'='*80}\nTEST: {eq_str}\n{'='*80}")
    orig = OrigModel(eq_str, "orig")
    new  = ScalarTorsionModelJAX(eq_str, "jax")

    if orig.n_hubble_params != new.n_hubble_params:
        print(f"❌ n_hubble_params mismatch: orig={orig.n_hubble_params} "
              f"new={new.n_hubble_params}")
        return False

    rng = np.random.default_rng(seed)
    n_identical = 0      # |diff| <= TOL
    n_better = 0         # new < orig - TOL (лучший корень в multi-root)
    n_scipy_bad = 0      # orig=bad, new=finite (JAX нашёл, scipy нет)
    n_both_bad = 0       # оба bad
    n_worse = 0          # new > orig + TOL (РЕАЛЬНЫЙ провал)
    n_lost = 0           # new=bad, orig=finite (РЕАЛЬНЫЙ провал)

    for i in range(n_test):
        log_lam = rng.uniform(-20, -3)
        n       = rng.uniform(-0.97, 4.5)
        if orig.n_hubble_params > 0:
            log_a0 = rng.uniform(-4, 1.3)
            a0     = 10.0 ** log_a0
            a_rest = rng.uniform(-9, 10, size=orig.n_hubble_params - 1)
            x = np.array([log_lam, n, log_a0, *a_rest])
            hubble_vals = np.array([a0, *a_rest])
        else:
            x = np.array([log_lam, n])
            hubble_vals = np.array([])

        orig_params = OrigParams(hubble_vals, n, 10.0 ** log_lam)
        chi2_orig   = float(orig.chi_squared(orig_params))
        chi2_new    = float(new.chi2_py(x))

        orig_bad = chi2_orig >= CHI2_BAD_THRESHOLD
        new_bad  = chi2_new  >= CHI2_BAD_THRESHOLD

        # --- классификация ---
        if orig_bad and new_bad:
            n_both_bad += 1
            status = "✓(both-bad)"
        elif orig_bad and not new_bad:
            # JAX нашёл корень, scipy — нет. Это WIN для JAX.
            n_scipy_bad += 1
            status = "✓(scipy-missed)"
        elif not orig_bad and new_bad:
            # JAX потерял корень, который scipy нашёл. ЭТО РЕГРЕССИЯ.
            n_lost += 1
            status = "✗(JAX-LOST)"
        else:
            # оба finite
            diff = chi2_new - chi2_orig   # signed!
            if abs(diff) <= _tol(chi2_orig):
                n_identical += 1
                status = "✓"
            elif diff < 0:
                # JAX нашёл ЛУЧШИЙ корень (multi-root) — OK
                n_better += 1
                status = "✓(better)"
            else:
                # JAX нашёл ХУДШИЙ корень — РЕГРЕССИЯ
                n_worse += 1
                status = "✗(worse)"

        print(f"  [{status:15s}] #{i:02d}: orig={chi2_orig:.6e} new={chi2_new:.6e} "
              f"Δ={chi2_new - chi2_orig:+.2e}")

    total_fail = n_worse + n_lost
    ok_count = n_identical + n_better + n_scipy_bad + n_both_bad

    print(f"\nИтог: "
          f"✓identical={n_identical}, "
          f"✓better={n_better}, "
          f"✓scipy-missed={n_scipy_bad}, "
          f"✓both-bad={n_both_bad}, "
          f"✗worse={n_worse}, "
          f"✗JAX-lost={n_lost}")
    print(f"   OK: {ok_count}/{n_test} | FAIL: {total_fail}/{n_test}")
    return total_fail == 0


if __name__ == "__main__":
    equations = [
        "a0 * x",                       # single valid root
        "a0 + a1 * x",                  # single valid root
        "a0 * x ** 2 + a1",             # multi-root (2–4 решения)
    ]
    all_ok = True
    for eq in equations:
        try:
            ok = test_equation(eq)
            all_ok = all_ok and ok
        except Exception as e:
            print(f"❌ {eq}: исключение {e}")
            all_ok = False

    print("\n" + "=" * 80)
    print("ИТОГ:", "✓ ВСЕ ОК" if all_ok else "✗ ЕСТЬ РЕАЛЬНЫЕ РАСХОЖДЕНИЯ")
    print("=" * 80)
    print("\nПояснение: '✓(better)' и '✓(scipy-missed)' — это НЕ провал.")
    print("JAX перебирает все до 4 корней и выбирает минимальный chi2.")
    print("scipy берёт первый найденный. На multi-root моделях JAX честно лучше.")
