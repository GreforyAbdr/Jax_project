#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os, sys, argparse, re
import numpy as np
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from physics.model import ScalarTorsionModelJAX, jax_shade_optimize
from physics.model import LAMBDA_MIN_LOG, LAMBDA_MAX_LOG, A0_MIN_LOG, A0_MAX_LOG, A1_MIN, A1_MAX, CHI2_BAD

def run_profile_likelihood(eq, runname, comp, n_steps=15):
    print(f"🔬 Запуск Profile Likelihood для: {eq}")
    model = ScalarTorsionModelJAX(eq, "profile")
    n_hubble = model.n_hubble_params
    
    b_min = [LAMBDA_MIN_LOG]
    b_max = [LAMBDA_MAX_LOG]
    if n_hubble > 0:
        b_min.append(A0_MIN_LOG)
        b_max.append(A0_MAX_LOG)
        for i in range(1, n_hubble):
            b_min.append(A1_MIN)
            b_max.append(A1_MAX)
            
    bounds_min = jnp.array(b_min, dtype=jnp.float64)
    bounds_max = jnp.array(b_max, dtype=jnp.float64)
    
    n_grid = np.linspace(-0.97, 1.5, n_steps)
    # V26: гарантируем n=0 в сетке — иначе вывод "n=0 (ОТО) исключена"
    # на деле оценивается при ближайшей точке (~±0.088), что даёт неверный вывод.
    if not np.any(np.isclose(n_grid, 0.0)):
        n_grid = np.unique(np.concatenate([n_grid, [0.0]]))
    chi2_vals = []
    
    print(f"Сканируем n от {n_grid[0]:.2f} до {n_grid[-1]:.2f} ({len(n_grid)} точек)...")
    
    for i, n_val in enumerate(n_grid):
        def chi2_fn(x_free, n_val):
            x_full = jnp.concatenate([x_free[:1], jnp.array([n_val]), x_free[1:]])
            return model._chi2_impl(x_full)
            
        def run_shade(bmin, bmax, k, n_val):
            return jax_shade_optimize(chi2_fn, bmin, bmax, pop_size=50, max_gens=100, key=k, extra_args=(n_val,))
            
        best_x, best_f = jax.jit(run_shade)(bounds_min, bounds_max, jax.random.PRNGKey(i), n_val)
        chi2_val = float(best_f)
        
        if chi2_val >= CHI2_BAD:
            chi2_vals.append(np.nan)
            print(f"  n = {n_val:+.2f} | chi2 = BAD")
        else:
            chi2_vals.append(chi2_val)
            print(f"  n = {n_val:+.2f} | chi2 = {chi2_val:.2f}")
            
    chi2_vals = np.array(chi2_vals)
    min_chi2 = np.nanmin(chi2_vals)
    delta_chi2 = chi2_vals - min_chi2
    
    plt.figure(figsize=(8, 5))
    plt.plot(n_grid, delta_chi2, 'o-', color='blue', lw=2, label=r'\(\Delta\chi^2\)')
    plt.axhline(3.84, color='red', linestyle='--', label='95% CL')
    plt.axvline(0, color='green', linestyle=':', label='n = 0 (OTО)')
    plt.xlabel(r'Параметр \(n\)', fontsize=14)
    plt.ylabel(r'\(\Delta\chi^2\)', fontsize=14)
    plt.title(f'Profile Likelihood: {eq}', fontsize=16)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    os.makedirs(f"result_jax_v2/{runname}/core_{comp}/plots", exist_ok=True)
    safe_eq = re.sub(r'[^a-zA-Z0-9]', '_', eq)[:20]
    plot_path = f"result_jax_v2/{runname}/core_{comp}/plots/profile_{safe_eq}.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✅ График сохранен: {plot_path}")
    
    idx_zero = np.argmin(np.abs(n_grid))
    # V30: различаем 'BAD везде' (невозможно определить) от 'согласуется'
    if not np.any(np.isfinite(delta_chi2)):
        print("⚠️ ВЫВОД: невозможно определить (все chi2 = BAD)")
    elif np.isfinite(delta_chi2[idx_zero]) and delta_chi2[idx_zero] > 3.84:
        print(f"🚨 ВЫВОД: n=0 (ОТО) исключена! (Delta chi2 при n=0 = {delta_chi2[idx_zero]:.2f} > 3.84)")
    else:
        print(f"✅ ВЫВОД: n=0 (ОТО) согласуется с данными")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runname", type=str)
    parser.add_argument("comp", type=int)
    parser.add_argument("--eq", type=str, required=True)
    args = parser.parse_args()
    run_profile_likelihood(args.eq, args.runname, args.comp)
