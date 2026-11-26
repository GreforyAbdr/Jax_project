#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os, sys, argparse
import numpy as np
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, AIES
import arviz as az
import corner
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from physics.model import ScalarTorsionModelJAX, LAMBDA_MIN_LOG, LAMBDA_MAX_LOG, N_MIN, N_MAX, A0_MIN_LOG, A0_MAX_LOG, A1_MIN, A1_MAX


def _fit_map_and_init(model, n_hubble, num_chains, n_walkers, seed=0):
    """MAP-фит через scipy + walkers вокруг него с малым джаффлом."""
    import numpy as np
    from scipy.optimize import minimize
    lo = np.array([LAMBDA_MIN_LOG, N_MIN] +
                  ([A0_MIN_LOG] if n_hubble > 0 else []) +
                  [A1_MIN] * max(0, n_hubble - 1))
    hi = np.array([LAMBDA_MAX_LOG, N_MAX] +
                  ([A0_MAX_LOG] if n_hubble > 0 else []) +
                  [A1_MAX] * max(0, n_hubble - 1))
    chi2_fn = model._chi2_jit
    def f(x):
        v = float(np.asarray(chi2_fn(jnp.array(x))))
        return v if np.isfinite(v) else 1e30
    rng = np.random.default_rng(seed)
    best, best_v = None, np.inf
    for _ in range(8):  # мультистарт: Nelder-Mead локальный
        s = lo + (hi - lo) * rng.uniform(0.05, 0.95, size=lo.size)
        try:
            r = minimize(f, s, method="Nelder-Mead", options={"maxiter": 3000})
        except Exception:
            continue
        if r.fun < best_v and np.all(r.x >= lo) and np.all(r.x <= hi):
            best, best_v = r.x.copy(), r.fun
    if best is None:
        best = (lo + hi) / 2
        best_v = f(best)
    print(f"  MAP-фит: chi2 = {best_v:.4f} при x = {np.round(best, 4)}")

    scale = 0.05 * (hi - lo)
    init = np.empty((num_chains, n_walkers, lo.size))
    for c in range(num_chains):
        for w in range(n_walkers):
            for _ in range(50):  # джаффл до попадания в конечную область chi2
                x = np.clip(best + rng.normal(0, scale), lo, hi)
                v = float(np.asarray(chi2_fn(jnp.array(x))))
                if np.isfinite(v) and v < 1e12:
                    init[c, w] = x
                    break
            else:
                init[c, w] = best
    return init, best_v


def run_mcmc(eq, runname, comp, num_warmup=1000, num_samples=2000, n_walkers=32):
    print(f"🚀 Запуск MCMC (AIES) для: {eq}")
    model = ScalarTorsionModelJAX(eq, "mcmc")
    n_hubble = model.n_hubble_params

    def numpyro_model():
        log_lam = numpyro.sample("log_lam", dist.Uniform(LAMBDA_MIN_LOG, LAMBDA_MAX_LOG))
        n_val = numpyro.sample("n", dist.Uniform(N_MIN, N_MAX))
        
        params = [log_lam, n_val]
        if n_hubble > 0:
            log_a0 = numpyro.sample("log_a0", dist.Uniform(A0_MIN_LOG, A0_MAX_LOG))
            params.append(log_a0)
            for i in range(1, n_hubble):
                a_i = numpyro.sample(f"a{i}", dist.Uniform(A1_MIN, A1_MAX))
                params.append(a_i)
        
        x_full = jnp.array(params)
        chi2_val = model._chi2_jit(x_full)
        numpyro.factor("chi2_likelihood", -0.5 * chi2_val)

    # V31: 4 независимых ensemble-цепи. R-hat при num_chains=1 вырождается
    # в split-R-hat по одной цепи и не отражает межцепную дисперсию —
    # неверный диагностик для AIES. 4 × walkers = осмысленный rank-normalized R-hat.
    _num_chains = 4
    _n_walkers_even = n_walkers if n_walkers % 2 == 0 else n_walkers + 1
    # Фикс: AIES принимает num_walkers, а MCMC принимает num_chains
    # AIES не принимает num_walkers/num_chains; число цепей задается в MCMC
    kernel = AIES(numpyro_model)
    mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples,
                num_chains=_n_walkers_even, chain_method='vectorized')
    
    print(f"  Прогрев: {num_warmup}, Сэмплов: {num_samples}, "
          f"Walkers: {_n_walkers_even} × {_num_chains} chains "
          f"= {_n_walkers_even * _num_chains} total")
    rng_key = jax.random.PRNGKey(0)

    init, map_chi2 = _fit_map_and_init(model, n_hubble, _num_chains, _n_walkers_even)
    # numpyro ждёт init_params как dict {сайт: массив с ведущей осью num_chains}.
    # Пространство Uniform: пробуем log-долю, logit-долю и сырые значения;
    # берём вариант, чьё mean(log_lam) после прогона ближе к MAP.
    init2d = np.asarray(init[0])  # (n_walkers, dim)
    _lo = np.array([LAMBDA_MIN_LOG, N_MIN]
                   + ([A0_MIN_LOG] if n_hubble > 0 else [])
                   + [A1_MIN] * max(0, n_hubble - 1))
    _hi = np.array([LAMBDA_MAX_LOG, N_MAX]
                   + ([A0_MAX_LOG] if n_hubble > 0 else [])
                   + [A1_MAX] * max(0, n_hubble - 1))
    _names = ["log_lam", "n"] + (["log_a0"] if n_hubble > 0 else []) \
             + [f"a{i}" for i in range(1, n_hubble)]
    _frac = (init2d - _lo) / (_hi - _lo)
    from jax.scipy.special import logit as _jlogit
    _variants = {
        "log-frac": {nm: np.log(np.clip(_frac[:, k], 1e-6, None))
                     for k, nm in enumerate(_names)},
        "logit":    {nm: np.asarray(_jlogit(jnp.clip(jnp.asarray(_frac[:, k]), 1e-6, 1 - 1e-6)))
                     for k, nm in enumerate(_names)},
        "raw":      {nm: init2d[:, k] for k, nm in enumerate(_names)},
    }
    _best_d, _best_tag, _best_m = None, None, None
    for _tag, _ip in _variants.items():
        _m = MCMC(AIES(numpyro_model), num_warmup=num_warmup, num_samples=num_samples,
                  num_chains=_n_walkers_even, chain_method='vectorized')
        try:
            _m.run(rng_key, init_params=_ip)
        except (ValueError, TypeError) as _e:
            print(f"  init[{_tag}]: отклонено ({_e})")
            continue
        _mean_ll = float(np.mean(np.asarray(_m.get_samples()["log_lam"])))
        _d = abs(_mean_ll - float(init2d[0, 0]))
        print(f"  init[{_tag}]: mean(log_lam) = {_mean_ll:.3f}, |откл. от MAP| = {_d:.3f}")
        if _best_d is None or _d < _best_d:
            _best_d, _best_tag, _best_m = _d, _tag, _m
        if _d < 2.0:
            break
    if _best_m is None:
        raise RuntimeError("init_params: ни один вариант инициализации не принят")
    mcmc = _best_m
    print(f"  init: вариант '{_best_tag}' принят")
    
    samples = mcmc.get_samples()
    out_dir = f"result_jax_v2/{runname}/core_{comp}/mcmc"
    os.makedirs(out_dir, exist_ok=True)
    
    idata = az.from_numpyro(mcmc)
    summary = az.summary(idata)
    summary_path = os.path.join(out_dir, f"mcmc_summary_{eq.replace(' ', '_').replace('/', '_')}.txt")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, 'w') as f:
        f.write(summary.to_string())
    print(f"\n✅ Оценки сохранены: {summary_path}")
    print(summary)
    
    def _flat(s): return np.asarray(s).reshape(-1)
        
    param_names = ["log_lam", "n"]
    flat_samples = [_flat(samples["log_lam"]), _flat(samples["n"])]
    if n_hubble > 0:
        param_names.append("log_a0")
        flat_samples.append(_flat(samples["log_a0"]))
        for i in range(1, n_hubble):
            param_names.append(f"a{i}")
            flat_samples.append(_flat(samples[f"a{i}"]))
    
    flat_samples = np.vstack(flat_samples).T
    fig = corner.corner(flat_samples, labels=param_names, quantiles=[0.16, 0.5, 0.84], show_titles=True)
    plot_path = os.path.join(out_dir, f"corner_{eq.replace(' ', '_').replace('/', '_')}.png")
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    fig.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"✅ Corner plot сохранен: {plot_path}")
    
    rhat = az.rhat(idata)
    print("\n📊 Проверка сходимости (R-hat):")
    print(rhat)
    # V31: to_array().max() устойчивее float(rhat[var]) для 0-d DataArray
    rhat_max = float(rhat.to_array().max())
    if rhat_max < 1.1:
        print(f"✅ Сходимость достигнута (max R-hat = {rhat_max:.4f} < 1.1)")
    else:
        print(f"⚠️ max R-hat = {rhat_max:.4f} > 1.1 — нужно больше сэмплов.")
    try:
        ess = az.ess(idata)
        ess_min = float(ess.to_array().min())
        print(f"📊 min ESS = {ess_min:.1f} (рекомендуется > 400)")
    except Exception:
        pass

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runname", type=str)
    parser.add_argument("comp", type=int)
    parser.add_argument("--eq", type=str, required=True)
    parser.add_argument("--num_warmup", type=int, default=1000)
    parser.add_argument("--num_samples", type=int, default=2000)
    parser.add_argument("--n_walkers", type=int, default=32)
    
    args = parser.parse_args()
    run_mcmc(eq=args.eq, runname=args.runname, comp=args.comp, num_warmup=args.num_warmup, num_samples=args.num_samples, n_walkers=args.n_walkers)
