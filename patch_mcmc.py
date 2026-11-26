# -*- coding: utf-8 -*-
"""Патч statistics/mcmc.py: MAP-инициализация walkers + safe-имена файлов."""
import re

PATH = "/kaggle/working/statistics/mcmc.py"
src = open(PATH, encoding="utf-8").read()

if "_fit_map_and_init" in src:
    print("ℹ️ Патч уже применён — ничего не делаю.")
else:
    HELPER = '''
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


def run_mcmc('''

    # 1) Вставить хелпер перед run_mcmc
    assert "def run_mcmc(" in src, "не найден def run_mcmc"
    src = src.replace("def run_mcmc(", HELPER, 1)

    # 2) Заменить блок запуска: добавить инициализацию из MAP
    old_run = "    rng_key = jax.random.PRNGKey(0)\n    mcmc.run(rng_key)"
    new_run = """    rng_key = jax.random.PRNGKey(0)

    init, map_chi2 = _fit_map_and_init(model, n_hubble, _num_chains, _n_walkers_even)
    try:                      # основной путь: явная инициализация walkers
        mcmc.run(rng_key, init_params=init)
    except (ValueError, TypeError):
        init2 = np.concatenate(list(init), axis=0)  # запас: без оси цепей
        mcmc.run(rng_key, init_params=init2)"""
    assert old_run in src, "не найден блок mcmc.run(rng_key)"
    src = src.replace(old_run, new_run, 1)

    # 3) Safe-имена файлов (слэш в формулах ломал пути)
    src = src.replace('f"mcmc_summary_{eq.replace(\' \', \'_\')}.txt"',
                      'f"mcmc_summary_{eq.replace(\' \', \'_\').replace(\'/\', \'_\')}.txt"', 1)
    src = src.replace('f"corner_{eq.replace(\' \', \'_\')}.png"',
                      'f"corner_{eq.replace(\' \', \'_\').replace(\'/\', \'_\')}.png"', 1)

    open(PATH, "w", encoding="utf-8").write(src)
    print("✅ Патч применён: MAP-инициализация + safe-имена файлов.")
