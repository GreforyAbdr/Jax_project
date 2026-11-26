# -*- coding: utf-8 -*-
"""Патч-3 statistics/mcmc.py: init_params как dict сайтов + выбор пространства."""
import re

PATH = "/kaggle/working/statistics/mcmc.py"
src = open(PATH, encoding="utf-8").read()

pattern = re.compile(
    r"    init, map_chi2 = _fit_map_and_init.*?"
    r"print$f\"  init: вариант '\{_best_tag\}' принят\"$",
    re.DOTALL,
)

NEW_BLOCK = """    init, map_chi2 = _fit_map_and_init(model, n_hubble, _num_chains, _n_walkers_even)
    # numpyro ждёт init_params как dict {сайт: массив с ведущей осью num_chains}.
    # Пространство: для Uniform numpyro либо x = a + (b-a)*exp(z) (z = log-доля),
    # либо x = a + (b-a)*sigmoid(u) (u = logit-доля). Пробуем оба + сырые значения,
    # выбираем вариант, чьё mean(log_lam) ближе к MAP.
    init2d = np.asarray(init[0])  # (n_walkers, dim)
    _lo = np.array([LAMBDA_MIN_LOG, N_MIN]
                   + ([A0_MIN_LOG] if n_hubble > 0 else [])
                   + [A1_MIN] * max(0, n_hubble - 1))
    _hi = np.array([LAMBDA_MAX_LOG, N_MAX]
                   + ([A0_MAX_LOG] if n_hubble > 0 else [])
                   + [A1_MAX] * max(0, n_hubble - 1))
    _names = ["log_lam", "n"] + (["log_a0"] if n_hubble > 0 else []) \\
             + [f"a{i}" for i in range(1, n_hubble)]
    _frac = (init2d - _lo) / (_hi - _lo)
    from jax.scipy.special import logit as _jlogit
    _variants = {
        "log-frac": {nm: np.log(np.clip(_frac[:, i], 1e-6, None))
                     for i, nm in enumerate(_names)},
        "logit":    {nm: np.asarray(_jlogit(jnp.clip(jnp.asarray(_frac[:, i]), 1e-6, 1 - 1e-6)))
                     for i, nm in enumerate(_names)},
        "raw":      {nm: init2d[:, i] for i, nm in enumerate(_names)},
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
    print(f"  init: вариант '{_best_tag}' принят")"""

src2, n = pattern.subn(lambda m: NEW_BLOCK, src)
assert n == 1, f"блок инициализации не найден (совпадений: {n})"
open(PATH, "w", encoding="utf-8").write(src2)
print("✅ Патч-3 применён: init_params как dict + автоподбор пространства.")
