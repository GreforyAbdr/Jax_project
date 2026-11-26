# -*- coding: utf-8 -*-
"""Патч-2 statistics/mcmc.py: форма (n_walkers, dim) + пространство init_params."""
PATH = "/kaggle/working/statistics/mcmc.py"
src = open(PATH, encoding="utf-8").read()

OLD = """    init, map_chi2 = _fit_map_and_init(model, n_hubble, _num_chains, _n_walkers_even)
    try:                      # основной путь: явная инициализация walkers
        mcmc.run(rng_key, init_params=init)
    except (ValueError, TypeError):
        init2 = np.concatenate(list(init), axis=0)  # запас: без оси цепей
        mcmc.run(rng_key, init_params=init2)"""

NEW = """    init, map_chi2 = _fit_map_and_init(model, n_hubble, _num_chains, _n_walkers_even)
    # num_chains у numpyro здесь = числу walkers (MCMC(..., num_chains=_n_walkers_even)),
    # поэтому ведущая ось init_params = _n_walkers_even, последняя = числу параметров
    init2d = np.asarray(init[0])  # (n_walkers, dim)

    # Uniform-сайты numpyro живут в неконстрейннутом пространстве:
    # x = lo + (hi - lo) * sigmoid(u)  =>  u = logit((x - lo) / (hi - lo))
    _lo = jnp.array([LAMBDA_MIN_LOG, N_MIN]
                    + ([A0_MIN_LOG] if n_hubble > 0 else [])
                    + [A1_MIN] * max(0, n_hubble - 1))
    _hi = jnp.array([LAMBDA_MAX_LOG, N_MAX]
                    + ([A0_MAX_LOG] if n_hubble > 0 else [])
                    + [A1_MAX] * max(0, n_hubble - 1))
    from jax.scipy.special import logit as _jlogit
    _frac = (jnp.asarray(init2d) - _lo) / (_hi - _lo)
    init_unc = _jlogit(jnp.clip(_frac, 1e-6, 1.0 - 1e-6))

    _best_d, _best_tag, _best_m = None, None, None
    for _tag, _ip in (("unconstrained", init_unc), ("constrained", init2d)):
        _m = MCMC(AIES(numpyro_model), num_warmup=num_warmup, num_samples=num_samples,
                  num_chains=_n_walkers_even, chain_method='vectorized')
        try:
            _m.run(rng_key, init_params=_ip)
        except (ValueError, TypeError) as _e:
            print(f"  init[{_tag}]: отклонено ({_e}); пробую следующий вариант")
            continue
        _mean_ll = float(np.mean(np.asarray(_m.get_samples()["log_lam"])))
        _d = abs(_mean_ll - float(init2d[0, 0]))
        print(f"  init[{_tag}]: mean(log_lam) = {_mean_ll:.3f}, |отклонение от MAP| = {_d:.3f}")
        if _best_d is None or _d < _best_d:
            _best_d, _best_tag, _best_m = _d, _tag, _m
        if _d < 2.0:
            break
    if _best_m is None:
        raise RuntimeError("init_params: ни один вариант инициализации не принят")
    mcmc = _best_m
    print(f"  init: вариант '{_best_tag}' принят")"""

assert OLD in src, "не найден старый блок (патч-1 применён?)"
src = src.replace(OLD, NEW, 1)
open(PATH, "w", encoding="utf-8").write(src)
print("✅ Патч-2 применён: форма (n_walkers, dim) + выбор пространства init.")
