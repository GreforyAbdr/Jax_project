# -*- coding: utf-8 -*-
"""Патч-5: MAP через differential_evolution (глобально) + джаффл 2%."""
PATH = "/kaggle/working/statistics/mcmc.py"
src = open(PATH, encoding="utf-8").read()

if "differential_evolution" in src:
    print("ℹ️ Патч-5 уже применён — ничего не делаю.")
else:
    START = "    rng = np.random.default_rng(seed)"
    END = "        best_v = f(best)"
    i = src.index(START)
    j = src.index(END) + len(END)
    print("--- заменяю блок поиска MAP: ---")
    print(src[i:i + 200])

    NEW = """    rng = np.random.default_rng(seed)
    best, best_v = None, np.inf
    try:
        from scipy.optimize import differential_evolution
        de = differential_evolution(f, list(zip(lo, hi)), seed=seed,
                                    maxiter=200, popsize=25, tol=1e-8,
                                    polish=True, updating='immediate')
        if np.all(de.x >= lo) and np.all(de.x <= hi):
            best, best_v = np.asarray(de.x), float(de.fun)
    except Exception as _e:
        print(f"  DE не удался ({_e}); fallback на мультистарт Nelder-Mead")
    if best is None:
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
        best_v = f(best)"""

    src = src[:i] + NEW + src[j:]
    src = src.replace("    scale = 0.05 * (hi - lo)",
                      "    scale = 0.02 * (hi - lo)", 1)
    open(PATH, "w", encoding="utf-8").write(src)
    print("✅ Патч-5 применён: differential_evolution + джаффл 2%.")
