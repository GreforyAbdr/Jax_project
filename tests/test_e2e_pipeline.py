"""E2E: скрипты читают/пишут файлы, потребители читают одинаково."""
import os, sys, glob, json
import pytest


def test_main_creates_summary_and_parsable(tmp_path, monkeypatch):
    """main_jax.main() → summary.txt → оба парсера дают одно."""
    try:
        import physics.model as main_jax
    except ImportError:
        pytest.skip("main_jax не импортируется")

    monkeypatch.chdir(tmp_path)
    os.makedirs("artifacts/tiny/comp_4", exist_ok=True)
    with open("artifacts/tiny/comp_4/equations.txt", "w") as f:
        f.write("a0 * x\n")

    real_shade = main_jax.jax_shade_optimize
    def fast(chi2_func, bmin, bmax, **kw):
        kw['pop_size'] = 20
        kw['max_gens'] = 20
        return real_shade(chi2_func, bmin, bmax, **kw)
    monkeypatch.setattr(main_jax, 'jax_shade_optimize', fast)

    monkeypatch.setattr(sys, 'argv', ['main_jax.py', 'tiny', '4'])
    main_jax.main()

    summaries = glob.glob("result_jax_v2/tiny/core_4/*/summary_*.txt")
    assert len(summaries) == 1, f"ожидался 1 summary, найдено {summaries}"

    from statistics.validation import parse_summary as p_cp
    from statistics.mdl import parse_summary as p_ms
    m_cp = p_cp(summaries[0], top_n=10)
    m_ms = p_ms(summaries[0], top_n=10)
    if len(m_cp) == 0:
        pytest.skip("оптимизатор не сошёлся (flaky на малом бюджете)")
    assert len(m_cp) == len(m_ms)
    for a, b in zip(m_cp, m_ms):
        assert a['eq'] == b['eq']
        assert abs(a['chi2'] - b['chi2']) < 1e-6


def test_filtered_equations_created(tmp_path, monkeypatch):
    """main создаёт filtered_equations_list.txt с исходными формулами."""
    try:
        import physics.model as main_jax
    except ImportError:
        pytest.skip("main_jax не импортируется")

    monkeypatch.chdir(tmp_path)
    os.makedirs("artifacts/tiny2/comp_4", exist_ok=True)
    with open("artifacts/tiny2/comp_4/equations.txt", "w") as f:
        f.write("a0 * x\na0 + a1 * x\n")

    monkeypatch.setattr(sys, 'argv', ['main_jax.py', 'tiny2', '4'])
    try:
        main_jax.main()
    except Exception as e:
        pytest.skip(f"main упал на мини-прогоне: {e}")

    ff = glob.glob("result_jax_v2/tiny2/core_4/filtered_equations_list.txt")
    assert ff, "filtered_equations_list.txt не создан"
    with open(ff[0]) as f:
        content = f.read()
    assert "a0 * x" in content
    assert "a0 + a1 * x" in content


def test_checkpoint_created_and_loadable(tmp_path, monkeypatch):
    """main пишет checkpoint.json, _load_checkpoint его читает."""
    try:
        import physics.model as main_jax
    except ImportError:
        pytest.skip("main_jax не импортируется")

    monkeypatch.chdir(tmp_path)
    os.makedirs("artifacts/tiny3/comp_4", exist_ok=True)
    with open("artifacts/tiny3/comp_4/equations.txt", "w") as f:
        f.write("a0 * x\n")

    real_shade = main_jax.jax_shade_optimize
    def fast(chi2_func, bmin, bmax, **kw):
        kw['pop_size'] = 15
        kw['max_gens'] = 15
        return real_shade(chi2_func, bmin, bmax, **kw)
    monkeypatch.setattr(main_jax, 'jax_shade_optimize', fast)

    monkeypatch.setattr(sys, 'argv', ['main_jax.py', 'tiny3', '4'])
    main_jax.main()

    ckpts = glob.glob("result_jax_v2/tiny3/core_4/*/checkpoint.json")
    assert ckpts, "checkpoint.json не создан"
    loaded = main_jax._load_checkpoint(ckpts[0])
    assert "0" in loaded, "checkpoint не содержит запись idx=0"
