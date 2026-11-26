"""Оба парсера summary_*.txt дают идентичный результат (защита DRY-бага)."""
import os
import pytest


def _write_summary(models, path):
    with open(path, 'w', encoding='utf-8') as f:
        f.write("# СВОДКА (JAX v2, SHADE lax.scan)\n" + "=" * 90 + "\n\n")
        for i, m in enumerate(models):
            f.write(f"ПОТЕНЦИАЛ #{i}\n")
            f.write(f"Уравнение : {m['eq']}\n")
            f.write(f"chi2      = {m['chi2']:.6f}\n")
            f.write(f"BIC       = {m['bic']:.6f}\n")
            f.write(f"k, dof    = {m['k']}, {4 - m['k']}\n")
            f.write(f"λ         = {m['lam']:.6e}\n")
            f.write(f"n         = {m['n']:.6f}\n")
            f.write(f"a0,...    = {m['a']}\n")
            f.write(f"ns        = {m['ns']:.6f}\n")
            f.write(f"r         = {m['r']:.6f}\n\n")


def test_parsers_identical(tmp_path):
    try:
        from statistics.validation import parse_summary as p_cp
        from statistics.mdl import parse_summary as p_ms
    except ImportError:
        pytest.skip("нет esr/katz")

    path = str(tmp_path / "summary_20260101.txt")
    _write_summary([
        {"eq": "a0 * x", "chi2": 1.23, "bic": 5.67, "k": 3,
         "lam": 1e-9, "n": 1.0, "a": [1.0], "ns": 0.97, "r": 0.03},
        {"eq": "a0 + a1 * x", "chi2": 4.56, "bic": 9.87, "k": 4,
         "lam": 1e-8, "n": 0.5, "a": [2.0, 3.0], "ns": 0.96, "r": 0.02},
    ], path)

    m_cp = p_cp(path, top_n=10)
    m_ms = p_ms(path, top_n=10)
    assert len(m_cp) == len(m_ms) == 2

    for a, b in zip(m_cp, m_ms):
        assert a['eq'] == b['eq']
        assert abs(a['chi2'] - b['chi2']) < 1e-9
        assert a['k'] == b['k']
        assert a['log_lam'] == b['log_lam']
        assert a['n'] == b['n']
        assert list(a['x_opt']) == list(b['x_opt'])


def test_parsers_missing_file():
    try:
        from statistics.validation import parse_summary as p_cp
        from statistics.mdl import parse_summary as p_ms
    except ImportError:
        pytest.skip("нет esr/katz")
    assert p_cp("/nonexistent/summary.txt") == []
    assert p_ms("/nonexistent/summary.txt") == []


def test_parsers_top_n(tmp_path):
    try:
        from statistics.validation import parse_summary as p_cp
        from statistics.mdl import parse_summary as p_ms
    except ImportError:
        pytest.skip("нет esr/katz")

    path = str(tmp_path / "summary_20260101.txt")
    models = [{"eq": f"a0 * x + {i}", "chi2": float(i), "bic": float(i) + 1,
               "k": 3, "lam": 1e-9, "n": 1.0, "a": [1.0], "ns": 0.97, "r": 0.03}
              for i in range(5)]
    _write_summary(models, path)

    assert len(p_cp(path, top_n=2)) == 2
    assert len(p_ms(path, top_n=2)) == 2
    # с одинаковым топ-N оба возвращают одни и те же модели
    assert [m['eq'] for m in p_cp(path, top_n=3)] == [m['eq'] for m in p_ms(path, top_n=3)]
