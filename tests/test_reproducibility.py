"""Детерминизм: одинаковый вход → одинаковый результат."""
import numpy as np
import pytest


def test_chi2_deterministic():
    try:
        from physics.model import ScalarTorsionModelJAX
    except ImportError:
        pytest.skip("main_jax не импортируется")
    model = ScalarTorsionModelJAX("a0 + a1 * x**2", "repro")
    x = np.array([-9.0, 1.0, 0.0, 10.0])
    c1 = float(model.chi2(x))
    c2 = float(model.chi2(x))
    c3 = float(model.chi2(x))
    assert c1 == c2 == c3


def test_shade_deterministic():
    try:
        import jax
        import jax.numpy as jnp
        from physics.model import jax_shade_optimize, ScalarTorsionModelJAX
    except ImportError:
        pytest.skip("main_jax не импортируется")
    model = ScalarTorsionModelJAX("pow(x, a0)", "repro_opt")
    bmin = jnp.array([-20.0, -0.98, -4.0])
    bmax = jnp.array([-3.0, 5.0, 1.3])

    def run():
        return jax.jit(lambda lo, hi, k: jax_shade_optimize(
            model._chi2_impl, lo, hi, pop_size=20, max_gens=20, key=k,
        ))(bmin, bmax, jax.random.PRNGKey(7))

    x1, f1 = run()
    x2, f2 = run()
    np.testing.assert_array_equal(np.asarray(x1), np.asarray(x2))
    assert float(f1) == float(f2)


def test_checkpoint_load_does_not_mutate():
    try:
        from physics.model import _save_checkpoint, _load_checkpoint
    except ImportError:
        pytest.skip("main_jax не импортируется")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        path = f"{d}/ckpt.json"
        data = {"0": {"chi2": 1.0, "k": 3}}
        _save_checkpoint(path, data)
        # V33: _save_checkpoint не мутирует вход
        assert "_v" not in data
        loaded = _load_checkpoint(path)
        assert loaded["0"]["chi2"] == 1.0
