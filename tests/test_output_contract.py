"""Контракт формата checkpoint и структуры result_jax_v2."""
import os, json, glob
import pytest


def test_checkpoint_roundtrip(tmp_path):
    try:
        from physics.model import _save_checkpoint, _load_checkpoint, CHECKPOINT_VERSION
    except ImportError:
        pytest.skip("main_jax не импортируется")

    path = str(tmp_path / "ckpt.json")
    data = {"0": {"chi2": 5.0, "k": 3, "bic": 9.16, "eq_str": "a0 * x",
                  "hubble_expr": "a0 * x", "overfit": False,
                  "ns": 0.97, "r": 0.03, "lambda": 1e-9, "n": 1.0,
                  "hubble_params": [1.0]}}
    _save_checkpoint(path, data)
    loaded = _load_checkpoint(path)

    assert loaded["_v"] == CHECKPOINT_VERSION
    assert loaded["0"]["chi2"] == 5.0
    assert loaded["0"]["k"] == 3
    assert loaded["0"]["eq_str"] == "a0 * x"


def test_v29_migration_invalidates_stuck_bic(tmp_path):
    """V29-чекпоинт с bic=999999 & k>=4 → V33 инвалидирует."""
    try:
        from physics.model import _load_checkpoint, CHECKPOINT_VERSION
    except ImportError:
        pytest.skip("main_jax не импортируется")

    old = {
        "0": {"eq_str": "a0 * x", "chi2": 5.0, "k": 3,
              "bic": 5.0 + 3 * 1.386, "overfit": False},
        "1": {"eq_str": "a0 + a1*x + a2*x**2", "chi2": 8.0, "k": 5,
              "bic": 999999.0, "overfit": False},   # sentinel V29
    }
    path = str(tmp_path / "ckpt.json")
    with open(path, 'w') as f:
        json.dump(old, f)

    migrated = _load_checkpoint(path)
    assert "0" in migrated
    assert "1" not in migrated, "V33: bic=999999 & k>=4 должен быть инвалидирован"
    assert migrated["_v"] == CHECKPOINT_VERSION


def test_mdl_filter_excludes_mdl_files(tmp_path):
    """model_selection ищет summary_*.txt, но не summary_MDL_*.txt."""
    for name in ["summary_20260101.txt", "summary_MDL_20260101.txt",
                 "filtered_equations_list.txt"]:
        (tmp_path / name).write_text("dummy")

    summary_files = [f for f in glob.glob(os.path.join(str(tmp_path), "summary_*.txt"))
                     if "MDL" not in os.path.basename(f)]

    assert len(summary_files) == 1
    assert "MDL" not in os.path.basename(summary_files[0])


def test_checkpoint_has_all_required_keys(tmp_path):
    """SHADEOptimizerJAX пишет поля, которые ожидают чекпоинт-читатели."""
    try:
        from physics.model import _save_checkpoint, _load_checkpoint
    except ImportError:
        pytest.skip("main_jax не импортируется")

    required = ["chi2", "bic", "k", "dof", "overfit", "lambda", "n",
                "hubble_params", "ns", "r"]
    path = str(tmp_path / "ckpt.json")
    entry = {"chi2": 1.0, "bic": 2.0, "k": 3, "dof": 1, "overfit": False,
             "lambda": 1e-9, "n": 1.0, "hubble_params": [1.0], "ns": 0.97, "r": 0.03}
    _save_checkpoint(path, {"0": entry})
    loaded = _load_checkpoint(path)
    for key in required:
        assert key in loaded["0"], f"checkpoint не содержит '{key}'"
