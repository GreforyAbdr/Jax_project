import pytest
import json
import os
from physics.model import _save_checkpoint, _load_checkpoint

def test_checkpoint_idempotency(tmp_path):
    file_path = os.path.join(tmp_path, "ckpt.json")
    data = {"0": {"chi2": 10.5, "f_inf": None}}
    _save_checkpoint(file_path, data)
    loaded = _load_checkpoint(file_path)
    # V33: _load_checkpoint всегда возвращает '_v' (нужен для миграции),
    # сравниваем только полезные данные, игнорируя служебный ключ.
    loaded_clean = {k: v for k, v in loaded.items() if k != "_v"}
    assert loaded_clean == data
    # и оригинал не изменён (страховка от регрессии _save_checkpoint)
    assert "_v" not in data

def test_none_f_inf_in_checkpoint(tmp_path):
    file_path = os.path.join(tmp_path, "ckpt.json")
    with open(file_path, 'w') as f:
        json.dump({"0": {"f_inf": None}}, f)
    # Просто проверяем, что читается без ошибок
    loaded = _load_checkpoint(file_path)
    assert loaded["0"]["f_inf"] is None
