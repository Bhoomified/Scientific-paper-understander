import random

import numpy as np
import pytest
import torch

from papertrace.common.io import (
    DataFormatError,
    read_csv,
    read_json,
    read_jsonl,
    write_csv,
    write_json,
    write_jsonl,
)
from papertrace.common.logging import get_logger
from papertrace.common.seed import seeded_rng, set_seed


def test_jsonl_roundtrip(tmp_path):
    p = write_jsonl(tmp_path / "a" / "x.jsonl", [{"a": 1}, {"a": 2}])
    assert read_jsonl(p) == [{"a": 1}, {"a": 2}]
    assert read_jsonl(p, limit=1) == [{"a": 1}]


def test_jsonl_corrupt_and_missing_keys(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"a": 1}\n\n{not json}\n')
    with pytest.raises(DataFormatError, match=":3"):
        read_jsonl(p)
    p.write_text('{"a": 1}\n[1, 2]\n')
    with pytest.raises(DataFormatError, match="expected an object"):
        read_jsonl(p)
    p.write_text('{"a": 1}\n')
    with pytest.raises(DataFormatError, match="missing keys"):
        read_jsonl(p, required_keys=["b"])
    with pytest.raises(FileNotFoundError):
        read_jsonl(tmp_path / "nope.jsonl")


def test_empty_jsonl(tmp_path):
    p = tmp_path / "empty.jsonl"
    p.write_text("")
    assert read_jsonl(p) == []


def test_json_and_csv(tmp_path):
    write_json(tmp_path / "x.json", {"k": [1, 2]})
    assert read_json(tmp_path / "x.json") == {"k": [1, 2]}
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(DataFormatError):
        read_json(tmp_path / "bad.json")
    write_csv(tmp_path / "t.csv", [{"a": 1}, {"a": 2, "b": 3}])
    rows = read_csv(tmp_path / "t.csv")
    assert rows == [{"a": "1", "b": ""}, {"a": "2", "b": "3"}]


def test_set_seed_reproducible():
    set_seed(7)
    a = (random.random(), np.random.rand(), torch.rand(1).item())
    set_seed(7)
    b = (random.random(), np.random.rand(), torch.rand(1).item())
    assert a == b
    assert seeded_rng(3).random() == seeded_rng(3).random()


def test_logger_single_handler():
    log1 = get_logger("papertrace.test")
    log2 = get_logger("papertrace.test")
    assert log1 is log2 and len(log1.handlers) == 1
