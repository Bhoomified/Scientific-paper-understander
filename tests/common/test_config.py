import pytest

from papertrace.common.config import deep_merge, get, load_config, parse_override


def test_load_config_with_base_and_overrides(tmp_path):
    (tmp_path / "base.yaml").write_text("model:\n  dim: 8\n  layers: 1\nseed: 0\n")
    (tmp_path / "child.yaml").write_text("_base: base.yaml\nmodel:\n  dim: 16\n")
    cfg = load_config(tmp_path / "child.yaml", overrides=["model.layers=3", "name=x"])
    assert cfg == {"model": {"dim": 16, "layers": 3}, "seed": 0, "name": "x"}
    assert get(cfg, "model.dim") == 16 and get(cfg, "model.missing", 5) == 5
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")
    with pytest.raises(ValueError):
        parse_override("novalue")


def test_deep_merge_does_not_mutate():
    base = {"a": {"b": 1}}
    out = deep_merge(base, {"a": {"c": 2}})
    assert base == {"a": {"b": 1}} and out == {"a": {"b": 1, "c": 2}}
