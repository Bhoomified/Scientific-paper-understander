import json

import pytest

from papertrace.common.io import DataFormatError
from papertrace.roles.dataset import LABELS, class_weights, load_csabstruct


def test_load_csabstruct_and_validation(tiny_csabstruct, tmp_path):
    docs = load_csabstruct(tiny_csabstruct / "train.jsonl")
    assert len(docs) == 12 and docs[0].labels[0] == LABELS.index("background")
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"sentences": ["a", "b"], "labels": ["method"]}) + "\n")
    with pytest.raises(DataFormatError, match="labels"):
        load_csabstruct(bad)
    bad.write_text(json.dumps({"sentences": ["a"], "labels": ["weird"]}) + "\n")
    with pytest.raises(DataFormatError, match="unknown label"):
        load_csabstruct(bad)


def test_class_weights_inverse_sqrt(tiny_csabstruct):
    docs = load_csabstruct(tiny_csabstruct / "train.jsonl")
    w = class_weights(docs)
    assert w.shape == (5,) and w.sum().item() == pytest.approx(5.0)
    assert w[LABELS.index("other")] > w[LABELS.index("method")]  # rarer class gets more weight
    # 12 vs 6 occurrences -> weight ratio sqrt(2)
    assert (w[LABELS.index("other")] / w[LABELS.index("method")]).item() == pytest.approx(2 ** 0.5)
