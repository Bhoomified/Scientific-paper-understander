import random

import pytest

from papertrace.verification.synthetic import (
    comparative_flip,
    entity_swap,
    harvest_names,
    negation,
    number_change,
    perturb,
)


def test_number_change_alters_a_number():
    rng = random.Random(0)
    out = number_change("Accuracy reaches 93.5% with 12 layers.", rng)
    assert out != "Accuracy reaches 93.5% with 12 layers."
    assert out.startswith("Accuracy reaches") and out.endswith("layers.")
    assert number_change("No digits here.", rng) is None


def test_entity_swap_uses_other_names():
    names = harvest_names(["We use ImageNet and BERT.", "ImageNet again with SQuAD.", "BERT on SQuAD."])
    assert set(names) == {"ImageNet", "BERT", "SQuAD"}
    out = entity_swap("BERT improves results.", ["SQuAD"], random.Random(0))
    assert out == "SQuAD improves results."
    assert entity_swap("lower case only", names, random.Random(0)) is None


@pytest.mark.parametrize("claim,expected", [
    ("The model is robust to noise.", "The model is not robust to noise."),
    ("We propose a new loss.", "We do not propose a new loss."),
    ("TraceNet improves recall.", "TraceNet does not improve recall."),
])
def test_negation(claim, expected):
    assert negation(claim, random.Random(0)) == expected


def test_comparative_flip_preserves_case():
    assert comparative_flip("Our method Outperforms the baseline.", random.Random(0)) == \
        "Our method Underperforms the baseline."
    assert comparative_flip("Error decreases with depth.", random.Random(0)) == "Error increases with depth."
    assert comparative_flip("Nothing to flip.", random.Random(0)) is None


def test_perturb_dispatch():
    assert perturb("We propose X.", "negation", random.Random(0)) == "We do not propose X."
    assert perturb("Plain text.", "number", random.Random(0)) is None
    with pytest.raises(ValueError):
        perturb("x", "unrelated", random.Random(0))
