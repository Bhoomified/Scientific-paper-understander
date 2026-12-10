import pytest

from papertrace.generation.decoding import (
    DecodeError,
    decode_answer,
    decode_card,
    decode_claim,
    generate_with_retry,
    parse_json,
    repair_json,
)


def test_strict_json():
    card = decode_card('{"tldr": "T.", "fields": {"method": [{"claim": "We use X.", "cites": ["P2"]}]}}')
    assert card.tldr == "T." and card.fields["method"][0].cites == ["P2"]


def test_repair_fences_think_and_trailing_commas():
    raw = '<think>hmm {not json}</think>\n```json\n{"tldr": "T.", "fields": {"results": [{"claim": "Up 3.", "cites": ["P4",],},],},}\n```'
    card = decode_card(raw)
    assert card.fields["results"][0].claim == "Up 3."
    assert repair_json('noise {"a": [1, 2,],} tail') == '{"a": [1, 2]}'


def test_braces_inside_strings_and_top_level_fields():
    card = decode_card('{"tldr": "Uses {braces}", "method": ["We train M [P1] [P3]."], "unknown": []}')
    assert card.tldr == "Uses {braces}"
    assert card.fields["method"][0].claim == "We train M." and card.fields["method"][0].cites == ["P1", "P3"]
    assert "unknown" not in card.fields


@pytest.mark.parametrize("bad", ["", "no json here", "[1, 2]", '{"tldr": "x", "fields": {"method": [{"claim": "a"'])
def test_unrecoverable_raises(bad):
    with pytest.raises(DecodeError):
        decode_card(bad)


def test_claim_and_answer():
    assert decode_claim('{"claim": "Restated.", "cites": ["p2"]}').cites == ["P2"]
    assert decode_answer('{"answer": "Yes", "cites": "P1"}') == {"answer": "Yes", "cites": ["P1"]}
    with pytest.raises(DecodeError):
        decode_answer('{"answer": ""}')
    with pytest.raises(DecodeError):
        parse_json("[]")


def test_generate_with_retry_regenerates_once():
    outputs = iter(["garbage", '{"tldr": "ok", "fields": {}}'])
    card, raws, err = generate_with_retry(lambda: next(outputs), decode_card)
    assert card.tldr == "ok" and len(raws) == 2 and err is None
    card, raws, err = generate_with_retry(lambda: "garbage", decode_card)
    assert card is None and len(raws) == 2 and "JSON" in err
