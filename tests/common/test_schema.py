import pytest
from pydantic import ValidationError

from papertrace.common.schema import Card, Claim, GenOutput, Paragraph


def test_schema_validation():
    p = Paragraph(id="P1", text="Hello.", role_probs={"method": 0.7, "result": 0.3})
    assert p.role == "method"
    with pytest.raises(ValidationError):
        Paragraph(id="P2", text="   ")
    out = GenOutput.model_validate({"tldr": "x", "fields": {"method": [{"claim": "c", "cites": ["p3", 4, "[P5]"]}]}})
    assert out.fields["method"][0].cites == ["P3", "P4", "P5"]
    with pytest.raises(ValidationError):
        GenOutput.model_validate({"fields": {"method": [{"claim": "  "}]}})
    card = Card(tldr="t", fields={"method": [Claim(text="c", cites=["P1"])]})
    assert Card.model_validate_json(card.model_dump_json()) == card
