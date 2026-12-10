from papertrace.generation.prompts import build_card_prompt, build_qa_prompt, build_rewrite_prompt
from tests.generation._shared import P


def test_card_prompt_lists_paragraphs_once_with_hints():
    prompt = build_card_prompt({"tldr": P, "method": [P[0]], "results": [P[1], P[0]]}, title="Paper")
    assert prompt.text.count("[P1]") == 1 and "[P2] (Result; Results)" in prompt.text
    assert "results: main findings" in prompt.text and "P2, P1" in prompt.text
    assert prompt.evidence["method"] == [("P1", P[0].text)] and prompt.messages()[0]["role"] == "system"


def test_rewrite_and_qa_prompts():
    r = build_rewrite_prompt("It improves by 50 points.", "results", [P[1]], 0.12)
    assert "0.12" in r.text and "[P2]" in r.text and r.task == "rewrite"
    q = build_qa_prompt("How much does it improve?", P)
    assert q.meta["question"].startswith("How much") and "Question:" in q.text
