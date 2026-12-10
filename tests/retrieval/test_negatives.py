

from papertrace.retrieval.dataset import load_scitldr_proxy, positive_texts
from papertrace.retrieval.negatives import bm25_hard_negative, mine_hard_negatives


def test_hard_negative_is_best_non_positive(tiny_scitldr):
    ex = load_scitldr_proxy(tiny_scitldr / "dev.jsonl")
    for e in ex:
        neg = bm25_hard_negative(e)
        assert neg is not None and neg != positive_texts([e])[0]
    assert len(mine_hard_negatives(ex)) == len(ex)
