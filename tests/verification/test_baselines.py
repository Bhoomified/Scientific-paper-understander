import pytest

from papertrace.verification.baselines import LexicalOverlapVerifier, TfidfPairVerifier, overlap_score


def test_overlap_score():
    assert overlap_score("model improves recall", "the model improves recall a lot") == pytest.approx(1.0)
    assert overlap_score("cats sleep", "the model improves recall") == 0.0
    assert overlap_score("the of", "anything") == 0.0


def test_baselines_rank_supported_higher():
    claims = ["model improves recall", "cats sleep all day", "accuracy is 90 percent", "dogs run fast"] * 3
    evid = ["the model improves recall", "the model improves recall", "accuracy is 90 percent overall",
            "accuracy is 90 percent overall"] * 3
    labels = [1, 0, 1, 0] * 3
    lex = LexicalOverlapVerifier()
    lex.calibrate(claims, evid, labels)
    assert lex.is_supported(lex.score("model improves recall", ["the model improves recall"]))
    assert not lex.is_supported(lex.score("cats sleep all day", ["the model improves recall"]))
    tf = TfidfPairVerifier().fit(claims, evid, labels)
    s = tf.score_pairs(claims[:2], evid[:2])
    assert s[0] > s[1]
