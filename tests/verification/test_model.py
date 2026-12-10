import torch

from papertrace.common.vocab import Vocab, WordTokenizer
from papertrace.verification.model import (
    CrossEncoderClassifier,
    TinyCrossEncoder,
    Verifier,
    build_model,
    exact_match,
)


def _tok(texts):
    return WordTokenizer(Vocab.build(texts, min_freq=1), 32)


def test_exact_match_feature():
    tok = _tok(["model improves recall", "the model works"])
    enc = tok(["model improves"], ["the model works"])
    ids = enc["input_ids"]
    seg = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    m = exact_match(ids, seg, enc["attention_mask"])[0].tolist()
    # [CLS] model improves [SEP] the model works [SEP]
    assert m == [0, 1, 0, 0, 0, 1, 0, 0]


def test_forward_shape_and_verifier_score():
    tok = _tok(["a claim about results", "evidence text here"])
    model = CrossEncoderClassifier(TinyCrossEncoder(len(tok.vocab), 16, 2, 1, 32, 32))
    enc = tok(["a claim", "results"], ["evidence text", "here"])
    assert model(enc["input_ids"], enc["attention_mask"]).shape == (2, 2)
    v = Verifier(model, tok, threshold=0.5, max_length=32)
    s = v.score("a claim", ["evidence text", "here"])
    assert 0.0 <= s <= 1.0
    assert v.score("a claim", []) == 0.0 and v.score("a claim", ["  "]) == 0.0


def test_overfit_one_batch():
    torch.manual_seed(0)
    claims = ["model improves recall", "model does not improve recall", "cats sleep", "accuracy is 90"]
    evidence = ["the model improves recall", "the model improves recall", "the model improves recall",
                "accuracy is 90 percent"]
    labels = torch.tensor([1, 0, 0, 1])
    tok = _tok(claims + evidence)
    model = CrossEncoderClassifier(TinyCrossEncoder(len(tok.vocab), 32, 4, 2, 64, 32, dropout=0.0), dropout=0.0)
    enc = tok(claims, evidence)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(60):
        loss = torch.nn.functional.cross_entropy(model(enc["input_ids"], enc["attention_mask"]), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.1 * losses[0]


def test_full_mode_with_local_transformer(tiny_hf_dir):
    from papertrace.common.vocab import HFTokenizer

    model = build_model({"mode": "full", "model": {"pretrained": str(tiny_hf_dir)}})
    enc = HFTokenizer(str(tiny_hf_dir), 32)(["we train a model"], ["results show gains"])
    assert model(enc["input_ids"], enc["attention_mask"]).shape == (1, 2)
