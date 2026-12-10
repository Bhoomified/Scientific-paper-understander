
import torch

from papertrace.common.vocab import Vocab, WordTokenizer
from papertrace.retrieval.model import BiEncoder, TinyTextEncoder, build_model, info_nce


def test_encoder_outputs_unit_vectors():
    tok = WordTokenizer(Vocab.build(["a b c d"], min_freq=1), 8)
    model = BiEncoder(TinyTextEncoder(len(tok.vocab), 8, 8))
    e = model.encode(["a b", "c d", "a"], tok, 8)
    assert e.shape == (3, 16)
    assert torch.allclose(e.norm(dim=-1), torch.ones(3), atol=1e-5)


def test_info_nce_prefers_matching_pairs():
    q = torch.nn.functional.normalize(torch.eye(4), dim=-1)
    assert info_nce(q, q).item() < info_nce(q, q.flip(0)).item()
    assert info_nce(q, q, hard=q.flip(0)).item() > info_nce(q, q).item() - 1e-6


def test_overfit_one_batch():
    torch.manual_seed(0)
    queries = ["verify claims", "retrieve evidence", "train encoders", "synthetic errors"]
    passages = ["we verify generated claims", "evidence retrieval by roles", "encoders trained contrastively",
                "errors created synthetically"]
    tok = WordTokenizer(Vocab.build(queries + passages, min_freq=1), 16)
    model = BiEncoder(TinyTextEncoder(len(tok.vocab), 16, 16, dropout=0.0))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    q, p = tok(queries), tok(passages)
    losses = []
    for _ in range(30):
        loss = info_nce(model(q["input_ids"], q["attention_mask"]), model(p["input_ids"], p["attention_mask"]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.2 * losses[0]


def test_full_mode_model_with_local_transformer(tiny_hf_dir):
    from papertrace.common.vocab import HFTokenizer

    model = build_model({"mode": "full", "model": {"pretrained": str(tiny_hf_dir)}})
    e = model.encode(["we train a model", "results show gains"], HFTokenizer(str(tiny_hf_dir), 16), 16)
    assert e.shape == (2, 32)
