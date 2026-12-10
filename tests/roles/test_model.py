
import pytest
import torch

from papertrace.common.vocab import Vocab, WordTokenizer
from papertrace.roles.dataset import collate, load_csabstruct
from papertrace.roles.model import RoleClassifier, TinySentenceEncoder, build_model


@pytest.mark.parametrize("use_context", [True, False])
def test_forward_shapes(tiny_csabstruct, use_context):
    docs = load_csabstruct(tiny_csabstruct / "train.jsonl")[:3]
    tok = WordTokenizer(Vocab.build((s for d in docs for s in d.sentences), min_freq=1), 16)
    batch = collate(docs, tok, 16)
    n_sent = sum(len(d.sentences) for d in docs)
    assert batch["input_ids"].shape[0] == n_sent
    assert batch["doc_index"].shape == (3, max(len(d.sentences) for d in docs))
    model = RoleClassifier(TinySentenceEncoder(len(tok.vocab), 8, 8), use_context=use_context, context_hidden=8)
    logits = model(batch["input_ids"], batch["attention_mask"], batch["doc_index"])
    assert logits.shape == (3, batch["doc_index"].shape[1], 5)
    assert (batch["labels"][batch["doc_index"] < 0] == -100).all()


def test_overfit_one_batch(tiny_csabstruct):
    torch.manual_seed(0)
    docs = load_csabstruct(tiny_csabstruct / "train.jsonl")[:4]
    tok = WordTokenizer(Vocab.build((s for d in docs for s in d.sentences), min_freq=1), 16)
    model = RoleClassifier(TinySentenceEncoder(len(tok.vocab), 16, 16, dropout=0.0), context_hidden=16, dropout=0.0)
    batch = collate(docs, tok, 16)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for _ in range(40):
        logits = model(batch["input_ids"], batch["attention_mask"], batch["doc_index"])
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 5), batch["labels"].reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.1 * losses[0]


def test_full_mode_with_local_transformer(tiny_hf_dir, tiny_csabstruct):
    from papertrace.common.vocab import HFTokenizer

    cfg = {"mode": "full", "model": {"pretrained": str(tiny_hf_dir), "use_context": True, "context_hidden": 8}}
    model = build_model(cfg)
    tok = HFTokenizer(str(tiny_hf_dir), 16)
    docs = load_csabstruct(tiny_csabstruct / "dev.jsonl")[:2]
    b = collate(docs, tok, 16)
    assert model(b["input_ids"], b["attention_mask"], b["doc_index"]).shape[-1] == 5
