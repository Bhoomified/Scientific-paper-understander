"""Cross-encoder verifier: ``[CLS] claim [SEP] evidence [SEP]`` -> P(supported)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn

from papertrace.common.io import read_json, write_json
from papertrace.common.vocab import load_tokenizer


def exact_match(input_ids: torch.Tensor, segments: torch.Tensor, attention_mask: torch.Tensor,
                n_special: int = 4) -> torch.Tensor:
    """1 where a (non-special) token also appears in the other segment of the same pair, else 0."""
    content = (attention_mask > 0) & (input_ids >= n_special)
    same_tok = input_ids.unsqueeze(2) == input_ids.unsqueeze(1)  # (B, L, L)
    other_seg = segments.unsqueeze(2) != segments.unsqueeze(1)
    hit = (same_tok & other_seg & content.unsqueeze(1)).any(-1)
    return (hit & content).long()


class TinyCrossEncoder(nn.Module):
    """Word + position + segment + exact-match embeddings -> 2-layer Transformer -> [CLS].

    The exact-match feature (as in DrQA) marks tokens that also occur in the other segment; it gives a
    randomly initialised model the lexical-alignment signal that pretrained encoders already have.
    """

    def __init__(self, vocab_size: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 2,
                 ff_dim: int = 256, max_length: int = 256, dropout: float = 0.1, sep_id: int = 3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Embedding(max_length, d_model)
        self.seg = nn.Embedding(2, d_model)
        self.match = nn.Embedding(2, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff_dim, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.sep_id = sep_id
        self.out_dim = d_model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        seg = ((torch.cumsum((input_ids == self.sep_id).long(), 1) - (input_ids == self.sep_id).long()) > 0).long()
        pos = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        x = self.embed(input_ids) + self.pos(pos) + self.seg(seg) + self.match(exact_match(input_ids, seg, attention_mask))
        h = self.encoder(self.norm(x), src_key_padding_mask=attention_mask == 0)
        return h[:, 0]


class HFCrossEncoder(nn.Module):
    """Pretrained encoder (DeBERTa-v3) whose first-token state feeds the classifier."""

    def __init__(self, name_or_path: str):
        super().__init__()
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(name_or_path)
        self.out_dim = self.model.config.hidden_size

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]


class CrossEncoderClassifier(nn.Module):
    def __init__(self, encoder: nn.Module, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(encoder.out_dim, 2)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(self.encoder(input_ids, attention_mask)))


def build_model(cfg: dict, vocab_size: int | None = None) -> CrossEncoderClassifier:
    m = cfg["model"]
    if cfg["mode"] == "tiny":
        if vocab_size is None:
            raise ValueError("tiny mode needs the vocabulary size")
        enc = TinyCrossEncoder(vocab_size, m.get("d_model", 128), m.get("n_heads", 4), m.get("n_layers", 2),
                               m.get("ff_dim", 256), m.get("max_length", 256), m.get("dropout", 0.1))
    else:
        enc = HFCrossEncoder(m["pretrained"])
    return CrossEncoderClassifier(enc, m.get("dropout", 0.1))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(directory, model, tokenizer, cfg: dict, threshold: float = 0.5, extra: dict | None = None) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), directory / "model.pt")
    tokenizer.save(directory / "tokenizer")
    vocab_size = len(tokenizer.vocab) if hasattr(tokenizer, "vocab") else None
    write_json(directory / "meta.json", {"config": cfg, "vocab_size": vocab_size, **(extra or {})})
    write_json(directory / "threshold.json", {"threshold": threshold})
    return directory


class Verifier:
    """Scores a claim against its cited evidence; ``supported`` iff score >= calibrated threshold."""

    name = "m4"

    def __init__(self, model: CrossEncoderClassifier, tokenizer, threshold: float = 0.5, max_length: int = 256,
                 batch_size: int = 32):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.threshold = threshold
        self.max_length = max_length
        self.batch_size = batch_size

    @classmethod
    def load(cls, directory: str | Path, device: str = "cpu") -> Verifier:
        directory = Path(directory)
        meta = read_json(directory / "meta.json")
        cfg = meta["config"]
        max_len = cfg["model"].get("max_length", 256)
        tok = load_tokenizer(directory / "tokenizer", max_len)
        model = build_model(cfg, meta.get("vocab_size"))
        model.load_state_dict(torch.load(directory / "model.pt", map_location=device))
        thr_path = directory / "threshold.json"
        thr = read_json(thr_path)["threshold"] if thr_path.exists() else 0.5
        return cls(model.to(device), tok, thr, max_len)

    @torch.no_grad()
    def score_pairs(self, claims: Sequence[str], evidences: Sequence[str]) -> list[float]:
        out: list[float] = []
        for i in range(0, len(claims), self.batch_size):
            enc = self.tokenizer(list(claims[i : i + self.batch_size]), list(evidences[i : i + self.batch_size]),
                                 max_length=self.max_length)
            probs = torch.softmax(self.model(enc["input_ids"], enc["attention_mask"]), -1)[:, 1]
            out.extend(probs.tolist())
        return out

    def score(self, claim: str, evidence_texts: Sequence[str]) -> float:
        """Max over the joined evidence and each cited passage alone (0.0 when nothing is cited)."""
        texts = [t for t in evidence_texts if t and t.strip()]
        if not texts:
            return 0.0
        candidates = [" ".join(texts)] + (texts if len(texts) > 1 else [])
        return float(max(self.score_pairs([claim] * len(candidates), candidates)))

    def is_supported(self, score: float) -> bool:
        return score >= self.threshold
