"""Shared-weight bi-encoder with mean pooling and L2-normalised outputs."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from papertrace.common.io import read_json, write_json
from papertrace.common.vocab import load_tokenizer


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)


class TinyTextEncoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.out_dim = 2 * hidden

    def forward(self, input_ids, attention_mask):
        x = self.dropout(self.embed(input_ids))
        lengths = attention_mask.sum(1).clamp(min=1).cpu()
        out, _ = self.lstm(pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False))
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=input_ids.size(1))
        return mean_pool(out, attention_mask)


class HFTextEncoder(nn.Module):
    def __init__(self, name_or_path: str):
        super().__init__()
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(name_or_path)
        self.out_dim = self.model.config.hidden_size

    def forward(self, input_ids, attention_mask):
        return mean_pool(self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state,
                         attention_mask)


class BiEncoder(nn.Module):
    """Queries and passages go through the same encoder; outputs are unit vectors."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.out_dim = encoder.out_dim

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.encoder(input_ids, attention_mask), dim=-1)

    @torch.no_grad()
    def encode(self, texts, tokenizer, max_length: int, batch_size: int = 128) -> torch.Tensor:
        self.eval()
        chunks = []
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(list(texts[i : i + batch_size]), max_length=max_length)
            chunks.append(self(enc["input_ids"], enc["attention_mask"]))
        return torch.cat(chunks) if chunks else torch.zeros(0, self.out_dim)


def info_nce(q: torch.Tensor, p: torch.Tensor, hard: torch.Tensor | None = None, tau: float = 0.05) -> torch.Tensor:
    """InfoNCE with in-batch negatives (+ optional hard negatives appended to the passage matrix)."""
    docs = p if hard is None else torch.cat([p, hard], 0)
    logits = q @ docs.T / tau
    return F.cross_entropy(logits, torch.arange(q.size(0), device=q.device))


def build_model(cfg: dict, vocab_size: int | None = None) -> BiEncoder:
    m = cfg["model"]
    if cfg["mode"] == "tiny":
        if vocab_size is None:
            raise ValueError("tiny mode needs the vocabulary size")
        return BiEncoder(TinyTextEncoder(vocab_size, m.get("embed_dim", 128), m.get("encoder_hidden", 128),
                                         m.get("dropout", 0.1)))
    return BiEncoder(HFTextEncoder(m["pretrained"]))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(directory, model: BiEncoder, tokenizer, cfg: dict, extra: dict | None = None) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), directory / "model.pt")
    tokenizer.save(directory / "tokenizer")
    vocab_size = len(tokenizer.vocab) if hasattr(tokenizer, "vocab") else None
    write_json(directory / "meta.json", {"config": cfg, "vocab_size": vocab_size, **(extra or {})})
    return directory


def load_checkpoint(directory, device: str = "cpu"):
    directory = Path(directory)
    meta = read_json(directory / "meta.json")
    cfg = meta["config"]
    tokenizer = load_tokenizer(directory / "tokenizer", cfg["model"].get("max_tokens", 64))
    model = build_model(cfg, meta.get("vocab_size"))
    model.load_state_dict(torch.load(directory / "model.pt", map_location=device))
    return model.to(device).eval(), tokenizer, meta
