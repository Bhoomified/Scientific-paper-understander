"""Hierarchical role classifier: sentence encoder -> (optional) context BiLSTM -> linear layer."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from papertrace.common.io import read_json, write_json
from papertrace.common.vocab import load_tokenizer


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)


class TinySentenceEncoder(nn.Module):
    """Word embedding + BiLSTM + mean pooling (CPU ``tiny`` mode)."""

    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.out_dim = 2 * hidden

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = self.dropout(self.embed(input_ids))
        lengths = attention_mask.sum(1).clamp(min=1).cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=input_ids.size(1))
        return mean_pool(out, attention_mask)


class HFSentenceEncoder(nn.Module):
    """Pretrained transformer (e.g. SciBERT) with mean pooling (``full`` mode)."""

    def __init__(self, name_or_path: str, config_path: str | None = None):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        self.model = (AutoModel.from_config(AutoConfig.from_pretrained(config_path))
                      if config_path else AutoModel.from_pretrained(name_or_path))
        self.out_dim = self.model.config.hidden_size

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return mean_pool(hidden, attention_mask)


class RoleClassifier(nn.Module):
    """Sentence vectors of one document -> context BiLSTM (optional) -> dropout -> Linear(n_labels)."""

    def __init__(self, encoder: nn.Module, n_labels: int = 5, use_context: bool = True,
                 context_hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.use_context = use_context
        dim = encoder.out_dim
        if use_context:
            self.context = nn.LSTM(dim, context_hidden, batch_first=True, bidirectional=True)
            dim = 2 * context_hidden
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(dim, n_labels)

    def head_parameters(self):
        mods = [self.classifier] + ([self.context] if self.use_context else [])
        return [p for m in mods for p in m.parameters()]

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                doc_index: torch.Tensor) -> torch.Tensor:
        sent = self.encoder(input_ids, attention_mask)  # (N, D)
        valid = doc_index >= 0
        gathered = sent[doc_index.clamp(min=0)] * valid.unsqueeze(-1).to(sent.dtype)  # (B, S, D)
        if self.use_context:
            lengths = valid.sum(1).clamp(min=1).cpu()
            packed = pack_padded_sequence(gathered, lengths, batch_first=True, enforce_sorted=False)
            out, _ = self.context(packed)
            gathered, _ = pad_packed_sequence(out, batch_first=True, total_length=doc_index.size(1))
        return self.classifier(self.dropout(gathered))  # (B, S, C)


def build_model(cfg: dict, vocab_size: int | None = None, n_labels: int = 5, encoder_config: str | None = None) -> RoleClassifier:
    m = cfg["model"]
    if cfg["mode"] == "tiny":
        if vocab_size is None:
            raise ValueError("tiny mode needs the vocabulary size")
        encoder = TinySentenceEncoder(vocab_size, m.get("embed_dim", 128), m.get("encoder_hidden", 128),
                                      m.get("dropout", 0.1))
    else:
        encoder = HFSentenceEncoder(m["pretrained"], encoder_config)
    return RoleClassifier(encoder, n_labels, m.get("use_context", True), m.get("context_hidden", 256),
                          m.get("dropout", 0.1))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(directory: str | Path, model: RoleClassifier, tokenizer, cfg: dict, labels: list[str],
                    extra: dict | None = None) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), directory / "model.pt")
    tokenizer.save(directory / "tokenizer")
    if isinstance(model.encoder, HFSentenceEncoder):
        model.encoder.model.config.save_pretrained(directory / "encoder_config")
    vocab_size = len(tokenizer.vocab) if hasattr(tokenizer, "vocab") else None
    write_json(directory / "meta.json", {"config": cfg, "labels": labels, "vocab_size": vocab_size, **(extra or {})})
    return directory


def load_checkpoint(directory: str | Path, device: str = "cpu"):
    """Return ``(model, tokenizer, meta)`` from a directory written by :func:`save_checkpoint`."""
    directory = Path(directory)
    meta = read_json(directory / "meta.json")
    cfg = meta["config"]
    tokenizer = load_tokenizer(directory / "tokenizer", cfg["model"].get("max_sentence_tokens", 64))
    encoder_cfg = directory / "encoder_config"
    model = build_model(cfg, meta.get("vocab_size"), len(meta["labels"]),
                        str(encoder_cfg) if encoder_cfg.is_dir() else None)
    model.load_state_dict(torch.load(directory / "model.pt", map_location=device))
    model.to(device).eval()
    return model, tokenizer, meta
