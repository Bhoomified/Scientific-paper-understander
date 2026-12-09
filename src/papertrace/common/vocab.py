"""Word-level vocabulary and tokenizers.

``WordTokenizer`` powers the CPU ``tiny`` mode; ``HFTokenizer`` wraps a Hugging Face tokenizer for
``full`` mode. Both return the same dict of ``input_ids`` / ``attention_mask`` tensors, so models
never need to know which one they were given.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import torch

from papertrace.common.io import read_json, write_json
from papertrace.common.text import tokenize

PAD, UNK, CLS, SEP = "[PAD]", "[UNK]", "[CLS]", "[SEP]"
SPECIALS = (PAD, UNK, CLS, SEP)


class Vocab:
    """Token <-> id mapping with fixed special tokens at ids 0-3."""

    def __init__(self, tokens: Sequence[str]):
        if list(tokens[: len(SPECIALS)]) != list(SPECIALS):
            raise ValueError("vocabulary must start with the special tokens")
        self.itos = list(tokens)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        if len(self.stoi) != len(self.itos):
            raise ValueError("vocabulary contains duplicate tokens")

    @classmethod
    def build(cls, texts: Iterable[str], min_freq: int = 2, max_size: int | None = 30000) -> Vocab:
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(tokenize(text))
        items = sorted(((t, c) for t, c in counts.items() if c >= min_freq), key=lambda x: (-x[1], x[0]))
        if max_size is not None:
            items = items[: max(0, max_size - len(SPECIALS))]
        return cls(list(SPECIALS) + [t for t, _ in items if t not in SPECIALS])

    def __len__(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return 0

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(t, 1) for t in tokenize(text)]

    def decode(self, ids: Iterable[int]) -> str:
        return " ".join(self.itos[i] for i in ids if i > 3)

    def save(self, path: str | Path) -> None:
        write_json(path, {"tokens": self.itos})

    @classmethod
    def load(cls, path: str | Path) -> Vocab:
        return cls(read_json(path)["tokens"])


def _pad(seqs: list[list[int]], pad_id: int = 0) -> dict[str, torch.Tensor]:
    width = max(1, max((len(s) for s in seqs), default=1))
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        if s:
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1
        else:  # keep one [UNK] so pooling never divides by zero
            ids[i, 0] = 1
            mask[i, 0] = 1
    return {"input_ids": ids, "attention_mask": mask}


class WordTokenizer:
    """Batch tokenizer over a :class:`Vocab`. Pairs are encoded as ``[CLS] a [SEP] b [SEP]``."""

    kind = "word"

    def __init__(self, vocab: Vocab, max_length: int = 128):
        self.vocab = vocab
        self.max_length = max_length

    def __call__(self, texts: Sequence[str], pair_texts: Sequence[str] | None = None,
                 max_length: int | None = None) -> dict[str, torch.Tensor]:
        max_len = max_length or self.max_length
        cls_id, sep_id = self.vocab.stoi[CLS], self.vocab.stoi[SEP]
        seqs = []
        if pair_texts is None:
            for t in texts:
                seqs.append(self.vocab.encode(t)[:max_len])
        else:
            for a, b in zip(texts, pair_texts, strict=True):
                ea, eb = self.vocab.encode(a), self.vocab.encode(b)
                budget = max_len - 3
                ea = ea[: max(budget // 3, budget - len(eb))]
                eb = eb[: budget - len(ea)]
                seqs.append([cls_id, *ea, sep_id, *eb, sep_id])
        return _pad(seqs)

    def save(self, directory: str | Path) -> None:
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.vocab.save(Path(directory) / "papertrace_vocab.json")

    @classmethod
    def load(cls, directory: str | Path, max_length: int = 128) -> WordTokenizer:
        return cls(Vocab.load(Path(directory) / "papertrace_vocab.json"), max_length)


class HFTokenizer:
    """Adapter around ``transformers.AutoTokenizer`` with the WordTokenizer call signature."""

    kind = "hf"

    def __init__(self, name_or_path: str, max_length: int = 512):
        from transformers import AutoTokenizer

        self.name_or_path = name_or_path
        self.tok = AutoTokenizer.from_pretrained(name_or_path)
        self.max_length = max_length

    def __call__(self, texts: Sequence[str], pair_texts: Sequence[str] | None = None,
                 max_length: int | None = None) -> dict[str, torch.Tensor]:
        enc = self.tok(list(texts), list(pair_texts) if pair_texts is not None else None, padding=True,
                       truncation="longest_first" if pair_texts is not None else True,
                       max_length=max_length or self.max_length, return_tensors="pt")
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}

    def save(self, directory: str | Path) -> None:
        self.tok.save_pretrained(directory)

    @classmethod
    def load(cls, directory: str | Path, max_length: int = 512) -> HFTokenizer:
        return cls(str(directory), max_length)


def build_tokenizer(mode: str, texts: Iterable[str] | None = None, pretrained: str | None = None,
                    max_length: int = 128, min_freq: int = 2, max_size: int = 30000):
    """Create the tokenizer for ``mode`` (``tiny`` builds a vocabulary from ``texts``)."""
    if mode == "tiny":
        if texts is None:
            raise ValueError("tiny mode needs training texts to build a vocabulary")
        return WordTokenizer(Vocab.build(texts, min_freq=min_freq, max_size=max_size), max_length)
    if mode == "full":
        if not pretrained:
            raise ValueError("full mode needs a pretrained model name")
        return HFTokenizer(pretrained, max_length)
    raise ValueError(f"unknown mode {mode!r}")


def load_tokenizer(directory: str | Path, max_length: int = 128):
    """Load whichever tokenizer was saved into ``directory``."""
    directory = Path(directory)
    if (directory / "papertrace_vocab.json").exists():
        return WordTokenizer.load(directory, max_length)
    return HFTokenizer.load(directory, max_length)
