import pytest
import torch

from papertrace.common.vocab import CLS, SEP, Vocab, WordTokenizer, build_tokenizer, load_tokenizer


def test_vocab_build_encode_roundtrip(tmp_path):
    v = Vocab.build(["a b c", "a b", "a"], min_freq=2)
    assert v.itos[:4] == ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
    assert v.itos[4:] == ["a", "b"]
    assert v.encode("a c") == [v.stoi["a"], 1]
    v.save(tmp_path / "v.json")
    assert Vocab.load(tmp_path / "v.json").itos == v.itos
    with pytest.raises(ValueError):
        Vocab(["x"])


def test_word_tokenizer_single_and_pair(tmp_path):
    tok = WordTokenizer(Vocab.build(["hello world", "hello there world"], min_freq=1), max_length=8)
    enc = tok(["hello world", ""])
    assert enc["input_ids"].shape == (2, 2)
    assert enc["attention_mask"].tolist() == [[1, 1], [1, 0]]
    pair = tok(["hello"], ["world there world there world there"])
    ids = pair["input_ids"][0].tolist()
    assert ids[0] == tok.vocab.stoi[CLS] and ids[-1] == tok.vocab.stoi[SEP] and len(ids) == 8
    tok.save(tmp_path)
    again = load_tokenizer(tmp_path, max_length=8)
    assert torch.equal(again(["hello world"])["input_ids"], tok(["hello world"])["input_ids"])


def test_build_tokenizer_errors():
    with pytest.raises(ValueError):
        build_tokenizer("tiny")
    with pytest.raises(ValueError):
        build_tokenizer("full")
    with pytest.raises(ValueError):
        build_tokenizer("huge", texts=["a"])
