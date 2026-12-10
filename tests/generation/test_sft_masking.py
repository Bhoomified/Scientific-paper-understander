import pytest
import torch

from papertrace.generation.sft import IGNORE_INDEX, CausalLMCollator, build_features, target_only_loss


class CharTokenizer:
    """Minimal tokenizer: one id per character, no chat template (enough to test masking)."""

    eos_token_id = 1
    pad_token_id = 0
    chat_template = None

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [2 + (ord(c) % 90) for c in text]}


@pytest.fixture(scope="module")
def tiny_lm():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=512)
    return Qwen2ForCausalLM(cfg).eval()


def test_prompt_tokens_are_masked():
    tok = CharTokenizer()
    f = build_features(tok, "Explain the paper.", '{"tldr": "x"}', max_length=512)
    n_prompt = len(f["input_ids"]) - len('{"tldr": "x"}') - 1
    assert f["labels"][:n_prompt] == [IGNORE_INDEX] * n_prompt
    assert f["labels"][n_prompt:] == f["input_ids"][n_prompt:]
    assert f["labels"][-1] == tok.eos_token_id


def test_truncation_keeps_target_and_prompt_ends():
    tok = CharTokenizer()
    f = build_features(tok, "A" * 300 + "Z" * 300, "target", max_length=128, head_tokens=20)
    assert len(f["input_ids"]) == 128
    assert f["labels"][-7:] == f["input_ids"][-7:]
    assert sum(lab != IGNORE_INDEX for lab in f["labels"]) == 7


def test_loss_only_counts_target_tokens(tiny_lm):
    tok = CharTokenizer()
    feats = [build_features(tok, "prompt one", "ab"), build_features(tok, "a longer prompt two", "xyz")]
    batch = CausalLMCollator(tok.pad_token_id)(feats)
    assert batch["input_ids"].shape == batch["labels"].shape
    assert (batch["labels"][batch["attention_mask"] == 0] == IGNORE_INDEX).all()
    with torch.no_grad():
        out = tiny_lm(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"])
        manual = target_only_loss(out.logits, batch["labels"])
        # Changing prompt labels to -100 vs. leaving them would change the loss; target-only is what HF computes.
        assert out.loss.item() == pytest.approx(manual.item(), rel=1e-5)
        unmasked = batch["labels"].clone()
        unmasked[unmasked == IGNORE_INDEX] = batch["input_ids"][unmasked == IGNORE_INDEX]
        assert target_only_loss(out.logits, unmasked).item() != pytest.approx(manual.item(), rel=1e-3)
