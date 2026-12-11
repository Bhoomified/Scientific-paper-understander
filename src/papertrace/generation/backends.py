"""Generator backends behind one interface: ``Generator.generate(prompt) -> str``.

* ``hf``: local transformers model (+ optional LoRA adapter, optional 4-bit loading).
* ``openai_compat``: any OpenAI-compatible chat endpoint (Ollama, vLLM, LM Studio).
* ``extractive``: the copy-the-best-sentence baseline (:mod:`papertrace.generation.extractive`).
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod

import requests

from papertrace.common.logging import get_logger
from papertrace.generation.prompts import SYSTEM_PROMPT, Prompt

log = get_logger(__name__)

ENV_BASE_URL = "PAPERTRACE_LLM_BASE_URL"
ENV_MODEL = "PAPERTRACE_LLM_MODEL"
ENV_API_KEY = "PAPERTRACE_LLM_API_KEY"


class GeneratorError(RuntimeError):
    """A generator backend is unavailable or its request failed."""


class Generator(ABC):
    name = "generator"
    label = "generator"
    supports_rewrite = True
    levels: tuple[str, ...] = ("summary", "deep", "visual")  # explanation levels this backend can write

    @abstractmethod
    def generate(self, prompt: Prompt | str) -> str:
        """Return the raw model output for ``prompt``."""


def _messages(prompt: Prompt | str) -> list[dict]:
    if isinstance(prompt, Prompt):
        return prompt.messages()
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": str(prompt)}]


class OpenAICompatGenerator(Generator):
    """Chat-completions client. Reads base URL / model / key from arguments or environment variables."""

    name = "openai_compat"

    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 1536, timeout: float = 300.0,
                 extra_body: dict | None = None, label: str | None = None):
        self.base_url = (base_url or os.environ.get(ENV_BASE_URL, "")).rstrip("/")
        self.model = model or os.environ.get(ENV_MODEL, "")
        if not self.base_url or not self.model:
            raise GeneratorError(f"set {ENV_BASE_URL} and {ENV_MODEL} (e.g. http://localhost:11434/v1 and qwen3:4b)")
        self.api_key = api_key or os.environ.get(ENV_API_KEY, "not-needed")
        self.temperature, self.max_tokens, self.timeout = temperature, max_tokens, timeout
        self.extra_body = extra_body or {}
        self.label = label or f"{self.model} via {self.base_url}"

    def available(self, timeout: float = 3.0) -> bool:
        try:
            return requests.get(f"{self.base_url}/models", headers={"Authorization": f"Bearer {self.api_key}"},
                                timeout=timeout).status_code == 200
        except requests.RequestException:
            return False

    def generate(self, prompt: Prompt | str) -> str:
        body = {"model": self.model, "messages": _messages(prompt), "temperature": self.temperature,
                "max_tokens": self.max_tokens, **self.extra_body}
        try:
            resp = requests.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout,
                                 headers={"Authorization": f"Bearer {self.api_key}"})
        except requests.RequestException as exc:
            raise GeneratorError(f"request to {self.base_url} failed: {exc}") from exc
        if resp.status_code != 200:
            raise GeneratorError(f"HTTP {resp.status_code} from {self.base_url}: {resp.text[:300]}")
        try:
            return resp.json()["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, ValueError) as exc:
            raise GeneratorError(f"unexpected response shape: {resp.text[:300]}") from exc


class HFGenerator(Generator):
    """Local causal LM via transformers, with an optional PEFT/LoRA adapter (the fine-tuned M3)."""

    name = "hf"

    def __init__(self, model_name: str, adapter_path: str | None = None, load_in_4bit: bool = False,
                 max_new_tokens: int = 1536, device: str | None = None, label: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(adapter_path or model_name)
        kwargs: dict = {"torch_dtype": "auto"}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                               bnb_4bit_compute_dtype=torch.bfloat16)
            kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
        if not load_in_4bit:
            model.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.eval()
        self.max_new_tokens = max_new_tokens
        self.label = label or (f"{model_name} + LoRA ({adapter_path})" if adapter_path else f"{model_name} (zero-shot)")

    def _encode(self, prompt: Prompt | str):
        msgs = _messages(prompt)
        if getattr(self.tokenizer, "chat_template", None):
            try:
                text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                          enable_thinking=False)
            except TypeError:
                text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            text = "\n\n".join(m["content"] for m in msgs) + "\n\n"
        return self.tokenizer(text, return_tensors="pt").to(self.model.device)

    def generate(self, prompt: Prompt | str) -> str:
        import torch

        enc = self._encode(prompt)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
        return self.tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def create_generator(cfg: dict, retriever=None) -> Generator:
    """Build a generator from a ``generator`` config block.

    ``backend: auto`` uses an OpenAI-compatible server when the environment configures a reachable one
    and otherwise falls back to the extractive baseline, which is labelled as such in every output.
    """
    backend = cfg.get("backend", "auto")
    if backend == "auto":
        if os.environ.get(ENV_BASE_URL) and os.environ.get(ENV_MODEL):
            gen = OpenAICompatGenerator(**cfg.get("openai_compat", {}))
            if gen.available():
                return gen
            log.warning("LLM endpoint %s unreachable; using the extractive baseline", gen.base_url)
        backend = "extractive"
    if backend == "openai_compat":
        return OpenAICompatGenerator(**cfg.get("openai_compat", {}))
    if backend == "hf":
        return HFGenerator(**cfg["hf"])
    if backend == "extractive":
        from papertrace.generation.extractive import ExtractiveGenerator

        if retriever is None:
            raise GeneratorError("the extractive baseline needs a retriever to rank sentences")
        return ExtractiveGenerator(retriever)
    raise GeneratorError(f"unknown generator backend {backend!r}")
