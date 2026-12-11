"""What can run on this machine: generators, retrievers, verifiers, and the setup steps for anything missing.

``GET /components`` turns missing checkpoints into a setup screen with exact commands instead of a crash.
"""

from __future__ import annotations

import importlib.util
import os

import requests

from papertrace.common.config import resolve_path
from papertrace.pipeline import orchestrator as orch

PREFERRED_OLLAMA_MODELS = ("qwen3:4b", "qwen3:8b", "qwen3:1.7b")


def ollama_url() -> str:
    return os.environ.get(orch.ENV_OLLAMA_URL, orch.DEFAULT_OLLAMA_URL).rstrip("/")


def ollama_models(timeout: float = 2.0) -> dict:
    """Models served by the local Ollama server (``GET /api/tags``), or why none are available."""
    url = ollama_url()
    try:
        resp = requests.get(f"{url}/api/tags", timeout=timeout)
        resp.raise_for_status()
        models = sorted(m.get("name", "") for m in resp.json().get("models", []) if m.get("name"))
    except (requests.RequestException, ValueError) as exc:
        return {"url": url, "reachable": False, "models": [],
                "reason": f"Ollama is not running at {url} ({type(exc).__name__})"}
    return {"url": url, "reachable": True, "models": models,
            "reason": "" if models else "Ollama is running but has no models: run `ollama pull qwen3:4b`"}


def _option(value: str, label: str, help_text: str, available: bool, reason: str = "") -> dict:
    return {"value": value, "label": label, "help": help_text, "available": available,
            "reason": "" if available else reason}


def _ckpt(path: str) -> bool:
    return (resolve_path(path) / "model.pt").exists()


def describe_components(cfg: dict | None = None, ollama: dict | None = None) -> dict:
    cfg = cfg or orch.load_pipeline_config()
    ollama = ollama if ollama is not None else ollama_models()
    m1 = _ckpt(cfg["roles"]["checkpoint"])
    m2 = _ckpt(cfg["retriever"]["checkpoint"])
    m4 = _ckpt(cfg["verifier"]["checkpoint"])
    prior = resolve_path(cfg["retriever"].get("role_prior_path", "")).is_file()
    ft = cfg["generator"]["variants"].get("fine_tuned", {}).get("hf", {})
    adapter = ft.get("adapter_path", "")
    adapter_ok = bool(adapter) and resolve_path(adapter).exists()
    peft_ok = all(importlib.util.find_spec(m) is not None for m in ("peft", "transformers"))
    if not adapter_ok:
        ft_reason = f"adapter missing at {adapter}: train it with notebooks/colab_full_training.ipynb"
    elif not peft_ok:
        ft_reason = "install the GPU extras: pip install -r requirements-gpu.txt"
    else:
        ft_reason = ""
    has_ollama = bool(ollama["models"])
    generators = [
        _option("extractive", "Extractive baseline",
                "Copies the best-matching sentence per part; quick summary only.", True),
        _option("ollama", "Ollama model (zero-shot)",
                "A local LLM served by Ollama writes all three levels.", has_ollama, ollama["reason"]),
        _option("fine_tuned", "Fine-tuned Qwen3-4B (LoRA)",
                "M3 with the QLoRA adapter trained on SciTLDR/QASPER; needs a GPU.", adapter_ok and peft_ok,
                ft_reason),
    ]
    train = "make train-tiny"
    retrievers = [
        _option("m2", "M2 dense retriever", "Trained bi-encoder; can add M1's role prior.", m2,
                f"checkpoint missing: run `{train}`"),
        _option("bm25", "BM25", "Keyword baseline; no training needed.", True),
    ]
    verifiers = [
        _option("m4", "M4 verifier", "Trained cross-encoder with a dev-calibrated threshold.", m4,
                f"checkpoint missing: run `{train}`"),
        _option("lexical", "Lexical baseline", "Word-overlap score with a threshold.", True),
        _option("off", "Off", "Show claims without checking them (marked unverified).", True),
    ]
    role_prior = _option("on", "Role prior", "Boost paragraphs whose M1 role fits the part being explained.",
                         m1 and prior, "needs M1 and the fitted prior: run `make train-tiny`")
    setup = []
    if not (m1 and m2 and m4 and prior):
        setup.append({"item": "Tiny models (M1 roles, M2 retriever, M4 verifier)",
                      "why": "checkpoints are missing, so only the BM25 and lexical baselines can run",
                      "commands": ["make data", "make train-tiny"]})
    if not has_ollama:
        setup.append({"item": "A local LLM for deep and visual explanations",
                      "why": ollama["reason"] or "no Ollama model found",
                      "commands": ["brew install ollama", "ollama serve", "ollama pull qwen3:4b"]})
    pick = lambda opts: next(o["value"] for o in opts if o["available"])  # noqa: E731
    ollama_default = next((m for m in PREFERRED_OLLAMA_MODELS if m in ollama["models"]),
                          ollama["models"][0] if has_ollama else None)
    best = {"generator": "fine_tuned" if generators[2]["available"] else ("ollama" if has_ollama else "extractive"),
            "ollama_model": ollama_default, "retriever": pick(retrievers), "role_prior": role_prior["available"],
            "verifier": pick(verifiers)}
    fast = {**best, "generator": "extractive", "ollama_model": None}
    baseline = {"generator": best["generator"], "ollama_model": best["ollama_model"], "retriever": "bm25",
                "role_prior": False, "verifier": "lexical"}
    return {
        "generators": generators, "retrievers": retrievers, "verifiers": verifiers, "role_prior": role_prior,
        "ollama": ollama,
        "presets": [
            {"key": "best", "label": "Best available", "help": "Strongest components that can run here.",
             "choices": best},
            {"key": "fast", "label": "Fast demo", "help": "Extractive baseline with the trained M2 and M4.",
             "choices": fast},
            {"key": "compare", "label": "Compare with baseline",
             "help": "Side by side: best available vs BM25 + lexical verifier.", "choices": best,
             "compare_with": baseline},
        ],
        "setup": setup,
        "setup_required": not (m1 and m2 and m4 and prior),
    }
