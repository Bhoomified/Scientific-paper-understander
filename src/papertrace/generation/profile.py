"""Reader profiles: who is reading decides vocabulary, which terms need definitions and which analogies fit.

The profile never changes *what* is claimed about the paper (every factual claim is still verified); it only
changes how the explanation is written.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ReaderLevel = Literal["beginner", "undergraduate", "researcher"]
Style = Literal["analogies", "technical", "visuals"]

TOPICS: dict[str, str] = {
    "python": "Python",
    "linear_algebra": "Linear algebra",
    "probability": "Probability",
    "cnn": "CNNs",
    "rnn_lstm": "RNN/LSTM",
    "transformers": "Transformers",
    "attention": "Attention",
    "embeddings": "Embeddings",
    "rag": "RAG",
    "fine_tuning": "Fine-tuning/LoRA",
    "eval_metrics": "Evaluation metrics",
}

LEVEL_GUIDE: dict[str, str] = {
    "beginner": ("The reader is a school or first-year student. Use everyday words, define every technical term "
                 "the first time it appears, keep sentences short and prefer concrete examples."),
    "undergraduate": ("The reader is an undergraduate computer-science (AI) student. Standard ML vocabulary is "
                      "fine; define terms that go beyond a first deep-learning course."),
    "researcher": ("The reader is a researcher. Be precise and compact, use the paper's terminology and focus "
                   "on what is new compared with prior work."),
}
STYLE_GUIDE: dict[str, str] = {
    "analogies": "The reader likes analogies: give a short everyday analogy for each hard idea.",
    "technical": "The reader wants technical detail: prefer exact mechanisms, losses and settings over analogies.",
    "visuals": "The reader thinks visually: describe structure as steps and relations that can be drawn.",
}


class ReaderProfile(BaseModel):
    level: ReaderLevel = "undergraduate"
    known_topics: list[str] = Field(default_factory=list)
    free_text: str = Field(default="", max_length=300)
    style: Style = "analogies"

    @field_validator("known_topics")
    @classmethod
    def _known(cls, v: list[str]) -> list[str]:
        return sorted({t for t in v if t in TOPICS})

    def key(self) -> str:
        """Stable string for cache keys."""
        return json.dumps(self.model_dump(), sort_keys=True)


PRESETS: dict[str, ReaderProfile] = {
    "our_course": ReaderProfile(
        level="undergraduate",
        known_topics=["python", "cnn", "rnn_lstm", "embeddings", "transformers", "rag", "fine_tuning"],
        style="analogies",
    ),
    "beginner": ReaderProfile(level="beginner", known_topics=["python"], style="analogies"),
    "researcher": ReaderProfile(level="researcher", known_topics=list(TOPICS), style="technical"),
}
PRESET_LABELS: dict[str, str] = {
    "our_course": "Our course (undergraduate CS/AI)",
    "beginner": "Beginner",
    "researcher": "Researcher",
}


def profile_instructions(profile: ReaderProfile | None) -> str:
    """Plain-text reader description inserted into every level prompt."""
    profile = profile or PRESETS["our_course"]
    known = [label for t, label in TOPICS.items() if t in profile.known_topics]
    unknown = [label for t, label in TOPICS.items() if t not in profile.known_topics]
    lines = [LEVEL_GUIDE[profile.level], STYLE_GUIDE[profile.style]]
    if known:
        lines.append("The reader already knows: " + ", ".join(known)
                     + ". Do not define these; build analogies on them where it helps.")
    if unknown:
        lines.append("The reader may not know: " + ", ".join(unknown) + ". Define these if the paper relies on them.")
    if profile.free_text.strip():
        lines.append("The reader adds: " + profile.free_text.strip().replace("\n", " "))
    return "\n".join(lines)
