"""Shared data contracts between parser, models, pipeline, API and UI."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

ROLES: tuple[str, ...] = ("background", "objective", "method", "result", "other")
CARD_FIELDS: tuple[str, ...] = ("objective", "method", "setup", "results", "claims", "stated_limitations")
ClaimStatus = Literal["supported", "rewritten", "withheld", "unverified", "error"]


class Paragraph(BaseModel):
    """One paragraph of a paper, addressable by a stable id such as ``P12``."""

    id: str
    section: str = ""
    page: int = 0
    text: str
    role_probs: dict[str, float] | None = None
    boxes: list[list[float]] = Field(default_factory=list)  # [page, x0, y0, x1, y1] normalised; from the PDF parser

    @field_validator("text")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("paragraph text must be non-empty")
        return v

    @property
    def role(self) -> str | None:
        if not self.role_probs:
            return None
        return max(self.role_probs, key=self.role_probs.get)


class Claim(BaseModel):
    """A generated claim with its citations and verification outcome."""

    text: str
    cites: list[str] = Field(default_factory=list)
    verified: bool = False
    score: float | None = None
    status: ClaimStatus = "unverified"
    original_text: str | None = None
    field: str | None = None


class Card(BaseModel):
    """The explanation card shown to the reader."""

    tldr: str = ""
    tldr_verified: bool | None = None
    tldr_score: float | None = None
    fields: dict[str, list[Claim]] = Field(default_factory=dict)
    withheld: list[Claim] = Field(default_factory=list)
    meta: dict = Field(default_factory=dict)


class GenClaim(BaseModel):
    """Raw claim as emitted by the generator (M3 output schema)."""

    claim: str
    cites: list[str] = Field(default_factory=list)

    @field_validator("claim")
    @classmethod
    def _claim_non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("claim must be non-empty")
        return v.strip()

    @field_validator("cites", mode="before")
    @classmethod
    def _normalise_cites(cls, v):
        if isinstance(v, str):
            v = [v]
        out = []
        for c in v or []:
            c = str(c).strip().strip("[]")
            if c and not c.upper().startswith("P"):
                c = f"P{c}"
            if c:
                out.append("P" + c[1:])
        return out


class GenOutput(BaseModel):
    """Raw generator output: ``{"tldr": str, "fields": {name: [GenClaim]}}``."""

    tldr: str = ""
    fields: dict[str, list[GenClaim]] = Field(default_factory=dict)


class Answer(BaseModel):
    """Cited answer to a free-form question about the paper."""

    question: str
    answer: str
    cites: list[str] = Field(default_factory=list)
    verified: bool | None = None
    score: float | None = None
    status: ClaimStatus = "unverified"
