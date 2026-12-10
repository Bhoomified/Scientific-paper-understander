"""Robust decoding of generator output: strict JSON, one repair pass, then one regeneration."""

from __future__ import annotations

import json
import re
from collections.abc import Callable

from pydantic import ValidationError

from papertrace.common.schema import CARD_FIELDS, GenClaim, GenOutput

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE = re.compile(r"^\s*```(?:json|JSON)?\s*|\s*```\s*$")
_TRAILING_COMMA = re.compile(r",\s*([}\]])")
_CITE = re.compile(r"\[?\b(P\d+)\b\]?")


class DecodeError(ValueError):
    """Generator output could not be parsed into the expected JSON, even after repair."""


def strip_think(text: str) -> str:
    text = _THINK.sub("", text)
    if "</think>" in text:  # unterminated reasoning block: keep what follows the last close tag
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


def extract_json_object(text: str) -> str:
    """The first balanced ``{...}`` span, ignoring braces inside strings."""
    start = text.find("{")
    if start < 0:
        raise DecodeError("no JSON object found")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    raise DecodeError("unbalanced JSON object")


def repair_json(text: str) -> str:
    """Strip reasoning tags and code fences, cut to the outer object, remove trailing commas."""
    text = _FENCE.sub("", strip_think(text))
    return _TRAILING_COMMA.sub(r"\1", extract_json_object(text))


def parse_json(text: str) -> dict:
    """Strict parse first; on failure a single repair attempt."""
    for candidate in (text, None):
        try:
            obj = json.loads(candidate if candidate is not None else repair_json(text))
        except (json.JSONDecodeError, DecodeError):
            continue
        if isinstance(obj, dict):
            return obj
    raise DecodeError("output is not a JSON object, even after repair")


def _normalise_claims(items) -> list[dict]:
    out = []
    for it in items if isinstance(items, list) else [items]:
        if isinstance(it, str):
            text = re.sub(r"\s+([.,;:])", r"\1", re.sub(r"\s+", " ", _CITE.sub("", it))).strip()
            it = {"claim": text, "cites": _CITE.findall(it)}
        if isinstance(it, dict):
            claim = it.get("claim") or it.get("text") or it.get("statement")
            cites = it.get("cites", it.get("citations", []))
            if claim and str(claim).strip():
                out.append({"claim": str(claim), "cites": cites if isinstance(cites, list) else [cites]})
    return out


def to_card(obj: dict, fields=CARD_FIELDS) -> GenOutput:
    """Accept ``{"tldr", "fields": {...}}`` or the fields at top level; drop unknown fields."""
    raw_fields = obj.get("fields") if isinstance(obj.get("fields"), dict) else obj
    norm = {f: _normalise_claims(raw_fields[f]) for f in fields if f in raw_fields}
    try:
        return GenOutput(tldr=str(obj.get("tldr", "") or ""), fields=norm)
    except ValidationError as exc:
        raise DecodeError(f"schema validation failed: {exc.errors()[0]['msg']}") from exc


def decode_card(text: str) -> GenOutput:
    return to_card(parse_json(text))


def decode_claim(text: str) -> GenClaim:
    obj = parse_json(text)
    items = _normalise_claims(obj)
    if not items:
        raise DecodeError("rewrite did not contain a claim")
    return GenClaim(**items[0])


def decode_answer(text: str) -> dict:
    obj = parse_json(text)
    answer = str(obj.get("answer", "")).strip()
    if not answer:
        raise DecodeError("answer missing")
    cites = obj.get("cites", [])
    return {"answer": answer, "cites": GenClaim(claim="x", cites=cites if isinstance(cites, list) else [cites]).cites}


def generate_with_retry(generate: Callable[[], str], decode: Callable[[str], object], attempts: int = 2):
    """Call ``generate`` up to ``attempts`` times until ``decode`` succeeds.

    Returns ``(decoded or None, raw outputs, error message or None)``.
    """
    raws, error = [], None
    for _ in range(attempts):
        raw = generate()
        raws.append(raw)
        try:
            return decode(raw), raws, None
        except DecodeError as exc:
            error = str(exc)
    return None, raws, error
