"""Synthetic unsupported claims built from supported ones.

Error types: ``number`` (change a value), ``entity`` (swap a dataset/metric/method name for one
harvested from *other training papers*), ``negation``, ``comparative`` (flip a direction word) and
``unrelated`` (evidence from a different paper; built in :mod:`dataset`). Each function returns
``None`` when the perturbation does not apply to the claim.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Iterable, Sequence

ERROR_TYPES: tuple[str, ...] = ("number", "entity", "negation", "comparative", "unrelated")

_NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(%?)(?![\w.]\d)")
NAME_RE = re.compile(r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}[a-z]?[A-Za-z0-9]*)(?:-[A-Za-z0-9]+)*\b")
_NOT_NAMES = {"I", "A", "AI", "OK", "US", "UK", "EU", "II", "III", "IV", "TLDR"}

_COMPARATIVE = [
    ("outperforms", "underperforms"), ("outperform", "underperform"), ("increases", "decreases"),
    ("increase", "decrease"), ("increased", "decreased"), ("improves", "degrades"), ("improve", "degrade"),
    ("improved", "degraded"), ("higher", "lower"), ("better", "worse"), ("faster", "slower"),
    ("larger", "smaller"), ("more", "fewer"), ("best", "worst"), ("superior", "inferior"),
    ("reduces", "raises"), ("reduce", "raise"), ("gains", "losses"), ("stronger", "weaker"),
]
_FLIP = {**{a: b for a, b in _COMPARATIVE}, **{b: a for a, b in _COMPARATIVE}}
_FLIP_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, _FLIP), key=len, reverse=True)) + r")\b", re.I)

_AUX_RE = re.compile(r"\b(is|are|was|were|can|could|does|do|did|has|have|had|will|would|should|may|might)\b(?! not)", re.I)
_VERBS_3SG = ["achieves", "improves", "outperforms", "reduces", "increases", "shows", "provides", "enables",
              "requires", "uses", "learns", "yields", "leads", "allows", "captures", "generalizes", "generalises",
              "converges", "performs", "produces", "matches", "exceeds", "helps", "supports", "works"]
_VERBS_BASE = ["propose", "show", "introduce", "present", "find", "demonstrate", "achieve", "use", "develop",
               "observe", "obtain", "provide", "outperform", "improve", "learn", "prove", "study", "train"]
_VERB3_RE = re.compile(r"\b(" + "|".join(_VERBS_3SG) + r")\b", re.I)
_VERBB_RE = re.compile(r"\b(we|they|models|methods|networks|results|experiments)\s+(" + "|".join(_VERBS_BASE) + r")\b", re.I)


def _match_case(src: str, repl: str) -> str:
    if src.isupper():
        return repl.upper()
    if src[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def number_change(claim: str, rng: random.Random) -> str | None:
    matches = list(_NUM.finditer(claim))
    if not matches:
        return None
    m = rng.choice(matches)
    raw, pct = m.group(1), m.group(2)
    if "." in raw:
        decimals = len(raw.split(".")[1])
        val = float(raw)
        new = val * rng.choice([0.5, 0.7, 1.3, 1.6]) + rng.choice([-1, 1]) * 10 ** (-decimals)
        new_s = f"{max(new, 0):.{decimals}f}"
    else:
        val = int(raw)
        if 1900 <= val <= 2100:  # years are rarely the claim's point; still perturb but keep plausible
            new_s = str(val + rng.choice([-3, -2, 2, 3]))
        else:
            delta = max(1, int(round(abs(val) * rng.uniform(0.2, 0.6))))
            new_s = str(val + delta if rng.random() < 0.5 or val - delta < 0 else val - delta)
    if new_s == raw:
        new_s = str(raw) + "0"
    return claim[: m.start()] + new_s + pct + claim[m.end():]


def harvest_names(texts: Iterable[str], min_count: int = 2, max_names: int = 5000) -> list[str]:
    """Dataset/metric/method-like names (CamelCase, acronyms, CIFAR-10 style) seen at least ``min_count`` times."""
    counts: Counter[str] = Counter()
    for t in texts:
        counts.update(n for n in NAME_RE.findall(t) if n not in _NOT_NAMES and len(n) > 1)
    return [n for n, c in counts.most_common(max_names) if c >= min_count]


def entity_swap(claim: str, names: Sequence[str], rng: random.Random) -> str | None:
    present = [n for n in NAME_RE.findall(claim) if n not in _NOT_NAMES]
    if not present or not names:
        return None
    target = rng.choice(present)
    choices = [n for n in names if n not in present]
    if not choices:
        return None
    return re.sub(rf"\b{re.escape(target)}\b", rng.choice(choices), claim, count=1)


def negation(claim: str, rng: random.Random) -> str | None:
    m = _AUX_RE.search(claim)
    if m:
        return claim[: m.end()] + " not" + claim[m.end():]
    m = _VERBB_RE.search(claim)
    if m:
        return claim[: m.start(2)] + "do not " + claim[m.start(2):]
    m = _VERB3_RE.search(claim)
    if m:
        verb = m.group(1)
        base = verb[:-2] if verb.endswith(("ches", "shes", "sses", "xes")) else verb[:-1]
        return claim[: m.start()] + "does not " + _match_case(verb, base).lower() + claim[m.end():]
    return None


def comparative_flip(claim: str, rng: random.Random) -> str | None:
    matches = list(_FLIP_RE.finditer(claim))
    if not matches:
        return None
    m = rng.choice(matches)
    word = m.group(1)
    return claim[: m.start()] + _match_case(word, _FLIP[word.lower()]) + claim[m.end():]


def perturb(claim: str, kind: str, rng: random.Random, names: Sequence[str] = ()) -> str | None:
    """Apply one in-claim perturbation (``unrelated`` is a pairing, not a claim edit)."""
    if kind == "number":
        out = number_change(claim, rng)
    elif kind == "entity":
        out = entity_swap(claim, names, rng)
    elif kind == "negation":
        out = negation(claim, rng)
    elif kind == "comparative":
        out = comparative_flip(claim, rng)
    else:
        raise ValueError(f"unknown perturbation {kind!r}")
    return out if out and out != claim else None
