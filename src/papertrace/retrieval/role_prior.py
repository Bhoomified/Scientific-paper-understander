"""Role prior P(role | card field), estimated from M1 predictions on gold evidence.

The retriever adds ``lambda * log sum_r P(r | field) * q_p(r)`` to each passage score, where
``q_p`` is M1's role distribution for passage ``p`` (a soft version of ``log P(role(p) | field)``).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from pathlib import Path

from papertrace.common.io import read_json, write_json
from papertrace.common.schema import ROLES


class RolePrior:
    def __init__(self, table: Mapping[str, Mapping[str, float]] | None = None, roles=ROLES, floor: float = 1e-4,
                 lam: float | None = None):
        self.roles = tuple(roles)
        self.lam = lam  # dev-tuned weight, stored with the table when known
        self.table = {f: dict(d) for f, d in (table or {}).items()}
        self.floor = floor

    @classmethod
    def fit(cls, pairs: Iterable[tuple[str | None, Mapping[str, float]]], alpha: float = 1.0,
            roles=ROLES) -> RolePrior:
        """Average the role distributions of gold evidence per field, with add-``alpha`` smoothing."""
        sums: dict[str, dict[str, float]] = {}
        counts: dict[str, int] = {}
        for fld, probs in pairs:
            if fld is None or not probs:
                continue
            acc = sums.setdefault(fld, dict.fromkeys(roles, 0.0))
            for r in roles:
                acc[r] += float(probs.get(r, 0.0))
            counts[fld] = counts.get(fld, 0) + 1
        table = {}
        for fld, acc in sums.items():
            denom = counts[fld] + alpha * len(roles)
            table[fld] = {r: (acc[r] + alpha) / denom for r in roles}
        return cls(table, roles)

    def log_prior(self, field: str | None, role_probs: Mapping[str, float] | None) -> float:
        """0.0 (no effect) when the field is unknown or the passage has no role distribution."""
        if field is None or field not in self.table or not role_probs:
            return 0.0
        dist = self.table[field]
        return math.log(max(self.floor, sum(dist[r] * float(role_probs.get(r, 0.0)) for r in self.roles)))

    def save(self, path: str | Path) -> None:
        write_json(path, {"roles": list(self.roles), "table": self.table, "lambda": self.lam})

    @classmethod
    def load(cls, path: str | Path) -> RolePrior:
        d = read_json(path)
        return cls(d["table"], d["roles"], lam=d.get("lambda"))
