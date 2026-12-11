"""On-disk JSON cache of explanation levels, keyed by (paper hash, level, reader profile, components).

Switching levels or profiles back and forth is instant after the first run. Results that failed to generate are
never cached. The directory defaults to ``cache/levels`` (git-ignored) and can be moved with
``PAPERTRACE_CACHE_DIR``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from papertrace.common.config import resolve_path
from papertrace.common.logging import get_logger
from papertrace.common.schema import LevelResult, Paragraph

log = get_logger(__name__)
ENV_CACHE_DIR = "PAPERTRACE_CACHE_DIR"
CACHE_VERSION = 1


def paper_hash(source: bytes | list[Paragraph]) -> str:
    """SHA-256 of the PDF bytes, or of the paragraph texts when there is no PDF."""
    h = hashlib.sha256()
    if isinstance(source, (bytes, bytearray)):
        h.update(bytes(source))
    else:
        for p in source:
            h.update(f"{p.id}\x00{p.text}\x01".encode())
    return h.hexdigest()


def cache_key(paper: str, level: str, profile_key: str, components: dict) -> str:
    payload = json.dumps({"v": CACHE_VERSION, "paper": paper, "level": level, "profile": profile_key,
                          "components": components}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


class ResultCache:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root else resolve_path(os.environ.get(ENV_CACHE_DIR, "cache/levels"))

    def _path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def get(self, key: str) -> LevelResult | None:
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            return LevelResult.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            log.warning("ignoring unreadable cache entry %s: %s", path, exc)
            return None

    def put(self, key: str, result: LevelResult) -> bool:
        if result.meta.get("error"):
            return False
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = self._path(key).with_suffix(".tmp")
            tmp.write_text(result.model_dump_json(), encoding="utf-8")
            tmp.replace(self._path(key))
            return True
        except OSError as exc:
            log.warning("could not write cache entry: %s", exc)
            return False
