#!/usr/bin/env python
"""Download the demo's sample papers from arXiv after checking that each is CC BY licensed.

    python scripts/download_samples.py            # papers listed in samples/manifest.json
    python scripts/download_samples.py --check    # only report licences and what is present

A paper whose arXiv page does not show a CC BY licence is skipped and reported, never downloaded.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
LICENSE_RE = re.compile(r'href="(https?://(?:creativecommons\.org|arxiv\.org/licenses)/[^"]+)"')
TIMEOUT = 60


def arxiv_license(arxiv_id: str) -> str | None:
    resp = requests.get(f"https://arxiv.org/abs/{arxiv_id}", timeout=TIMEOUT)
    resp.raise_for_status()
    m = LICENSE_RE.search(resp.text)
    return m.group(1) if m else None


def is_cc_by(url: str | None) -> bool:
    return bool(url) and "creativecommons.org/licenses/by/" in url


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="only check licences and presence")
    args = ap.parse_args(argv)
    manifest = json.loads((SAMPLES / "manifest.json").read_text())
    problems = 0
    for s in manifest["samples"]:
        path = SAMPLES / s["file"]
        if path.is_file() and not args.check:
            print(f"ok      {s['id']}: {path.name} already present")
            continue
        try:
            lic = arxiv_license(s["arxiv_id"])
        except requests.RequestException as exc:
            print(f"offline {s['id']}: cannot reach arXiv ({type(exc).__name__}); "
                  f"{'present' if path.is_file() else 'not downloaded'}")
            problems += not path.is_file()
            continue
        if not is_cc_by(lic):
            print(f"skip    {s['id']}: licence {lic or 'unknown'} is not CC BY")
            problems += 1
            continue
        if args.check:
            print(f"cc-by   {s['id']}: {lic} ({'present' if path.is_file() else 'missing'})")
            continue
        resp = requests.get(f"https://arxiv.org/pdf/{s['arxiv_id']}", timeout=TIMEOUT)
        if resp.status_code != 200 or not resp.content.startswith(b"%PDF"):
            print(f"error   {s['id']}: download failed (HTTP {resp.status_code})")
            problems += 1
            continue
        path.write_bytes(resp.content)
        print(f"saved   {s['id']}: {path.name} ({len(resp.content) // 1024} KB, {lic})")
    return 1 if problems and args.check else 0


if __name__ == "__main__":
    sys.exit(main())
