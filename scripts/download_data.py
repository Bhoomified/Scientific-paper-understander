#!/usr/bin/env python
"""Download the datasets used by PaperTrace into data/raw/ and verify each URL.

Every URL is checked at run time; unreachable sources are reported (non-zero exit status)
instead of failing silently. A JSON report is written to data/raw/download_report.json.

    python scripts/download_data.py --datasets csabstruct scitldr qasper scifact limgen
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
GH = "https://raw.githubusercontent.com"

SOURCES: dict[str, list[tuple[str, str]]] = {
    "csabstruct": [
        (f"{GH}/allenai/sequential_sentence_classification/master/data/CSAbstruct/{s}.jsonl", f"csabstruct/{s}.jsonl")
        for s in ("train", "dev", "test")
    ],
    "scitldr": [
        (f"{GH}/allenai/scitldr/master/SciTLDR-Data/SciTLDR-{v}/{s}.jsonl", f"scitldr/{v}/{s}.jsonl")
        for v in ("A", "AIC", "FullText")
        for s in ("train", "dev", "test")
    ],
    "qasper": [
        ("https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz", "qasper/train-dev.tgz"),
        ("https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz", "qasper/test.tgz"),
    ],
    "scifact": [
        ("https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz", "scifact/data.tar.gz"),
    ],
    # LimGen is optional; the repository layout may change, so only the README is fetched to
    # confirm reachability. Follow data/README.md to obtain the data files.
    "limgen": [
        ("https://github.com/armbf/LimGen", "limgen/index.html"),
    ],
}


def fetch(url: str, dest: Path, retries: int = 3, timeout: float = 60.0) -> tuple[bool, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last = ""
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=timeout) as resp:
                if resp.status_code != 200:
                    last = f"HTTP {resp.status_code}"
                    if resp.status_code in (403, 404):
                        break
                    continue
                tmp = dest.with_suffix(dest.suffix + ".part")
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_content(1 << 20):
                        fh.write(chunk)
                if tmp.stat().st_size == 0:
                    last = "empty response"
                    continue
                tmp.replace(dest)
                return True, f"{dest.stat().st_size} bytes"
        except requests.RequestException as exc:
            last = type(exc).__name__ + ": " + str(exc)[:200]
        time.sleep(2**attempt)
    return False, last


def extract(archive: Path) -> None:
    with tarfile.open(archive) as tar:
        base = archive.parent.resolve()
        for member in tar.getmembers():
            target = (base / member.name).resolve()
            if not str(target).startswith(str(base)) or member.issym() or member.islnk():
                raise RuntimeError(f"unsafe path in archive: {member.name}")
        if hasattr(tarfile, "data_filter"):
            tar.extractall(base, filter="data")
        else:  # Python < 3.12: members were validated above
            tar.extractall(base)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["csabstruct", "scitldr", "qasper", "scifact"],
                    choices=sorted(SOURCES))
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = ap.parse_args(argv)
    report: dict[str, list[dict]] = {}
    failures = 0
    for name in args.datasets:
        report[name] = []
        for url, rel in SOURCES[name]:
            dest = RAW / rel
            if dest.exists() and dest.stat().st_size > 0 and not args.force:
                ok, info = True, "cached"
            else:
                ok, info = fetch(url, dest)
            if ok and dest.suffix in (".tgz", ".gz"):
                extract(dest)
            report[name].append({"url": url, "ok": ok, "info": info})
            status = "OK " if ok else "UNREACHABLE"
            print(f"[{status}] {name}: {url} ({info})")
            failures += not ok
    (RAW / "download_report.json").parent.mkdir(parents=True, exist_ok=True)
    (RAW / "download_report.json").write_text(json.dumps(report, indent=2))
    if failures:
        print(f"{failures} source(s) unreachable; see data/raw/download_report.json", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
