"""Compare claim verifiers on one test set (H3: M4 vs MiniCheck; also MNLI-only DeBERTa and lexical baselines).

Every verifier gets its threshold calibrated on the same dev split (never on test), then all are scored on the same
test examples; McNemar's test compares each verifier's per-example correctness with the first one listed.

Verifier specs: a checkpoint directory (M4 tiny or full), ``lexical``, ``tfidf`` or ``minicheck`` (needs the optional
``minicheck`` package). The test set is the config's test split, or a JSONL file of generated claims with
``{"claim", "evidence", "label"}`` per line (e.g. the annotated PaperTrace claims, H3).

Example (GPU, after the notebook has trained the full models)::

    python experiments/m4_compare.py --config configs/m4_full.yaml \\
        --verifiers checkpoints/m4_full minicheck checkpoints/m4_full_mnli lexical --name scifact_synthetic
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments._util import results_dir  # noqa: E402
from papertrace.common.config import load_config  # noqa: E402
from papertrace.common.io import read_jsonl, write_csv  # noqa: E402
from papertrace.common.logging import get_logger  # noqa: E402
from papertrace.common.stats import mcnemar  # noqa: E402
from papertrace.verification.calibrate import calibrate_threshold  # noqa: E402
from papertrace.verification.dataset import VerificationExample, build_split  # noqa: E402
from papertrace.verification.train import verification_report  # noqa: E402

log = get_logger("m4_compare")


def load_verifier(spec: str):
    from papertrace.verification.baselines import LexicalOverlapVerifier, MiniCheckVerifier, TfidfPairVerifier
    from papertrace.verification.model import Verifier

    if spec == "lexical":
        return LexicalOverlapVerifier()
    if spec == "tfidf":
        return TfidfPairVerifier()
    if spec == "minicheck":  # pragma: no cover - optional dependency
        return MiniCheckVerifier()
    if not (Path(spec) / "meta.json").exists():
        raise FileNotFoundError(f"{spec} is neither a baseline name nor a verifier checkpoint")
    return Verifier.load(spec)


def load_generated(path: str | Path) -> list[VerificationExample]:
    rows = read_jsonl(path, required_keys=("claim", "evidence", "label"))
    return [VerificationExample(r["claim"], r["evidence"], int(r["label"]), r.get("error_type", "generated"))
            for r in rows]


def compare(verifiers: Sequence[tuple[str, object]], train_ex, dev_ex, test_ex) -> tuple[list[dict], list[dict]]:
    rows, correct = [], {}
    for name, v in verifiers:
        if hasattr(v, "fit"):
            v.fit([e.claim for e in train_ex], [e.evidence for e in train_ex], [e.label for e in train_ex])
        dev_scores = v.score_pairs([e.claim for e in dev_ex], [e.evidence for e in dev_ex])
        threshold, _ = calibrate_threshold([e.label for e in dev_ex], dev_scores)
        test_scores = v.score_pairs([e.claim for e in test_ex], [e.evidence for e in test_ex])
        rep = verification_report(test_ex, test_scores, threshold)
        rows.append({"verifier": name,
                     **{k: val for k, val in rep.items() if not isinstance(val, dict)},
                     **{f"acc_{t}": a for t, a in rep.get("per_type_accuracy", {}).items()}})
        correct[name] = [(s >= threshold) == bool(e.label) for s, e in zip(test_scores, test_ex, strict=True)]
    first = verifiers[0][0]
    sig = [{"a": first, "b": name, **mcnemar(correct[first], correct[name])} for name, _ in verifiers[1:]]
    return rows, sig


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="verifier config whose data section defines train/dev/test")
    ap.add_argument("--verifiers", nargs="+", required=True)
    ap.add_argument("--test-jsonl", default=None, help="generated claims to test on instead of the config's test split")
    ap.add_argument("--name", default="compare")
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    needs_train = any(v == "tfidf" for v in args.verifiers)
    train_ex = build_split(cfg["data"], "train", args.seed, args.subset) if needs_train else []
    dev_ex = build_split(cfg["data"], "dev", args.seed, args.subset)
    test_ex = load_generated(args.test_jsonl) if args.test_jsonl else build_split(cfg["data"], "test", args.seed,
                                                                                    args.subset)
    rows, sig = compare([(v, load_verifier(v)) for v in args.verifiers], train_ex, dev_ex, test_ex)
    out = results_dir()
    write_csv(out / f"m4_compare_{args.name}.csv", rows)
    if sig:
        write_csv(out / f"m4_compare_{args.name}_mcnemar.csv", sig)
    for r in rows:
        log.info("%s: balanced accuracy %.4f", r["verifier"], r["balanced_accuracy"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
