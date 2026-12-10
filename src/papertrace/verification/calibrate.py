"""Pick the decision threshold delta that maximises balanced accuracy on the dev split."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from papertrace.common.metrics import balanced_accuracy


def calibrate_threshold(labels: Sequence[int], scores: Sequence[float]) -> tuple[float, float]:
    """Return ``(delta, dev balanced accuracy)``; candidates are midpoints between sorted unique scores.

    Ties are broken toward 0.5 so the threshold stays interpretable.
    """
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    if y.size == 0:
        raise ValueError("need at least one dev example to calibrate")
    uniq = np.unique(s)
    cands = np.concatenate([[uniq[0] - 1e-6], (uniq[:-1] + uniq[1:]) / 2, [uniq[-1] + 1e-6]]) if uniq.size > 1 \
        else np.array([uniq[0]])
    best_t, best_b = 0.5, -1.0
    for t in cands:
        b = balanced_accuracy(y, (s >= t).astype(int))
        if b > best_b + 1e-12 or (abs(b - best_b) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_b = float(t), b
    return best_t, float(best_b)


def main(argv: list[str] | None = None) -> int:
    """Calibrate the lexical-overlap baseline's threshold on dev (used by the pipeline's ``lexical`` verifier)."""
    import argparse

    from papertrace.common.config import load_config, resolve_path
    from papertrace.common.io import write_json
    from papertrace.verification.baselines import LexicalOverlapVerifier
    from papertrace.verification.dataset import build_split

    ap = argparse.ArgumentParser(description="Calibrate the lexical verifier threshold on the dev split")
    ap.add_argument("--config", default="configs/m4_tiny.yaml")
    ap.add_argument("--out", default="checkpoints/m4_tiny/lexical_threshold.json")
    ap.add_argument("--subset", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    dev = build_split(cfg["data"], "dev", cfg.get("seed", 0), args.subset)
    lex = LexicalOverlapVerifier()
    lex.calibrate([e.claim for e in dev], [e.evidence for e in dev], [e.label for e in dev])
    write_json(resolve_path(args.out), {"threshold": lex.threshold, "calibrated_on": "dev"})
    print(f"lexical threshold {lex.threshold:.4f} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
