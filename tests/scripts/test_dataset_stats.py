import importlib.util
import shutil
from pathlib import Path

from papertrace.common.io import read_csv

_spec = importlib.util.spec_from_file_location("dataset_stats", Path(__file__).parents[2] / "scripts" / "dataset_stats.py")
dataset_stats = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dataset_stats)


def test_stats_for_present_datasets_only(tiny_csabstruct, tmp_path):
    root = tmp_path / "raw"
    shutil.copytree(tiny_csabstruct, root / "csabstruct")
    out = tmp_path / "stats.csv"
    assert dataset_stats.main(["--data-root", str(root), "--out", str(out)]) == 0
    rows = {(r["split"], r["statistic"]): float(r["value"]) for r in read_csv(out)}
    assert rows[("train", "abstracts")] == 12 and rows[("test", "abstracts")] == 4
    # train: 12 abstracts, 'other' present in the 6 even-numbered ones -> 4 * 12 + 6 sentences
    assert rows[("train", "sentences")] == 54
    assert abs(sum(v for (s, k), v in rows.items() if s == "train" and k.startswith("share")) - 1.0) < 1e-3
    assert {r["dataset"] for r in read_csv(out)} == {"CSAbstruct"}


def test_no_data_fails(tmp_path):
    assert dataset_stats.main(["--data-root", str(tmp_path), "--out", str(tmp_path / "s.csv")]) == 1
