# Data

Raw data lives in `data/raw/` and is not committed. Fetch everything with:

```bash
python scripts/download_data.py --datasets csabstruct scitldr qasper scifact   # verifies every URL, writes data/raw/download_report.json
python scripts/check_leakage.py --write                                         # writes data/leakage_exclusions.json
```

(`make data` runs both.) The downloader exits non-zero and names every unreachable source instead of failing silently.

| Dataset | Used for | Source (as fetched by the script) | Licence |
|---|---|---|---|
| CSAbstruct (Cohan et al., EMNLP 2019) | M1 training / evaluation | `raw.githubusercontent.com/allenai/sequential_sentence_classification/master/data/CSAbstruct/{train,dev,test}.jsonl` | check the original repository |
| SciTLDR A / AIC / FullText (Cachola et al., Findings EMNLP 2020) | M3 TLDR SFT; offline proxies for M2 and M4; end-to-end text | `raw.githubusercontent.com/allenai/scitldr/master/SciTLDR-Data/` | check the original repository |
| QASPER v0.3 (Dasigi et al., NAACL 2021) | M2 full training, role prior, M3 QA SFT | `qasper-dataset.s3.us-west-2.amazonaws.com/qasper-{train-dev,test-and-evaluator}-v0.3.tgz` | check the original release (allenai.org/project/qasper) |
| SciFact (Wadden et al., EMNLP 2020) | M4 full training / evaluation | `scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz` | check the original repository (github.com/allenai/scifact) |
| LimGen (Faizullah et al., arXiv 2403.15529) | optional: stated limitations | github.com/armbf/LimGen | **not obtained**: the repository was unreachable from the build environment (see docs/DECISIONS.md) |

## Splits and leakage

* Official splits are used everywhere. SciFact's official test claims are unlabelled, so PaperTrace splits the
  official *train* claims by id (`id % 10 == 0` → dev) and uses the official *dev* claims as test.
* `scripts/check_leakage.py` keys every item by paper id and normalised title (CSAbstruct abstracts and SciFact
  claims by their normalised text) and reports any key found in two splits of one dataset, or in a test split of
  any dataset and a train/dev split of any other. With `--write` it stores the leaking keys; all loaders then drop
  those items from **train and dev only**, so official test sets stay intact. The current report is
  `results/leakage_report.json`.
* No hyperparameter, threshold or λ is tuned on a test split.
