# Testing

The suite runs offline on a CPU with small fixtures written by `tests/conftest.py`: generated abstracts, SciTLDR-style
papers, a PDF rendered with PyMuPDF, and a randomly initialised local BERT and Qwen2 built from configs. It needs no
downloads and no GPU. CI (`.github/workflows/ci.yml`) runs `ruff check .` and `pytest` on Python 3.11 with
`PAPERTRACE_OFFLINE=1` and `HF_HUB_OFFLINE=1`. It then regenerates the result tables and fails if README or the
report no longer match `results/`.

```bash
make lint    # ruff check .
make test    # pytest
```

## What is covered

| Requirement | Tests |
|---|---|
| Data loaders and validation (schema, empty and corrupt inputs) | `tests/common/test_io_seed.py` (corrupt JSONL, missing keys, empty files), `tests/common/test_schema.py`, `tests/roles/test_dataset.py`, `tests/retrieval/test_dataset.py`, `tests/verification/test_dataset.py`, `tests/common/test_leakage.py` |
| PDF parsing on a generated fixture PDF | `tests/parsing/test_pdf_parser.py` (sections, pages, references cut, corrupt and empty PDFs, captions in small type), `tests/parsing/test_paragraphs.py` (merging, splitting, captions, GROBID TEI) |
| Shape and forward-pass tests, M1, M2, M4 (tiny) | `test_forward_shapes`, `test_encoder_outputs_unit_vectors`, `test_forward_shape_and_verifier_score`; full-mode classes against a local random transformer (`test_full_mode_*`) |
| Overfit one batch, M1, M2, M4 | `tests/roles/test_model.py::test_overfit_one_batch`, `tests/retrieval/test_model.py::test_overfit_one_batch`, `tests/verification/test_model.py::test_overfit_one_batch` |
| M3 loss masking (prompt tokens are −100) with a tiny random causal LM | `tests/generation/test_sft_masking.py` (masking, truncation keeps target and prompt ends, loss counts only target tokens) |
| JSON decoding and repair | `tests/generation/test_decoding.py` (strict, code fences, think tags, trailing commas, braces in strings, one regeneration) |
| Metrics and statistics against hand-computed values | `tests/common/test_metrics_stats.py` (classification report, binary metrics, Recall@k and MRR, ROUGE max/mean, exact and chi-square McNemar, Cohen's kappa, Wilcoxon, bootstrap) |
| Pipeline integration with stub components | `tests/pipeline/test_orchestrator.py` (verify, rewrite, withhold, invalid citations, verifier off, bad JSON regenerated then reported, `ask`, missing checkpoints, baselines-only build) |
| API with FastAPI `TestClient` | `tests/api/test_api.py` (health, upload → card → ask, 413/415/422/404 errors, 503 for a missing checkpoint) |
| Reproducibility: same seed, identical tiny-training losses | `tests/roles/test_train.py::test_train_reproducible_and_learns`, `tests/retrieval/test_train.py::test_train_reproducible`, `tests/verification/test_train.py::test_train_calibrate_save_load`, `tests/common/test_io_seed.py::test_set_seed_reproducible` |
| Demo app | `tests/app/test_streamlit_app.py` (sidebar mapping, badges, role colours, headless render with `AppTest`, Evaluation-tab order, card JSON export) |
| Experiment and data scripts | `tests/experiments/` (E0/E1/E2 sheets and scoring, QASPER role-prior evaluation, verifier comparison), `tests/scripts/test_dataset_stats.py` |

Test count per folder: api 4, app 5, common 27, experiments 6, generation 22, parsing 10, pipeline 6, retrieval 14,
roles 9, scripts 2, verification 20.

## Last runs (build session, 2026-12-10)

**Development environment** (Python 3.13, ruff 0.17.6, pytest 9.2, CPU, 4 cores):

```text
$ ruff check .
All checks passed!
$ pytest
125 passed in 10.27s
```

Slowest tests (`pytest --durations=8`): the QASPER evaluation test, 1.39 s; the tiny causal-LM fixture for the
M3 masking test, 0.92 s; every other test is under 0.5 s.

**Clean environment** (step 10 of the build plan: a fresh clone, a new virtualenv, `pip install torch` then
`make setup`, which runs `pip install -r requirements.txt` and `pip install -e .`):

| Command | Outcome |
|---|---|
| `make lint` | All checks passed |
| `make test` | 125 passed in 71.06 s (the machine was also running other jobs) |
| `make data` | every URL for CSAbstruct, SciTLDR (A, AIC, FullText), QASPER v0.3 and SciFact verified and downloaded; `check_leakage.py --write`: 49 leaking keys, 71 train/dev items excluded, 0 leaks remain |
| `make experiments-tiny SUBSET=40 SEEDS=0` | all five steps finished (M1, M2, M4, M3 baselines, end-to-end) in 13 min 13 s; arXiv was blocked by the network policy and the end-to-end step logged this and used rendered PDFs |
| `make figures` | 9 tables and 7 figures written |
| `make app` | Streamlit served on `http://localhost:8501` and `/_stcore/health` answered `ok` |

Every commit in the PR was also checked in a separate worktree (`ruff check .` and `pytest` at that commit).
This found two ordering problems, both fixed in the history before the push: `common/io.py` was introduced after
the first module that imports it, and a test import belonged to the following commit.

The subset run is a smoke test of the commands. Its numbers are not reported anywhere. The reported results come
from the full 3-seed run in `results/` (`results/run_info.json`).
