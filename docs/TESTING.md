# Testing

The suite runs offline on a CPU with small fixtures written by `tests/conftest.py`: generated abstracts, SciTLDR-style
papers, a PDF rendered with PyMuPDF, and a randomly initialised local BERT and Qwen2 built from configs. It needs no
downloads and no GPU. CI (`.github/workflows/ci.yml`) runs `ruff check .` and `pytest` on Python 3.11 with
`PAPERTRACE_OFFLINE=1` and `HF_HUB_OFFLINE=1`. It then regenerates the result tables and fails if README or the
report no longer match `results/`. A second CI job checks the web app: `npm ci`, ESLint with the TypeScript check,
Vitest, the production build, and the Playwright end-to-end test against the real API without any checkpoint.

```bash
make lint
```

```bash
make test
```

```bash
make web-lint web-test web-build e2e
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
| Experiment and data scripts | `tests/experiments/` (E0/E1/E2 sheets and scoring, QASPER role-prior evaluation, verifier comparison), `tests/scripts/test_dataset_stats.py` |

| Explanation levels: schemas, prompts with a stub generator, profiles | `tests/generation/test_levels.py` (profile instructions skip known topics, prompt lists evidence ids, profile and schema, decode-repair-validate per level, analogies need `maps_to`, concept map capped at 12 nodes, one regeneration, extractive writes the summary only) |
| Number check for key numbers and the results chart | `tests/pipeline/test_levels.py::test_number_in_text_requires_the_exact_number`, `::test_visual_level_checks_numbers_and_rewires_withheld_steps` |
| `maps_to` rule for analogies | `tests/pipeline/test_levels.py::test_resolve_maps_to_needs_a_verified_claim`, `::test_deep_level_keeps_analogies_only_for_verified_concepts`, `::test_deep_level_without_verifier_hides_analogies` |
| Cache keys | `tests/pipeline/test_levels.py::test_cache_keys_and_round_trip`, `tests/api/test_api_v2.py::test_explain_json_caches_and_switches_levels` |
| Every new endpoint, including missing checkpoints | `tests/api/test_api_v2.py` (upload with metadata, map and PDF; `/explain` JSON and SSE; 404/409/422/503; upload and explain without checkpoints; `/components` with setup commands; `/ollama/models` with no server; Ollama choice; `/results`; samples and arXiv with a mocked download; serving the built web app) |
| Parser additions | `tests/parsing/` (page boxes per paragraph, title and authors, arXiv stamp dropped, words rejoined across blocks) |
| Web app (Vitest + React Testing Library) | `web/src/components/components.test.tsx`: level switcher (LLM-only levels marked and disabled for the extractive baseline), claim badges (score on hover, withheld panel), citation click highlights the paragraph in the text view and on the PDF page, settings dropdowns (unavailable options greyed out with the reason, role-prior switch disabled without M1, stored choices replaced when the server cannot run them). `web/src/lib/lib.test.ts`: SSE parsing, Markdown and JSON export, guarded localStorage, routes, method-flow layout |
| End-to-end (Playwright) | `web/e2e/smoke.spec.ts`: upload the bundled sample PDF, extractive generator, quick summary appears, click a citation, the paragraph is highlighted in the PDF, no page errors |
| M1 review page (Review 2) | `tests/api/test_review.py` (`/review/m1` returns the CSV values, analysis computed from them, missing files reported as missing, official counts and examples from the data files; `/roles/predict` with a tiny trained checkpoint gives valid labels and probabilities summing to 1, 503 without a checkpoint, input validation), `tests/api/test_api_v2.py::test_page_urls_that_match_api_routes_serve_the_app_to_browsers`; `web/src/views/review.test.tsx` (section navigator, all seven sections and charts render from API data, load error, "Not available", confusion-matrix toggles, "not directly comparable" label, live demo 503 and prediction states, architecture parameter sums, mean loss curve); `web/e2e/review_m1.spec.ts` (open from the menu, walk the seven sections with scroll-spy and anchors, confusion toggle, architecture block, live demo on the checkpoint, presentation mode, light theme, screenshots with `E2E_SCREENSHOTS=1`) |

Test count per folder (pytest): api 16, common 27, experiments 6, generation 31, parsing 14, pipeline 16,
retrieval 14, roles 9, scripts 2, verification 20. Vitest: 20 tests in 2 files. Playwright: 1 test.

## Last runs (M1 review dashboard, 2026-12-11)

```text
$ ruff check .
All checks passed!
$ pytest
163 passed in 21.20s
$ npm run lint
> eslint . && tsc -b --noEmit
$ npm run test
 Test Files  3 passed (3)
      Tests  30 passed (30)
$ npm run e2e
  ✓ e2e/smoke.spec.ts › upload a PDF, read the quick summary, click a citation and see its paragraph highlighted
  ✓ e2e/review_m1.spec.ts › M1 review: walk the seven sections and run the live demo on the trained checkpoint
  2 passed (1.1m)
$ make notebook
executed and saved notebooks/m1_role_classifier_review.ipynb
```

The review end-to-end test also passed against a tiny fixture checkpoint trained by `scripts/e2e_fixture.py`
(the CI path, with `checkpoints/m1_tiny` moved away).

## Earlier runs (version 2, 2026-12-10)

Development environment: Python 3.13, ruff 0.17.6, pytest 9.2, Node.js 22, CPU, 4 cores.

```text
$ ruff check .
All checks passed!
$ pytest
155 passed in 9.49s
$ npm run lint
> eslint . && tsc -b --noEmit
$ npm run test
 Test Files  2 passed (2)
      Tests  20 passed (20)
$ npm run build
✓ built in 893ms
$ npm run e2e
  1 passed (7.3s)
```

The end-to-end test was run twice: with the tiny checkpoints (M2 with the role prior and M4), and with
`checkpoints/` moved away, which is what CI sees; the app then uses BM25 and the lexical verifier and the test
passes. The v1 demo page and its dependency are gone: a case-insensitive search of the repository for its
framework's name finds nothing.

**Fresh clone** (a new clone and a new virtualenv on Linux; `download.pytorch.org` was blocked, so the venv reused
the torch 2.15.0 build already installed through a `.pth` link, and every other package was installed fresh):

| Command | Outcome |
|---|---|
| `make setup` | finished in 2 min 7 s |
| `make demo SUBSET=200 PORT=8090` | downloaded CSAbstruct and SciTLDR, trained the tiny M1, M2 and M4 on the subset, downloaded the two other sample papers, ran `npm ci`, built the web app and served it; `/api/health` answered 260 s after the start |
| browser check on that server | uploading the SciFact sample gave the quick summary, and clicking a citation highlighted the paragraph in the PDF, with no page errors |

This was checked on Linux; the macOS run is listed as a follow-up in CONTRIBUTIONS.md.

## Earlier runs (version 1 build session, 2026-12-10)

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

Every commit in the PR was also checked in a separate worktree (`ruff check .` and `pytest` at that commit).
This found two ordering problems, both fixed in the history before the push: `common/io.py` was introduced after
the first module that imports it, and a test import belonged to the following commit.

The subset run is a smoke test of the commands. Its numbers are not reported anywhere. The reported results come
from the full 3-seed run in `results/` (`results/run_info.json`).
