# PaperTrace

**Role-aware retrieval and science-domain verification for faithful generative explanation of research papers.**
Deep Learning course project (Vaishnavi, Bhoomi, Srinidhi, Sneha).

Students increasingly read papers through AI-generated summaries but cannot tell which generated statements the
paper actually supports. PaperTrace turns a computer-science paper (PDF) into an explanation card (a one-sentence
TLDR plus `objective`, `method`, `setup`, `results`, `claims` and `stated_limitations`) and three explanation
levels (below). A generative model (M3)
writes every sentence. Each claim cites paragraph ids, and a science-domain verifier (M4) checks it against the
cited text before it is shown. A rejected claim is rewritten once with feedback. If it still fails, it is withheld
and listed as "could not verify". A rhetorical-role classifier (M1) and a dense retriever with a role prior (M2)
decide which paragraphs M3 reads.

```mermaid
flowchart LR
    PDF[PDF] --> P[Parser<br/>P1..Pn]
    P --> M1[M1 role classifier<br/>role distribution per paragraph]
    M1 --> M2[M2 dense retriever<br/>+ role prior]
    M2 -->|top-k evidence per field| M3[M3 generator<br/>JSON claims + paragraph ids]
    M3 --> M4{M4 verifier}
    M4 -->|supported| Show[Card: verified claim]
    M4 -->|1st failure| RW[Rewrite with feedback] --> M4b{M4}
    M4b -->|supported| Show
    M4b -->|2nd failure| Hold[Withheld:<br/>could not verify]
```

More diagrams (data flow, training workflow, interfaces): [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Full report: [docs/REPORT.md](docs/REPORT.md).

## Explanation levels and the web app

Version 2 explains a paper at three levels, switchable instantly in the web app:

* **Quick summary:** TLDR, five key points, key numbers (each number must occur in the paragraph it cites, checked
  in code) and who should read the paper.
* **Deep explanation:** problem, idea, method, experiments, results and limitations in plain language, an analogy
  per hard idea and a glossary.
* **Visual:** a paper map coloured by M1 role, a method flowchart, a results chart, a concept map and a claim-trust
  overview.

Every factual statement cites paragraphs and goes through M4 (verified, rewritten once, or withheld). Analogies are
labelled "Teaching aid, not from the paper" and must point at a verified statement. A reader profile (beginner,
undergraduate, researcher; topics already known; preferred style) changes how the text is written. The extractive
baseline writes only the quick summary; the deep and visual levels need a language model, for example Qwen3-4B
through Ollama. Without one, those levels show setup instructions instead of text.

The screenshots below are from the running app with the tiny CPU checkpoints, the extractive baseline generator,
M2 with the role prior and the M4 verifier, on the CC BY 4.0 QASPER paper (arXiv:2105.03011). No language model was
available where they were taken, so the deep and visual levels show their setup panel.

| Upload | Quick summary, citation highlighted in the PDF |
|---|---|
| ![landing page](docs/img/v2_landing.png) | ![quick summary](docs/img/v2_summary.png) |
| **Visual: paper map and claim trust** | **Compare: M4 vs lexical verifier with BM25** |
| ![visual level](docs/img/v2_visual.png) | ![compare mode](docs/img/v2_compare.png) |
| **Settings** | **Evaluation dashboard (from `results/`)** |
| ![settings drawer](docs/img/v2_settings.png) | ![evaluation page](docs/img/v2_evaluation.png) |

### Model review pages (Review 2)

**Model reviews → M1 Role Classifier** (`/review/m1`) walks through M1's problem, the CSAbstruct data, the model as
implemented, training, baselines against published results (micro-F1) and the results, with a live demo on the
trained checkpoint; every number is read from `results/`. The executed evaluation notebook is
[notebooks/m1_role_classifier_review.ipynb](notebooks/m1_role_classifier_review.ipynb) (`make notebook` re-runs it).

![M1 review page: results section](docs/img/m1_review_results.png)

## Quick start

Python 3.11+ and Node.js 20.19+ are needed.

```bash
make setup
```

```bash
make demo
```

`make demo` (also `make app`) downloads the datasets if they are missing, trains the tiny M1, M2 and M4 checkpoints if
they are missing, fetches the sample papers, builds the web app and serves it with the API on
http://127.0.0.1:8000. For deep and visual explanations, install [Ollama](https://ollama.com) and run:

```bash
ollama pull qwen3:4b
```

Then choose `qwen3:4b` under **Settings → Generator**. [docs/DEMO.md](docs/DEMO.md) has a five-minute demo script.

Other targets:

* `make setup`: installs the CPU requirements and the package (`pip install -e .`). GPU extras are in
  `requirements-gpu.txt`.
* `make data`: downloads CSAbstruct, SciTLDR, QASPER and SciFact into `data/raw/`, verifies every URL, and writes
  the leakage exclusion list. See [data/README.md](data/README.md).
* `make test` and `make lint`: the offline CPU test suite and ruff. [docs/TESTING.md](docs/TESTING.md) has the last
  run.
* `make web-test`, `make web-lint`, `make e2e`: Vitest, ESLint with the type check, and the Playwright smoke test.
* `make train-tiny`: trains M1, M2 and M4 in tiny mode, fits the role prior and calibrates thresholds.
* `make api` and `make web-dev`: the API alone, and the Vite dev server (port 5173) that forwards `/api` to it.
* `make experiments-tiny figures`: reruns every executed experiment and regenerates the tables and figures.
  `SUBSET=50 SEEDS=0` gives a quick run.

## Results (executed in this PR, CPU, tiny models)

These numbers come from small, randomly initialised models trained on a CPU. They check that each component trains
and is measured correctly. They are **not** estimates of the full system, and they do not test hypotheses H1–H4.
Tables are generated from `results/*.csv` by `scripts/make_figures.py`. Mean ± std over 3 seeds.

<!-- RESULTS:m1 -->
**M1 on CSAbstruct test** (226 abstracts, 1349 sentences; mean ± std over 3 seeds)

| Model | Micro-F1 | Macro-F1 | F1 background | F1 objective | F1 method | F1 result | F1 other |
|---|---|---|---|---|---|---|---|
| Majority class | 0.312 ± 0.000 | 0.095 ± 0.000 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.48 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| TF-IDF + LR | 0.661 ± 0.000 | 0.599 ± 0.000 | 0.73 ± 0.00 | 0.43 ± 0.00 | 0.66 ± 0.00 | 0.66 ± 0.00 | 0.52 ± 0.00 |
| Tiny M1 (no context BiLSTM) | 0.650 ± 0.003 | 0.664 ± 0.007 | 0.72 ± 0.01 | 0.56 ± 0.00 | 0.61 ± 0.01 | 0.62 ± 0.01 | 0.81 ± 0.03 |
| Tiny M1 (with context BiLSTM) | 0.761 ± 0.016 | 0.750 ± 0.013 | 0.86 ± 0.01 | 0.57 ± 0.01 | 0.72 ± 0.04 | 0.75 ± 0.03 | 0.86 ± 0.01 |
<!-- /RESULTS:m1 -->

<!-- RESULTS:m2 -->
**M2 proxy on SciTLDR-AIC test** (618 queries = gold TLDRs; positive = oracle sentence; 40.2 candidate sentences per paper on average; mean ± std over 3 seeds)

| Model | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|---|
| BM25 | 0.489 ± 0.000 | 0.704 ± 0.000 | 0.783 ± 0.000 | 0.875 ± 0.000 | 0.622 ± 0.000 |
| TF-IDF cosine | 0.506 ± 0.000 | 0.718 ± 0.000 | 0.801 ± 0.000 | 0.887 ± 0.000 | 0.638 ± 0.000 |
| Untuned tiny encoder | 0.419 ± 0.012 | 0.626 ± 0.017 | 0.722 ± 0.014 | 0.835 ± 0.018 | 0.557 ± 0.011 |
| Tiny M2 bi-encoder | 0.450 ± 0.011 | 0.657 ± 0.014 | 0.742 ± 0.011 | 0.848 ± 0.011 | 0.582 ± 0.006 |
| Tiny M2 + role prior (M1) | 0.455 ± 0.008 | 0.663 ± 0.020 | 0.746 ± 0.012 | 0.848 ± 0.008 | 0.587 ± 0.002 |

Dev-tuned λ per seed: 2, 0.5, 1. Paired bootstrap 95% CI of the MRR difference (role prior − plain), test: seed 0: +0.0072 [-0.0007, +0.0156]; seed 1: +0.0006 [-0.0031, +0.0044]; seed 2: +0.0065 [+0.0008, +0.0124].
<!-- /RESULTS:m2 -->

<!-- RESULTS:qasper -->
**M2 tiny on QASPER test** (1309 questions with paragraph evidence; seed-0 M1 and M2 tiny checkpoints, trained on CSAbstruct and SciTLDR only; λ tuned on SciTLDR dev)

| Model | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|---|
| BM25 | 0.174 | 0.350 | 0.464 | 0.625 | 0.449 |
| Tiny M2 bi-encoder | 0.074 | 0.180 | 0.261 | 0.412 | 0.284 |
| Tiny M2 + role prior (M1) | 0.079 | 0.182 | 0.265 | 0.416 | 0.289 |

Paired bootstrap 95% CI of the per-question Recall@10 difference (role prior − plain, λ = 2): +0.0042 [-0.0005, +0.0090]; share of resamples with no gain: 0.043.
<!-- /RESULTS:qasper -->

<!-- RESULTS:m4 -->
**M4 proxy on SciTLDR-A test synthetic errors** (2515 pairs; comparative: 106, entity: 189, negation: 338, none: 1236, number: 28, unrelated: 618; mean ± std over 3 seeds; thresholds calibrated on dev)

| Model | Balanced acc. | F1 (supported) | AUROC | Acc. supported | Acc. number | Acc. entity | Acc. negation | Acc. comparative | Acc. unrelated |
|---|---|---|---|---|---|---|---|---|---|
| Lexical overlap | 0.682 ± 0.002 | 0.737 ± 0.004 | 0.668 ± 0.001 | 0.92 ± 0.02 | 0.02 ± 0.02 | 0.02 ± 0.00 | 0.04 ± 0.01 | 0.06 ± 0.02 | 0.89 ± 0.03 |
| TF-IDF pair features + LR | 0.771 ± 0.001 | 0.786 ± 0.004 | 0.822 ± 0.001 | 0.86 ± 0.03 | 0.45 ± 0.05 | 0.11 ± 0.03 | 0.73 ± 0.02 | 0.21 ± 0.03 | 0.92 ± 0.03 |
| Tiny M4 cross-encoder | 0.820 ± 0.004 | 0.828 ± 0.002 | 0.875 ± 0.002 | 0.89 ± 0.01 | 0.18 ± 0.04 | 0.10 ± 0.02 | 0.96 ± 0.04 | 0.65 ± 0.02 | 0.88 ± 0.02 |

McNemar, tiny cross-encoder vs TF-IDF pair LR on test (b = only TF-IDF correct, c = only M4 correct): seed 0: b=147, c=268, p=3.8e-09; seed 1: b=134, c=271, p=1.4e-11; seed 2: b=143, c=259, p=9.7e-09.
<!-- /RESULTS:m4 -->

<!-- RESULTS:m3 -->
**M3 baselines on SciTLDR-A test** (618 papers; ROUGE F1 × 100, best-matching reference (max) and averaged over references (mean))

| Model | R-1 max | R-2 max | R-L max | R-1 mean | R-2 mean | R-L mean |
|---|---|---|---|---|---|---|
| Lead-1 sentence | 31.29 | 12.33 | 24.98 | 22.50 | 5.94 | 17.22 |
| Extractive via M2 | 30.41 | 9.33 | 23.04 | 22.07 | 4.43 | 16.39 |
<!-- /RESULTS:m3 -->

<!-- RESULTS:e2e -->
**End-to-end smoke run** (arXiv unreachable from this environment; synthetic PDFs used; generator: extractive baseline (copies top M2 sentence per field); retriever: dense+prior; verifier: m4; CPU)

| Paper | Paragraphs | Claims shown | Withheld | TLDR verified | Parse ms | Roles ms | Retrieve ms | Generate ms | Verify ms | Total ms |
|---|---|---|---|---|---|---|---|---|---|---|
| SJ1Xmf-Rb | 31 | 6 | 0 | True | 35 | 55 | 28 | 58 | 41 | 218 |
| S1xzyhR9Y7 | 31 | 6 | 0 | True | 25 | 45 | 29 | 48 | 41 | 188 |
| HJDUjKeA- | 37 | 5 | 1 | True | 26 | 70 | 38 | 54 | 53 | 241 |
<!-- /RESULTS:e2e -->

What these runs show (details and error analysis in [docs/REPORT.md](docs/REPORT.md), Sections 16–18):

* **M1:** the context BiLSTM is the clearest gain in our experiments. *Objective* stays the hardest class.
* **M2:** the tiny bi-encoder does **not** beat BM25 or TF-IDF, either on the SciTLDR proxy or on QASPER. The role
  prior gives a small gain whose confidence interval mostly includes zero. H2 needs the pretrained retriever.
* **M4:** the tiny cross-encoder beats both lexical baselines (McNemar significant for every seed). It catches
  negations but rarely swapped entity names or changed numbers, so a "verified" badge is weakest exactly there.
* **M3:** only extractive baselines ran; lead-1 beats the M2-based extractive baseline on ROUGE.

## Planned (not yet run)

These experiments need a GPU, Hugging Face weights, an LLM endpoint or human annotation. None was available in the
build session, so none of them has results. All the code exists, and
`notebooks/colab_full_training.ipynb` runs the training steps on a Colab or Kaggle T4.

| Experiment | Tests | Command |
|---|---|---|
| M1 full (SciBERT + context BiLSTM), 3 seeds, with and without context | context helps | `python -m papertrace.roles.train --config configs/m1_full.yaml --seed 0 --output-dir checkpoints/m1_full_seed0` (add `--set model.use_context=false` for the ablation) |
| M2 full (BGE-small) on QASPER, then role prior | H2: Recall@10, bootstrap CI | `python -m papertrace.retrieval.train --config configs/m2_full.yaml --output-dir checkpoints/m2_full` → `python -m papertrace.retrieval.fit_prior --config configs/m2_full.yaml --m1 checkpoints/m1_full_seed0 --m2 checkpoints/m2_full` → `python experiments/m2_qasper_eval.py --m2 checkpoints/m2_full --m1 checkpoints/m1_full_seed0 --name full` |
| M4 full (DeBERTa-v3-base) on SciFact + synthetic errors; MNLI-only baseline | domain transfer | `python -m papertrace.verification.train --config configs/m4_full.yaml --output-dir checkpoints/m4_full`; `... --config configs/m4_full_mnli.yaml --output-dir checkpoints/m4_full_mnli` |
| M4 vs MiniCheck vs MNLI-only vs lexical | H3: balanced accuracy, McNemar | `python experiments/m4_compare.py --config configs/m4_full.yaml --verifiers checkpoints/m4_full minicheck checkpoints/m4_full_mnli lexical --name scifact_synthetic` (and `--test-jsonl` with the annotated generated claims) |
| Silver cards from a larger open model | M3 training data | `python scripts/build_silver.py --limit 200 --verifier checkpoints/m4_full` (needs `PAPERTRACE_LLM_BASE_URL`, `PAPERTRACE_LLM_MODEL`) |
| M3 QLoRA on Qwen3-4B | H1 | `python -m papertrace.generation.data_builder --out data/sft` → `python -m papertrace.generation.sft --config configs/m3_full.yaml` |
| End-to-end E0 / E1 / E2 on 32 annotated test papers | H1, H4 | `python experiments/e2e_eval.py cards --pdf-dir data/annotated/pdfs --condition E2 --config configs/pipeline_full.yaml` (one run per condition), then annotate, then `python experiments/e2e_eval.py score --sheets "results/e2e_eval/*/annotations_*.csv" --compare E2:E1 E1:E0 E2:A1` |
| Ablations A1–A6 (no verifier, no rewrite, no role prior, BM25, lexical verifier, extractive generator) | H4 | same as above with `--condition A1` … `A6` |
| Human evaluation (8 papers per member, overlap for Cohen's kappa) | H1, H4 | annotation sheets written by `e2e_eval.py cards`; kappa is computed by `e2e_eval.py score` |

**Hypotheses** (stated in the report; none is claimed to hold yet):

* **H1:** fine-tuned M3 has a higher human-judged supported-claim rate than zero-shot Qwen3-4B (Wilcoxon).
* **H2:** role priors raise evidence Recall@10 (bootstrap 95% CI).
* **H3:** M4 beats MiniCheck on balanced accuracy for generated CS-paper claims (McNemar).
* **H4:** removing verification causes the largest drop in supported-claim rate (ablation).

## Repository layout

```
src/papertrace/   common/ parsing/ roles/ (M1) retrieval/ (M2) generation/ (M3) verification/ (M4) pipeline/ api/
web/              React + Vite + TypeScript web app (served by FastAPI after `make web-build`)
samples/          CC BY sample papers and their manifest
scripts/          download_data, download_samples, demo_setup, check_leakage, dataset_stats, run_experiments,
                  make_figures, build_silver
experiments/      one script per results table, plus the planned GPU evaluations
configs/          tiny and full configs per model, pipeline.yaml, pipeline_full.yaml
notebooks/        colab_full_training.ipynb
tests/            mirrors src/, offline, CPU
docs/             REPORT, ARCHITECTURE, DECISIONS, CONTRIBUTIONS, TESTING, DEMO
results/          generated CSV/JSON, tables and figures for runs executed here
```

## Ownership

Each member owns one trained model, one system module, a share of the common files, the matching tests and four
report chapters. Per-file and per-function details are in [docs/CONTRIBUTIONS.md](docs/CONTRIBUTIONS.md).

| Area | Vaishnavi | Bhoomi | Srinidhi | Sneha |
| --- | --- | --- | --- | --- |
| Trained model | M3 generator (`generation/`) | M1 roles (`roles/`) | M2 retriever (`retrieval/`) | M4 verifier (`verification/`) |
| System module | `pipeline/`, `api/` | `parsing/` | `scripts/run_experiments.py`, `experiments/`, `scripts/make_figures.py` | `web/` (React web app) |
| Shared files | `common/schema.py`, `common/config.py` | `common/text.py`, `common/vocab.py`, `scripts/download_data.py` | `common/metrics.py`, `common/stats.py`, `scripts/check_leakage.py` | `common/seed.py`, `common/logging.py`, `common/io.py`, CI workflow |
| Tests | `tests/generation`, `tests/pipeline`, `tests/api` | `tests/parsing`, `tests/roles` | `tests/retrieval`, `tests/common/test_metrics_stats.py` | `tests/verification`, `web/src/**/*.test.*`, `web/e2e/`, `tests/common/test_io_seed.py` |
| Report chapters | Introduction, Problem formulation, M3, System architecture | Dataset description, Preprocessing, M1, Limitations | Experimental setup, Results, Ablations, Error analysis | M4, Baseline comparisons, Demo, Future scope |

## Licences

Code: MIT ([LICENSE](LICENSE)). Datasets are not redistributed. Each one keeps its own licence: see
[data/README.md](data/README.md), which says "check the original repository" wherever we could not confirm a
licence. Model weights (SciBERT, BGE-small, DeBERTa-v3, Qwen3-4B) are downloaded from their publishers under their
own licences.

The sample papers in `samples/` are CC BY 4.0 papers by their authors, unchanged; the screenshots in `docs/img/`
show one of them (see [samples/README.md](samples/README.md)). The web app's npm packages keep their own licences
(`web/package-lock.json` lists them).
