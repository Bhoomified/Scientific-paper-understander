# Technical decisions

Decisions taken while building PaperTrace v1, with the reason for each. "Blocked" items say what could not be
done in the build session and what to do instead.

## Environment and what could not be obtained

| Item | Status | Consequence |
|---|---|---|
| GPU | **none** (CPU, 4 cores) | All `full`-mode runs (SciBERT, BGE, DeBERTa-v3, Qwen3-4B QLoRA, MiniCheck, MNLI baseline) are code-complete but **not run**; they are listed as planned with exact commands. |
| Hugging Face Hub (`huggingface.co`) | **blocked** by the network policy | No pretrained weights could be downloaded. `full`-mode code paths are tested offline against a randomly initialised local BERT/Qwen2 built from a config. |
| arXiv (`arxiv.org`) | **blocked** | The end-to-end smoke test renders three PDFs with PyMuPDF from the full text of three SciTLDR test papers (real text, synthetic layout). The CSV and report say so. |
| LimGen (github.com/armbf/LimGen) | **unreachable** (proxy 403 for github.com, 404 for raw files) | No LimGen data; `stated_limitations` is trained only through silver cards. The downloader reports it as unreachable. |
| CSAbstruct, SciTLDR, QASPER v0.3, SciFact | downloaded and verified | — |
| LLM endpoint for silver cards / zero-shot | none configured | `build_silver.py` skips cleanly; no silver cards exist yet; the demo defaults to the labelled extractive baseline. |
| Licences | not all verifiable offline | `data/README.md` says "check the original repository" wherever we could not confirm a licence. |

## Data

* **Leakage found and fixed.** `check_leakage.py` found 26 CSAbstruct test abstracts duplicated verbatim in train and
  6 in dev, a few SciTLDR titles shared across splits, and QASPER/SciTLDR title overlaps across datasets. The script
  writes an exclusion list; every loader drops those items from train/dev only, so test sets stay official.
  A development M1 run before the fix scored noticeably higher on test than on dev; that run is not reported.
* **SciFact splits.** The cross-validation folds shipped with SciFact include official-dev claims, so using them as
  train with the official dev as test would leak. We split official train by claim id (`id % 10 == 0` → dev) and
  use official dev as test (official test is unlabelled).
* **Offline proxies** (tiny mode and CI): M2 uses SciTLDR-AIC (query = gold TLDR, positive = oracle sentence,
  candidates = abstract + introduction + conclusion sentences; the mean count is in `results/m2_data.json`); M4 uses SciTLDR-A
  (claim = gold TLDR, evidence = abstract). SciTLDR-AIC has many more candidates per paper than SciTLDR-A (abstract only) and is
  closer to full-paper retrieval.
* **Entity names for swaps** are harvested only from the training split (CamelCase, acronyms, `CIFAR-10` style)
  so test papers never contribute names.
* **Number-change errors are rare** in the SciTLDR proxy because TLDRs seldom contain numbers; per-type accuracy for
  `number` is therefore based on few test pairs (counts are printed with the table).

## Models

* **Tiny learning rates.** The specified rates (2e-5 encoder, 1e-3 head) are for fine-tuning pretrained encoders;
  randomly initialised tiny encoders use 2e-3 (M1, M2) and 1e-3 (M4). Full-mode configs keep the specified values.
* **M1 paragraph roles** are the mean of sentence distributions, with the paragraph's sentences as the context
  sequence for the BiLSTM.
* **Role prior with soft roles.** M1 gives a distribution, not a label, so the prior term is
  `λ · log Σ_r P(r | field) q_p(r)` (the expected prior), with add-one smoothing and a floor of 1e-4. P(role|field)
  for card fields is estimated from M1 predictions on QASPER training evidence, with questions mapped to fields by
  ordered keyword rules (`retrieval.dataset.infer_field`); the `tldr` field uses SciTLDR oracle sentences. λ is
  chosen on SciTLDR **dev** MRR from {0, 0.1, 0.25, 0.5, 1, 2, 4}; λ = 0 reproduces the plain retriever.
* **InfoNCE details.** Temperature τ = 0.05 on cosine similarity of L2-normalised vectors; the hard negative of every
  query is appended to the passage matrix, so each query sees B−1 in-batch negatives plus B hard negatives.
  Early stopping on dev MRR.
* **M4 tiny exact-match feature.** The specified tiny cross-encoder (2-layer Transformer, d=128, 4 heads, [CLS]) is
  kept, with one addition: a learned embedding marking tokens that also occur in the other segment (DrQA-style), plus
  segment embeddings and pre-norm layers. In a development run without it, the randomly initialised model's dev AUROC
  stayed well below the lexical baselines' (it cannot learn lexical alignment from a few
  thousand pairs); with it the model learns the task. Development runs are not reported as results.
* **Verifier on several citations.** `Verifier.score` returns the maximum of the score on the joined cited
  paragraphs and the score of each cited paragraph alone, so a claim supported by one paragraph is not penalised by
  truncation of a long concatenation. A claim with no valid citation scores 0 and fails.
* **Threshold δ** maximises balanced accuracy on dev (ties broken toward 0.5) and is saved as `threshold.json`
  next to the checkpoint. The lexical baseline's threshold is calibrated the same way.
* **Early stopping metric for M4** is dev AUROC (threshold-free); δ is calibrated after training.

## Generation and pipeline

* **One generator interface.** `Generator.generate(prompt) -> str` takes a `Prompt` object that carries the text
  and the retrieved evidence; LLM backends use the text, the extractive baseline uses the evidence and emits the
  same JSON, so all outputs go through one decoder and one verification loop.
* **Extractive baseline is labelled, never a disguised fallback.** `backend: auto` uses an OpenAI-compatible server
  only when `PAPERTRACE_LLM_*` is set and reachable; otherwise it builds the extractive baseline and the card's
  `meta.notes` and the UI say so. The extractive baseline does not support rewriting (it copies sentences), so a
  failed extractive claim is withheld directly.
* **Extractive claims are verbatim copies** and therefore almost always pass the verifier; the end-to-end smoke
  numbers measure plumbing and latency, not faithfulness of a generator.
* **JSON robustness.** Strict `json.loads`; then one repair (strip `<think>` blocks and code fences, cut to the first
  balanced object, drop trailing commas); then one regeneration; then an error field in `Card.meta`. Claims given as
  plain strings with `[P3]` markers and fields given at top level are accepted.
* **QLoRA prompt truncation** keeps the target (up to half the budget) and removes the middle of the prompt,
  preserving the instructions at the start and the request/schema at the end.
* **Qwen3 thinking mode** is disabled through the chat template (`enable_thinking=False`) when available.
* **TLDR verification** uses the TLDR evidence plus every paragraph cited by shown claims; an unverified TLDR is
  shown with a "not verified" badge rather than hidden (the card needs a headline).
* **No FAISS**: in-paper search is a NumPy matrix product with an embedding cache.

## Engineering

* Python ≥ 3.10, `src/` layout, CPU PyTorch in CI (installed from the PyTorch CPU index to keep CI small).
* Checkpoints are directories (`model.pt`, `meta.json` with the config, tokenizer files, `threshold.json` for M4,
  `role_prior.json` for M2) so every model reloads without its training config.
* Experiments write CSV/JSON under `results/`; `scripts/make_figures.py` is the only code that turns them into
  tables and figures, and it injects the tables into README.md and docs/REPORT.md between markers. Raw artefacts
  (rendered PDFs) go to `results/raw/`, which is git-ignored.
* Commit authorship: all commits were made by the person running the build session; ownership of each module is
  documented in docs/CONTRIBUTIONS.md and not encoded as git authorship.

## Version 2: explanation levels and the web app

* **v1 demo page removed.** The v2 plan first kept the v1 Python demo page as a legacy debug view; the team then asked to
  remove it. Everything it did moved to the web app and the API: component choices (Settings drawer, backed by
  `GET /components`), results tables and figures (Evaluation page, backed by `GET /results`) and the card download
  with its cited paragraphs (Export, Markdown or JSON). `make app` is now the same as `make demo`.
* **Levels reuse the orchestrator.** `pipeline/levels.py` calls the orchestrator's components, retriever search and
  claim check (verify, rewrite once, withhold); only the prompts, schemas and two code checks are new. Most level
  parts (e.g. "method", "results") reuse a card field's query and role prior, so M2's role prior is used as for
  the card; the glossary and the visual parts have their own queries.
* **Number check.** A value is kept only if the same number occurs in a cited paragraph, with digit boundaries
  (`68.4` does not match `168.4`, `68.41` or `6.84`) and an optional `%`. This is stricter than asking M4, which
  was trained on synthetic number changes but can still miss them.
* **Analogy anchoring.** `maps_to` must cover at least 60% of the content words of a verified statement in the same
  section; otherwise the analogy is dropped with a note. The threshold was chosen on the unit-test cases, not tuned
  on data. With the verifier off nothing is verified, so analogies are hidden.
* **Visual outputs are data, not drawing code.** M3 returns steps, numbers and concept edges as JSON validated by
  pydantic; the web app draws them with React Flow and Recharts. No Mermaid or SVG text from the model is rendered.
* **Result cache.** The repository had no cache before v2, so we added a small JSON-file cache
  (`pipeline/cache.py`, default `cache/levels/`, git-ignored, `PAPERTRACE_CACHE_DIR` to move it). The key is a hash
  of the PDF (or paragraph texts), the level, the profile and the resolved components and settings. Errors are not
  cached. SQLite was not needed for one process and a few hundred entries.
* **Ollama as a generator choice.** "Ollama model" maps onto the existing zero-shot OpenAI-compatible variant with
  `base_url = {PAPERTRACE_OLLAMA_URL}/v1` and the chosen model, so no new backend was written. The model list comes
  live from Ollama's `/api/tags`.
* **Missing checkpoints.** If M1's checkpoint is missing, the API runs without roles and drops the role prior with
  a note instead of refusing every request; a missing M2 or M4 still gives 503 with the command that fixes it, and
  the web app greys those options out. This lets a fresh clone (and CI) explain a paper with the extractive
  baseline, BM25 and the lexical verifier.
* **API prefix.** Routes answer under `/api` (used by the web app and the Vite proxy) and, for v1 compatibility,
  without it.
* **Streaming.** `POST /explain?stream=true` sends Server-Sent Events from a worker thread through a queue; the web
  app reads them with `fetch` because `EventSource` cannot send a POST body.
* **Sample papers.** Only CC BY papers are offered. `scripts/download_samples.py` checks the licence link on each
  paper's arXiv page before downloading. The QASPER paper (arXiv:2105.03011, CC BY 4.0, 0.5 MB) is committed so that
  the demo and the end-to-end test work offline; the other two are downloaded. This needed `arxiv.org` to be
  reachable; the build environment's network allowlist was extended for it.
* **Page boxes.** The parser now keeps each paragraph's normalised bounding boxes per page, so the PDF viewer can
  highlight the exact cited paragraph. It also drops the vertical arXiv stamp, rejoins words hyphenated across text
  blocks and reads the title and authors.
* **Frontend stack.** React 19, Vite 8 and TypeScript 6, Tailwind CSS 4, shadcn/ui-style components, Framer Motion,
  react-pdf (PDF.js), Recharts and React Flow (`@xyflow/react`), as named in the plan. Additions, each with a reason:
  - Radix UI primitives (dialog, select, switch, toggle group, tabs, tooltip, collapsible): shadcn/ui components are
    built on them; we wrote the few components we need in `web/src/components/ui/` instead of running the shadcn
    CLI.
  - `lucide-react` icons (the shadcn/ui icon set), and `clsx`, `tailwind-merge`, `class-variance-authority` (the
    shadcn/ui `cn()` and variant helpers).
  - `@fontsource-variable/inter`: Inter served from the app itself, so no font CDN is contacted.
  - Not added: a router (three views; a small History-API router in `lib/router.ts`), a state library (one React
    context), and a split-pane library (a small accessible splitter with keyboard support).
  - Testing: Vitest, React Testing Library and jsdom for unit tests; `@playwright/test` for the end-to-end test.
* **Role colours.** Five role colours (light and dark sets) were checked with a palette validator for lightness,
  chroma, colour-vision-deficiency separation and contrast. Every role mark also carries a letter or icon and a
  label, so colour is never the only cue.
* **No real LLM in the build environment.** Ollama was not available where v2 was built, and Hugging Face was
  blocked, so the deep and visual levels were exercised only with stub generators (unit tests) and a local stub
  server that copies sentences from the prompt (manual UI check, not used for screenshots or numbers). A run with
  `qwen3:4b` is the first thing to do before the demo.

## M1 review dashboard (Review 2)

* **Transformers pinned below 5 for GPU runs.** Transformers 5 removed `TrainingArguments(warmup_ratio=...)`, which
  `generation/sft.py` uses, and this broke the M3 QLoRA run on Colab. `requirements-gpu.txt` now pins
  `transformers>=4.51,<5` (4.51 is the first release with Qwen3). We pinned rather than rewriting `sft.py` for both
  versions because the notebook installs `requirements-gpu.txt` and the CPU code does not use `TrainingArguments`.
* **One review template for all four models.** `web/src/components/review/` holds `ReviewLayout` (header, sticky
  section navigator with scroll-spy, presentation mode), `ReviewSection`, `MetricCard`, `ExpandableExplainer` and
  `SourceNote`. Only the M1 page exists; M2–M4 are listed as "later" in the Model reviews menu.
* **All numbers come from the API.** `GET /review/m1` parses `results/`, `configs/` and the CSAbstruct files and
  computes the analysis (best model, gain from context, per-class gains, hardest class and its confusions, gap to the
  published micro-F1) on the server. The page formats; it never holds a number. A missing file shows "Not available".
* **Published comparison uses micro-F1.** Cohan et al. (2019) Table 3 reports micro-F1 on CSAbstruct, so the table
  compares our micro-F1, not macro-F1. The four rows were read from the paper itself (arXiv:1909.04054v2). Search
  summaries quoted 84.8 for the joint model; that is the NICTA column, not CSAbstruct (83.1).
* **A not-comparable row on purpose.** Lan et al. (Findings of EMNLP 2024, arXiv:2411.15623) report 76.8 micro-F1 on
  CS-Abstracts (Gonçalves et al. 2020), a different dataset with other abstracts and labels. It is listed, greyed, as
  "not directly comparable" so the table cannot be misread. Brack et al. (arXiv:2102.06008) list CSAbstruct but
  report no CSAbstruct score, so they are not in the table.
* **Still to verify.** Other peer-reviewed CSAbstruct results after 2019 (we found none we could check from the paper
  itself); the dataset licence on the Hugging Face dataset card (Hugging Face is blocked here; the GitHub repository
  carries an Apache-2.0 LICENSE and no separate data licence).
* **Confusion matrices and errors are from seed 0.** `experiments/m1_roles.py` saves them for the first seed only;
  the page and the notebook say so next to them.
* **Page URLs that match API routes.** The API is mounted at `/` and `/api`, so `/review/m1` is both a page and an
  API route. A middleware serves the web app to browser navigations (`Accept: text/html`) outside `/api`, `/assets`
  and the API docs; API clients still get JSON.
* **Live demo uses the real checkpoint.** `POST /roles/predict` loads `roles.checkpoint` from the pipeline config and
  answers 503 with the fix (`make train-tiny`) when it is missing. The Playwright test points the server at
  `checkpoints/m1_tiny` or, when that is missing (CI downloads no data), at a tiny M1 trained in seconds on made-up
  abstracts by `scripts/e2e_fixture.py`.
* **Evaluation notebook.** `notebooks/m1_role_classifier_review.ipynb` is committed with its outputs. It reads
  `results/`, retrains seed 0 live (scratch output, nothing written to `results/`) and ends with a scorecard of the
  four course KPIs. `make notebook` re-executes it; this added `nbformat`, `nbclient` and `ipykernel` to the
  requirements (the minimum to run a notebook headlessly, instead of all of Jupyter).
* **KPI interpretation.** The course does not define the task behind each KPI, so the scorecard states ours:
  ROUGE-L = TLDR generation on SciTLDR test; extraction F1 = M1 sentence-role micro-F1; factual consistency = M4
  balanced accuracy on the proxy task (the shown-claim support rate is judged by M4 itself and is not used);
  processing time = slowest end-to-end PDF run. Only processing time meets its target with the CPU models.
* **Dev-only M1 tuning was started and stopped.** A short search (longer patience, more dropout, lower learning rate)
  on the dev split was stopped because the jobs starved each other on a 4-core CPU without finishing a run. No
  setting was changed and no number came from it.
