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
