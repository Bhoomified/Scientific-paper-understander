# Contributions

PaperTrace is split into four equal ownership areas. Each member owns one trained model, one system module, a share
of the common files, the tests for all of these, and four report chapters.

> **How this PR was produced.** All commits in this PR were generated in a single Claude Code session run by one
> team member, and git records that person as the author of every commit. Ownership below is *documented, not
> authored*: commits were grouped so each area's development can be reviewed as a unit, and no commit is
> attributed to a team member in git metadata. Each member should review their area in this PR, then make their
> own follow-up commits (tasks at the end of this file).

## Ownership areas

| Area | Vaishnavi | Bhoomi | Srinidhi | Sneha |
| --- | --- | --- | --- | --- |
| Trained model | M3 generator (`generation/`) | M1 roles (`roles/`) | M2 retriever (`retrieval/`) | M4 verifier (`verification/`) |
| System module | `pipeline/`, `api/` | `parsing/` | `scripts/run_experiments.py`, `experiments/`, `scripts/make_figures.py` | `web/` (React web app) |
| Shared files | `common/schema.py`, `common/config.py` | `common/text.py`, `common/vocab.py`, `scripts/download_data.py` | `common/metrics.py`, `common/stats.py`, `scripts/check_leakage.py` | `common/seed.py`, `common/logging.py`, `common/io.py`, CI workflow |
| Tests | `tests/generation`, `tests/pipeline`, `tests/api` | `tests/parsing`, `tests/roles` | `tests/retrieval`, `tests/common/test_metrics_stats.py` | `tests/verification`, `web/src/**/*.test.*`, `web/e2e/`, `tests/common/test_io_seed.py` |
| Report chapters | Introduction, Problem formulation, M3, System architecture | Dataset description, Preprocessing, M1, Limitations | Experimental setup, Results, Ablations, Error analysis | M4, Baseline comparisons, Demo, Future scope |

Files that did not fit the specification's table were assigned to the closest area:

* **Vaishnavi:** packaging, configs for M3 and the pipeline, the Colab notebook, `ARCHITECTURE.md`, README, this file.
* **Bhoomi:** `dataset_stats.py`, `data/README.md`, `DECISIONS.md`, the shared test fixtures in `tests/conftest.py`.
* **Srinidhi:** `common/leakage.py` (used by `check_leakage.py`), `tests/experiments`, `configs/pipeline_full.yaml`,
  `results/`.
* **Sneha:** the M4 configs, `DEMO.md`, `TESTING.md`, the screenshots.

### Report chapters (`docs/REPORT.md`)

| Owner | Chapters |
|---|---|
| Vaishnavi | Abstract, 1 Introduction, 2 Background, 3 Literature review, 4 Research gap, 5 Problem formulation, 6 Objectives, 7 Methodology, 8 System architecture, 9.3 M3, 12 Implementation, 21 Conclusion, 22 References |
| Bhoomi | 9.1 M1, 10 Datasets, 11 Preprocessing, 19 Limitations |
| Srinidhi | 9.2 M2, 13 Training and validation, 14 Experimental setup, 16 Results, 17 Ablations, 18 Error analysis |
| Sneha | 9.4 M4, 12.1 Demo application, 15 Baselines, 20 Future scope |

## Dependencies between members

| Member | Uses from others | Others use from them |
|---|---|---|
| Vaishnavi (M3, pipeline, API) | parsed paragraphs (Bhoomi); `RolePredictor` (Bhoomi); `Retriever` (Srinidhi); `Verifier` and baselines (Sneha); `io`/`logging` (Sneha) | `Paragraph`/`Claim`/`Card` schema and `load_config` are used by every module; the API serves the web app (Sneha); `e2e_eval.py` runs the pipeline (Srinidhi) |
| Bhoomi (M1, parsing, data) | `schema` and `config` (Vaishnavi); `metrics` for macro-F1 (Srinidhi); `seed`/`io` (Sneha); leakage keys (Srinidhi) | M1 role distributions feed the role prior (Srinidhi) and the app's role colours (Sneha); `text.py`/`vocab.py` are used by M2 and M4 tiny models; downloaded data feeds every experiment |
| Srinidhi (M2, experiments, figures) | M1 predictions for the role prior (Bhoomi); tokenizers (Bhoomi); M4 training and reports (Sneha); pipeline (Vaishnavi) | `Retriever` is used by the pipeline and the extractive generator (Vaishnavi); `metrics`/`stats` by every training loop; leakage exclusions by every loader; results tables are shown in the app (Sneha) |
| Sneha (M4, web app, CI) | synthetic errors use `text.py` (Bhoomi); `metrics` and `calibrate` thresholds (Srinidhi); pipeline (Vaishnavi) | `Verifier` gates every claim in the pipeline (Vaishnavi) and filters silver cards (`build_silver.py`); `seed`/`io`/`logging` are used everywhere; CI checks every PR |

## Follow-up tasks after this PR (each member, in their own commits)

Common to everyone:

1. Review your area of this PR and fix anything you disagree with, in your own commits.
2. Annotate **8 test papers** (32 in total) for the end-to-end evaluation. Run `experiments/e2e_eval.py cards` for
   E0, E1, E2 and A1–A6, then fill the `supported` column of the sheets. Double-annotate 2 papers of another
   member for Cohen's kappa.
3. Write and polish your four report chapters with the numbers that your GPU runs add to `results/`, regenerated
   with `make figures`.

Per member:

| Member | Full-mode training on Colab (notebook section) | Then |
|---|---|---|
| Vaishnavi | §4: build SFT data (+ silver cards if an LLM server is available), QLoRA on Qwen3-4B | run E0/E1/E2 and the ablations (§5); test H1 and H4 with `e2e_eval.py score`; point the demo at the adapter |
| Bhoomi | §1: SciBERT M1, 3 seeds, with and without the context BiLSTM | compare per-class errors with the tiny-model error analysis; measure role transfer from abstracts to full-paper paragraphs on the annotated papers |
| Srinidhi | §2: BGE-small M2 on QASPER, `fit_prior` on QASPER dev | test H2 with `m2_qasper_eval.py --name full`; add the full-mode tables to `make_figures.py` |
| Sneha | §3: DeBERTa-v3 M4 on SciFact + synthetic errors, MNLI-only baseline, MiniCheck | test H3 with `m4_compare.py` (including `--test-jsonl` with the annotated generated claims); filter all-caps common words from harvested entity names (error analysis, Section 18) |

## Version 2 (explanation levels and the web app)

Version 2 was built in one session on the branch `feat/ui-v2-explainer-levels`, like v1. Ownership follows the v1
areas: each new file goes to the member who owns the module it extends. Unlike v1, the v2 commits were not split
evenly by owner; each member should review their part and continue it in their own commits.

| Member | v2 files | Tests |
|---|---|---|
| Vaishnavi (M3, pipeline, API) | `generation/levels.py`, `generation/profile.py`, level support in `generation/backends.py` and `generation/extractive.py`, `pipeline/levels.py`, `pipeline/cache.py`, Ollama choice in `pipeline/orchestrator.py`, `api/main.py`, `api/components.py`, `common/schema.py` (level models) | `tests/generation/test_levels.py`, `tests/pipeline/test_levels.py`, `tests/api/test_api_v2.py` |
| Bhoomi (M1, parsing, data) | page boxes, title and authors, arXiv stamp and hyphenation fixes in `parsing/`, `samples/`, `scripts/download_samples.py`, role colours and the paper map (`web/src/lib/roles.ts`, `web/src/components/RoleTag.tsx`, `PaperMapStrip.tsx`, `PageHighlights.tsx`, `ParagraphList.tsx`) | `tests/parsing/` additions |
| Srinidhi (M2, experiments, figures) | `common/results.py`, `api/results.py`, `scripts/make_figures.py` (model names moved to `common/results.py`), the Evaluation page and charts (`web/src/views/Evaluation.tsx`, `ResultsChart.tsx`, `TrustOverview.tsx`) | `/results` tests in `tests/api/test_api_v2.py` |
| Sneha (M4, web app, CI) | the web app shell and components in `web/` not listed above (landing, workspace, claim badges, settings, profile, ask drawer, compare mode, export, method flow, concept map), `web/e2e/`, `scripts/demo_setup.py`, `Makefile` demo targets, `.github/workflows/ci.yml` web job, removal of the v1 demo page | `web/src/**/*.test.*`, `web/e2e/smoke.spec.ts` |

v2 commits by owner:

* Vaishnavi: `c6e30e6` feat(generation): reader profiles and level prompts and schemas; `c76fc8a`
  feat(pipeline): verified levels with a result cache; `ce59080` feat(api): streaming /explain and the new
  endpoints; `b61ad0a` fix(api): explain without M1 when its checkpoint is missing.
* Bhoomi: `284b9c8` feat(parsing): page boxes, title and authors; `a7087e8` fix(parsing): arXiv stamp and
  hyphenation; `8035abf` feat(data): CC BY sample papers.
* Srinidhi: `197f4a9` fix(web): evaluation legends and tables (with the key-number layout); the evaluation page
  and `/results` are part of `9399c37` and `ce59080`.
* Sneha: `9399c37` feat(web): the React workspace; `51e3cf0` feat(demo): make demo; `f4c82e6` refactor(app):
  remove the v1 demo page; `5c089f0` test(web): Playwright smoke test; `f5d5424` ci: web job; `8a48422`
  fix(web): setup panel title; and the v2 documentation commit.

v2 follow-up tasks:

| Member | Task |
|---|---|
| Vaishnavi | Run the deep and visual levels with `qwen3:4b` through Ollama on the three samples and fix prompt or schema problems; then with the fine-tuned adapter. |
| Bhoomi | Check the page boxes and highlights on two-column papers with figures and tables; extend the parser to table cells so key numbers can cite tables. |
| Srinidhi | Add per-level supported and withheld rates to `results/` from the runs above and show them on the Evaluation page. |
| Sneha | Run the five-minute demo script (docs/DEMO.md) on macOS with `make demo`; split `web/src/views/Workspace.tsx` into smaller components; a small user test of the levels and profiles. |

## Files and their owners

Generated from the repository: top-level classes (with methods) and functions per file, and the number of tests per test file.

### Vaishnavi

| File | Classes and functions (top level) | Tests |
|---|---|---|
| `.gitignore` | – |  |
| `LICENSE` | – |  |
| `Makefile` | – |  |
| `README.md` | – |  |
| `configs/m3_full.yaml` | – |  |
| `configs/pipeline.yaml` | – |  |
| `docs/ARCHITECTURE.md` | – |  |
| `docs/CONTRIBUTIONS.md` | – |  |
| `notebooks/colab_full_training.ipynb` | – |  |
| `pyproject.toml` | – |  |
| `requirements-gpu.txt` | – |  |
| `requirements.txt` | – |  |
| `scripts/build_silver.py` | `load_verifier()`, `main()` |  |
| `src/papertrace/__init__.py` | – |  |
| `src/papertrace/api/__init__.py` | – |  |
| `src/papertrace/api/main.py` | `PaperStore` (__init__, add, get), `PaperOut`, `Choices`, `CardRequest`, `AskRequest`, `_config()`, `_components()`, `health()`, `upload_paper()`, `make_card()`, `ask()` |  |
| `src/papertrace/common/config.py` | `deep_merge()`, `parse_override()`, `load_config()`, `get()`, `resolve_path()` |  |
| `src/papertrace/common/schema.py` | `Paragraph` (_non_empty, role), `Claim`, `Card`, `GenClaim` (_claim_non_empty, _normalise_cites), `GenOutput`, `Answer` |  |
| `src/papertrace/generation/__init__.py` | – |  |
| `src/papertrace/generation/backends.py` | `GeneratorError`, `Generator` (generate), `_messages()`, `OpenAICompatGenerator` (__init__, available, generate), `HFGenerator` (__init__, _encode, generate), `create_generator()` |  |
| `src/papertrace/generation/data_builder.py` | `tldr_examples()`, `_qasper_answer()`, `qa_examples()`, `silver_examples()`, `build()`, `main()` |  |
| `src/papertrace/generation/decoding.py` | `DecodeError`, `strip_think()`, `extract_json_object()`, `repair_json()`, `parse_json()`, `_normalise_claims()`, `to_card()`, `decode_card()`, `decode_claim()`, `decode_answer()`, `generate_with_retry()` |  |
| `src/papertrace/generation/extractive.py` | `ExtractiveGenerator` (__init__, _candidates, _best, generate) |  |
| `src/papertrace/generation/prompts.py` | `Prompt` (messages), `format_paragraph()`, `build_card_prompt()`, `build_rewrite_prompt()`, `build_tldr_prompt()`, `build_qa_prompt()` |  |
| `src/papertrace/generation/sft.py` | `_prompt_ids()`, `build_features()`, `CausalLMCollator` (__init__), `target_only_loss()`, `train_qlora()`, `main()` |  |
| `src/papertrace/pipeline/__init__.py` | – |  |
| `src/papertrace/pipeline/orchestrator.py` | `ComponentError`, `Components` (describe), `load_pipeline_config()`, `apply_choices()`, `_load_verifier()`, `build_components()`, `get_components()`, `_ms()`, `prepare_paragraphs()`, `_verify()`, `_check_claim()`, `explain()`, `ask()` |  |
| `tests/api/__init__.py` | – | 0 |
| `tests/api/test_api.py` | – | 4 |
| `tests/common/test_config.py` | – | 2 |
| `tests/common/test_schema.py` | – | 1 |
| `tests/generation/__init__.py` | – | 0 |
| `tests/generation/_shared.py` | – | 0 |
| `tests/generation/test_backends.py` | – | 3 |
| `tests/generation/test_data_builder.py` | – | 3 |
| `tests/generation/test_decoding.py` | – | 6 |
| `tests/generation/test_extractive.py` | – | 2 |
| `tests/generation/test_prompts.py` | – | 2 |
| `tests/generation/test_sft_masking.py` | – | 3 |
| `tests/pipeline/__init__.py` | – | 0 |
| `tests/pipeline/test_orchestrator.py` | – | 6 |

### Bhoomi

| File | Classes and functions (top level) | Tests |
|---|---|---|
| `configs/m1_full.yaml` | – |  |
| `configs/m1_tiny.yaml` | – |  |
| `data/README.md` | – |  |
| `docs/DECISIONS.md` | – |  |
| `scripts/dataset_stats.py` | `_row()`, `csabstruct_stats()`, `scitldr_stats()`, `qasper_stats()`, `scifact_stats()`, `main()` |  |
| `scripts/download_data.py` | `fetch()`, `extract()`, `main()` |  |
| `src/papertrace/common/text.py` | `normalize_text()`, `normalize_title()`, `tokenize()`, `content_words()`, `find_numbers()`, `split_sentences()` |  |
| `src/papertrace/common/vocab.py` | `Vocab` (__init__, build, pad_id, encode, decode, save, load), `_pad()`, `WordTokenizer` (__init__, save, load), `HFTokenizer` (__init__, save, load), `build_tokenizer()`, `load_tokenizer()` |  |
| `src/papertrace/parsing/__init__.py` | – |  |
| `src/papertrace/parsing/grobid_client.py` | `GrobidError`, `_text()`, `tei_to_paragraphs()`, `GrobidClient` (__init__, parse) |  |
| `src/papertrace/parsing/paragraphs.py` | `is_caption()`, `RawParagraph`, `_ends_sentence()`, `split_long()`, `finalize_paragraphs()`, `paragraphs_from_sections()`, `paragraphs_from_sentences()`, `paragraph_index()` |  |
| `src/papertrace/parsing/pdf_parser.py` | `PDFParseError`, `_open()`, `_blocks()`, `_running_lines()`, `_is_heading()`, `_clean_heading()`, `parse_pdf()`, `parse_document()`, `write_pdf()` |  |
| `src/papertrace/roles/__init__.py` | – |  |
| `src/papertrace/roles/baselines.py` | `_flatten()`, `MajorityBaseline` (fit, predict), `TfidfLogRegBaseline` (__init__, fit, predict_proba, predict) |  |
| `src/papertrace/roles/dataset.py` | `Document`, `load_csabstruct()`, `label_counts()`, `class_weights()`, `iterate_batches()`, `collate()` |  |
| `src/papertrace/roles/model.py` | `mean_pool()`, `TinySentenceEncoder` (__init__, forward), `HFSentenceEncoder` (__init__, forward), `RoleClassifier` (__init__, head_parameters, forward), `build_model()`, `count_parameters()`, `save_checkpoint()`, `load_checkpoint()` |  |
| `src/papertrace/roles/predict.py` | `RolePredictor` (__init__, load, predict_sentences, predict) |  |
| `src/papertrace/roles/train.py` | `warmup_linear()`, `predict_docs()`, `evaluate()`, `train_epoch()`, `make_optimizer()`, `train()`, `main()` |  |
| `tests/__init__.py` | – | 0 |
| `tests/common/test_text.py` | – | 3 |
| `tests/common/test_vocab.py` | – | 3 |
| `tests/conftest.py` | – | 0 |
| `tests/parsing/__init__.py` | – | 0 |
| `tests/parsing/test_paragraphs.py` | – | 5 |
| `tests/parsing/test_pdf_parser.py` | – | 5 |
| `tests/roles/__init__.py` | – | 0 |
| `tests/roles/test_baselines.py` | – | 1 |
| `tests/roles/test_dataset.py` | – | 2 |
| `tests/roles/test_model.py` | – | 3 |
| `tests/roles/test_predict.py` | – | 1 |
| `tests/roles/test_train.py` | – | 1 |
| `tests/scripts/__init__.py` | – | 0 |
| `tests/scripts/test_dataset_stats.py` | – | 2 |

### Srinidhi

| File | Classes and functions (top level) | Tests |
|---|---|---|
| `configs/m2_full.yaml` | – |  |
| `configs/m2_tiny.yaml` | – |  |
| `configs/pipeline_full.yaml` | – |  |
| `experiments/__init__.py` | – |  |
| `experiments/_util.py` | `results_dir()`, `summarize_runs()`, `write_curve()` |  |
| `experiments/e2e_eval.py` | `condition_config()`, `card_rows()`, `run_cards()`, `_truthy()`, `per_paper_rates()`, `coverage()`, `agreement()`, `score()`, `main()` |  |
| `experiments/e2e_smoke.py` | `fetch_arxiv()`, `synth_pdfs()`, `run()` |  |
| `experiments/m1_roles.py` | `_row()`, `collect_errors()`, `run()` |  |
| `experiments/m2_qasper_eval.py` | `evaluate()`, `main()` |  |
| `experiments/m2_retrieval.py` | `_eval()`, `run()` |  |
| `experiments/m3_baselines.py` | `run()` |  |
| `experiments/m4_compare.py` | `load_verifier()`, `load_generated()`, `compare()`, `main()` |  |
| `experiments/m4_verifier.py` | `_row()`, `run()` |  |
| `scripts/check_leakage.py` | `_jsonl()`, `collect()`, `find_leaks()`, `apply_exclusions()`, `main()` |  |
| `scripts/make_figures.py` | `_style()`, `_pm()`, `_md_table()`, `_n_seeds()`, `table_m1()`, `table_m2()`, `table_m4()`, `table_m3()`, `table_e2e()`, `table_data()`, `_paired()`, `table_ablation()`, `table_qasper()`, `table_stats()`, `fig_bars()`, `fig_confusion()`, `fig_m4_types()`, `fig_curves()`, `fig_lambda()`, `inject()`, `main()` |  |
| `scripts/run_experiments.py` | `main()` |  |
| `src/papertrace/common/leakage.py` | `text_key()`, `csabstruct_keys()`, `scitldr_keys()`, `qasper_keys()`, `scifact_keys()`, `exclusions_path()`, `_load()`, `excluded_keys()`, `is_excluded()`, `split_from_path()` |  |
| `src/papertrace/common/metrics.py` | `confusion_matrix()`, `per_class_prf()`, `classification_report()`, `binary_f1()`, `balanced_accuracy()`, `auroc()`, `rank_of_first_relevant()`, `recall_at_k()`, `reciprocal_rank()`, `retrieval_report()`, `_rouge_scorer()`, `rouge_multi_ref()` |  |
| `src/papertrace/common/stats.py` | `bootstrap_ci()`, `paired_bootstrap_diff()`, `wilcoxon_signed_rank()`, `mcnemar()`, `cohens_kappa()`, `mean_std()` |  |
| `src/papertrace/retrieval/__init__.py` | – |  |
| `src/papertrace/retrieval/baselines.py` | `BM25Scorer` (score), `TfidfScorer` (score) |  |
| `src/papertrace/retrieval/dataset.py` | `infer_field()`, `RetrievalExample` (text_of), `load_scitldr_proxy()`, `qasper_paragraphs()`, `load_qasper()`, `load_examples()`, `positive_texts()` |  |
| `src/papertrace/retrieval/fit_prior.py` | `candidate_roles()`, `positive_pairs()`, `tune_lambda()`, `fit()`, `main()` |  |
| `src/papertrace/retrieval/model.py` | `mean_pool()`, `TinyTextEncoder` (__init__, forward), `HFTextEncoder` (__init__, forward), `BiEncoder` (__init__, forward, encode), `info_nce()`, `build_model()`, `count_parameters()`, `save_checkpoint()`, `load_checkpoint()` |  |
| `src/papertrace/retrieval/negatives.py` | `bm25_scores()`, `bm25_hard_negative()`, `mine_hard_negatives()` |  |
| `src/papertrace/retrieval/role_prior.py` | `RolePrior` (__init__, fit, log_prior, save, load) |  |
| `src/papertrace/retrieval/search.py` | `DenseScorer` (__init__, load, embed, score), `Retriever` (__init__, name, score_texts, search), `load_retriever()` |  |
| `src/papertrace/retrieval/train.py` | `warmup_linear()`, `rank_example()`, `evaluate_scorer()`, `dense_score_fn()`, `_batch_loss()`, `dev_loss()`, `train()`, `main()` |  |
| `tests/common/test_leakage.py` | – | 2 |
| `tests/common/test_metrics_stats.py` | – | 10 |
| `tests/experiments/__init__.py` | – | 0 |
| `tests/experiments/test_e2e_eval.py` | – | 4 |
| `tests/experiments/test_m2_qasper_eval.py` | – | 1 |
| `tests/experiments/test_m4_compare.py` | – | 1 |
| `tests/retrieval/__init__.py` | – | 0 |
| `tests/retrieval/test_dataset.py` | – | 3 |
| `tests/retrieval/test_fit_prior.py` | – | 2 |
| `tests/retrieval/test_model.py` | – | 4 |
| `tests/retrieval/test_negatives.py` | – | 1 |
| `tests/retrieval/test_role_prior.py` | – | 1 |
| `tests/retrieval/test_search.py` | – | 2 |
| `tests/retrieval/test_train.py` | – | 1 |
| `results/**` (generated CSV/JSON, tables, figures, error samples) | – | |

### Sneha

| File | Classes and functions (top level) | Tests |
|---|---|---|
| `.github/workflows/ci.yml` | – |  |
| `configs/m4_full.yaml` | – |  |
| `configs/m4_full_mnli.yaml` | – |  |
| `configs/m4_tiny.yaml` | – |  |
| `docs/DEMO.md` | – |  |
| `docs/TESTING.md` | – |  |
| `src/papertrace/common/__init__.py` | – |  |
| `src/papertrace/common/io.py` | `DataFormatError`, `ensure_dir()`, `read_jsonl()`, `write_jsonl()`, `read_json()`, `write_json()`, `write_csv()`, `read_csv()` |  |
| `src/papertrace/common/logging.py` | `get_logger()` |  |
| `src/papertrace/common/seed.py` | `set_seed()`, `seeded_rng()` |  |
| `src/papertrace/verification/__init__.py` | – |  |
| `src/papertrace/verification/baselines.py` | `overlap_score()`, `_ThresholdMixin` (score, is_supported, calibrate), `LexicalOverlapVerifier` (__init__, score_pairs), `_pair_features()`, `TfidfPairVerifier` (__init__, _features, fit, score_pairs), `MiniCheckVerifier` (__init__, score_pairs) |  |
| `src/papertrace/verification/calibrate.py` | `calibrate_threshold()`, `main()` |  |
| `src/papertrace/verification/dataset.py` | `VerificationExample`, `_scitldr_rows()`, `names_from_scitldr()`, `build_scitldr_examples()`, `load_scifact()`, `load_mnli()`, `build_split()`, `summarize()` |  |
| `src/papertrace/verification/model.py` | `exact_match()`, `TinyCrossEncoder` (__init__, forward), `HFCrossEncoder` (__init__, forward), `CrossEncoderClassifier` (__init__, forward), `build_model()`, `count_parameters()`, `save_checkpoint()`, `Verifier` (__init__, load, score_pairs, score, is_supported) |  |
| `src/papertrace/verification/synthetic.py` | `_match_case()`, `number_change()`, `harvest_names()`, `entity_swap()`, `negation()`, `comparative_flip()`, `perturb()` |  |
| `src/papertrace/verification/train.py` | `warmup_linear()`, `verification_report()`, `_batch_loss()`, `train()`, `main()` |  |
| `tests/common/__init__.py` | – | 0 |
| `tests/common/test_io_seed.py` | – | 6 |
| `tests/verification/__init__.py` | – | 0 |
| `tests/verification/test_baselines.py` | – | 2 |
| `tests/verification/test_calibrate.py` | – | 1 |
| `tests/verification/test_dataset.py` | – | 4 |
| `tests/verification/test_model.py` | – | 4 |
| `tests/verification/test_synthetic.py` | – | 5 |
| `tests/verification/test_train.py` | – | 2 |

### Shared by chapter (see "Report chapters" above)

| File | Classes and functions (top level) | Tests |
|---|---|---|
| `docs/REPORT.md` | – |  |

## Commits by owner

The bootstrap commit on `main` (README stub, `.gitignore`, LICENSE) is not part of this PR. Hashes are those of the
pushed branch.

| Owner | Commits |
|---|---|
| Vaishnavi | 15 |
| Bhoomi | 15 |
| Srinidhi | 15 |
| Sneha | 15 |

### Vaishnavi (15 commits)

1. `3c1ed90` build: add packaging, requirements, Makefile and YAML config loader
1. `aa2d00c` feat(common): define pydantic schema for paragraphs, claims and cards
1. `b39a931` feat(generation): build card, rewrite, TLDR and QA prompts with paragraph ids
1. `8992241` feat(generation): decode generator JSON with repair and one regeneration
1. `4c53cc7` feat(generation): add HF and OpenAI-compatible generator backends
1. `8f81530` feat(generation): add labelled extractive baseline generator
1. `89baaba` feat(generation): build SFT data from SciTLDR, QASPER and verified silver cards
1. `8ca88f5` feat(generation): add QLoRA fine-tuning with target-only loss masking
1. `2345e16` feat(pipeline): orchestrate parse, roles, retrieval, generation and verify-rewrite loop
1. `d170930` feat(api): serve upload, card, ask and health endpoints with FastAPI
1. `772e71e` docs(notebook): add Colab notebook for full-mode M1/M2/M4 training and M3 QLoRA
1. `07a8d07` docs(architecture): add system, data-flow, training and interface diagrams
1. `3c8284b` docs(notebook): add H2, H3 and end-to-end evaluation steps to the Colab notebook
1. `eae4b9e` docs(report): add report structure with introduction, problem formulation, M3 and system architecture
1. docs(readme): write README and CONTRIBUTIONS with results, planned runs and ownership (this commit)

### Bhoomi (15 commits)

1. `33f9765` feat(common): add text normalisation, tokenisation and sentence splitter
1. `f435c15` feat(common): add word vocabulary and tokenizers for tiny and full modes
1. `7d2f445` feat(parsing): add paragraph finalisation and optional GROBID TEI client
1. `cacb2be` feat(parsing): parse PDFs into sectioned paragraphs with PyMuPDF
1. `27e6569` feat(data): add verified dataset downloader with reachability report
1. `da767bb` feat(roles): load CSAbstruct with inverse-sqrt class weights and document batching
1. `898615d` feat(roles): add BiLSTM context head over sentence encoder
1. `7c2cda9` feat(roles): train role classifier with warmup and early stopping on dev macro-F1
1. `ed776b6` feat(roles): predict paragraph role distributions from sentence roles
1. `00f91dc` feat(roles): add majority and TF-IDF logistic regression baselines
1. `4005f0e` docs(data): document dataset sources, licences, splits and leakage handling
1. `0a7fbc6` docs(decisions): record technical decisions and blocked resources
1. `9b2b27f` feat(data): add dataset statistics script used for the report's dataset table
1. `82b618f` feat(parsing): keep figure and table captions as separate citable paragraphs
1. `f55fe97` docs(report): add dataset, preprocessing, M1 and limitations chapters

### Srinidhi (15 commits)

1. `d4e1c1a` feat(common): implement classification, ranking and ROUGE metrics
1. `0cac492` feat(common): add bootstrap, Wilcoxon, McNemar and Cohen's kappa
1. `db5bea5` feat(common): add split-leakage keys and train/dev exclusion list
1. `1917093` feat(retrieval): load SciTLDR proxy and QASPER evidence pairs with field inference
1. `e81f069` feat(retrieval): mine BM25 hard negatives from the same paper
1. `415e018` feat(retrieval): add shared-weight bi-encoder and InfoNCE loss
1. `0550657` feat(retrieval): estimate role prior P(role|field) from M1 predictions
1. `29f6127` feat(retrieval): train bi-encoder with in-batch and hard negatives
1. `fd9bbf4` feat(retrieval): add in-paper search with role prior and lexical baselines
1. `b4fdabd` feat(retrieval): fit role prior from M1 predictions and tune lambda on dev
1. `de683ef` feat(data): detect cross-split leakage and write the exclusion list
1. `bb1fa37` feat(experiments): run tiny-mode experiments for M1, M2, M3, M4 and end-to-end smoke
1. `ddb23d4` feat(figures): generate results tables and figures from results CSVs and inject them into docs
1. `153afc7` feat(experiments): add planned evaluations for H1-H4: annotated end-to-end runs, QASPER role prior, verifier comparison
1. `5a8e3c0` feat(results): add 3-seed tiny-mode results, figures and the results, ablation and error-analysis chapters

### Sneha (15 commits)

1. `86cc049` feat(common): add seeding, logging and validated JSON/CSV I/O
1. `9b77fa2` ci: run ruff and pytest on CPU in tiny mode
1. `63a2c7d` feat(verification): generate synthetic number, entity, negation and comparative errors
1. `64e1f4c` feat(verification): build SciTLDR synthetic-error and SciFact verification pairs
1. `6031499` feat(verification): add cross-encoder verifier with exact-match features for tiny mode
1. `4026948` feat(verification): calibrate decision threshold for balanced accuracy on dev
1. `68c1e23` feat(verification): add lexical-overlap, TF-IDF pair LR and MiniCheck baselines
1. `4baec40` feat(verification): train verifier with label smoothing and per-error-type evaluation
1. `c97e862` feat(app): add the v1 demo page with verified card, evidence view and component toggles (replaced by `web/` in v2)
1. `228c2ec` docs(demo): explain running the app locally, with Ollama, the LoRA adapter and the API
1. `4871b92` docs(report): add M4, baseline, demo and future-scope chapters
1. `4bbc65a` ci: fail when README or report tables drift from results/
1. `89657d1` docs(demo): add app screenshots and order the evaluation tab like the report
1. `ff3acea` feat(app): download the card with its cited paragraphs as JSON (now the web app's JSON export)
1. `1d98f4d` docs(testing): record test coverage, the last test runs and the clean-environment check
