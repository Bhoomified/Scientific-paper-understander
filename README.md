# PaperTrace

**Evidence-grounded scientific paper understanding using deep learning**

Deep Learning Course Project · KLE Technological University, Hubballi  
**Worklet:** N4 — Scientific Paper Understanding · **Milestone:** Phase 2 / Review 2

PaperTrace transforms computer-science research papers into understandable, citation-supported explanations. Rather than relying on an unconstrained summarizer, it combines rhetorical sentence classification, evidence retrieval, language-model generation and claim verification in a modular pipeline. Each displayed factual claim is linked to supporting paragraphs; unsupported claims can be rewritten or withheld.

> **Review status:** M1 SciBERT fine-tuning completed in a Colab run; M2 and M4 tiny checkpoints generated locally (team-reported). Qwen3-4B is available as a zero-shot generator through Ollama. Latest checkpoint metrics and active end-to-end model selections must be verified on the evaluation machine. Advanced M2–M4 fine-tuning and final worklet KPI validation remain pending.

## 1. Problem statement and objectives

Scientific papers are difficult to understand without domain expertise. Conventional AI summarizers may omit important experimental details, generate unsupported statements or provide no traceable evidence for their outputs.

PaperTrace aims to:

- Identify the rhetorical roles of sentences in scientific text.
- Retrieve relevant evidence for each explanation field.
- Generate quick, detailed and visual explanations appropriate to the reader's background.
- Verify generated claims against cited evidence and withhold claims that fail verification.
- Evaluate the individual models and complete pipeline using reproducible experiments, ablations and independent human assessment.

## 2. System architecture

```mermaid
flowchart TD
    A[PDF upload or arXiv ID] --> B[PDF parser and paragraph IDs]
    B --> C[M1: SciBERT + Context BiLSTM]
    C --> D[M2: Evidence retrieval]
    B --> D
    D --> E[M3: Qwen3-4B via Ollama]
    E --> F{M4: Claim verification}
    F -->|Supported| G[Display claim and cited evidence]
    F -->|First failure| H[Rewrite with feedback]
    H --> I{Verify again}
    I -->|Supported| G
    I -->|Failed| J[Withhold claim]
    G --> K[Quick summary / Deep explanation / Visual view]
    J --> K
```

The diagram represents the intended Phase 2 model combination. BM25/TF-IDF retrieval, extractive generation and lexical verification are available as fallbacks and comparison baselines. The learned role prior is disabled until recalibrated with the new M1 checkpoint.

| Module | Implemented Phase 2 model | Task | Training status |
| --- | --- | --- | --- |
| M1 — Role classifier | SciBERT + Context BiLSTM | Five-class sequential sentence classification | Full supervised fine-tuning, one Colab run reported |
| M2 — Retriever | BiLSTM bi-encoder | Rank evidence candidates by similarity | Tiny model trained locally; BGE upgrade pending |
| M3 — Generator | Qwen3-4B via Ollama | Evidence-conditioned explanations | Pretrained zero-shot inference; QLoRA pending |
| M4 — Verifier | Tiny Transformer cross-encoder | Supported vs unsupported claim classification | Tiny model trained locally; DeBERTa upgrade pending |

## 3. Research and datasets

| Dataset | Usage | Rationale |
| --- | --- | --- |
| [CSAbstruct](https://github.com/allenai/sequential_sentence_classification) | M1 training and evaluation | Scientific abstracts with sentence-level rhetorical labels |
| [SciTLDR](https://github.com/allenai/scitldr) | M2/M4 proxy training; M3 summary evaluation and planned SFT | Scientific summaries and oracle evidence sentences |
| [QASPER](https://allenai.org/project/qasper) | M2 benchmark; planned BGE training | Research-paper questions with paragraph-level evidence |
| [SciFact](https://github.com/allenai/scifact) | Planned full M4 training/evaluation | Scientific claims with annotated evidence and veracity labels |
| arXiv PDFs | Application demonstrations and end-to-end evaluation | Real scientific papers for document-level testing |

### CSAbstruct: M1 dataset justification

The original CSAbstruct dataset introduced by Cohan et al. contains 2,189 computer-science abstracts with annotations for five rhetorical categories: `BACKGROUND`, `OBJECTIVE`, `METHOD`, `RESULT` and `OTHER`. Sequential sentence classification exploits the surrounding sentences to resolve ambiguous roles.

The repository's historical filtered training split contains 1,642 abstracts; the held-out test contains 226 abstracts and 1,349 sentences (`results/m1_data.json`). The new run's exact counts, class distribution and file hashes are exported in `results/phase2/dataset.json`.

Official splits are retained, with leakage exclusions applied to training/development only. Class weights are calculated from training labels. Hyperparameters, thresholds and checkpoint selection must use development data, not test performance. See [data documentation](data/README.md) and [leakage report](results/leakage_report.json).

## 4. Deep learning implementation

### M1 — SciBERT contextual role classifier

**Input:** an ordered sequence of sentences in a scientific abstract.  
**Output:** a five-class probability distribution for each sentence.

```mermaid
flowchart LR
    S[Ordered sentences] --> T[WordPiece tokenizer]
    T --> E[SciBERT encoder]
    E --> P[Masked mean pooling]
    P --> L[Context BiLSTM]
    L --> D[Dropout]
    D --> C[Linear: 256 to 5 logits]
    C --> O[Softmax at inference]
```

SciBERT provides domain-specific contextual token embeddings. Masked mean pooling creates a 768-dimensional sentence representation; the context BiLSTM processes the sentence sequence in both directions, producing a 256-dimensional contextual representation. A linear classifier predicts the five roles. During fine-tuning, gradients update both the pretrained encoder and the classification head.

The previous tiny model used 128-dimensional trainable word embeddings, a sentence BiLSTM and an optional context BiLSTM. The historical ablation provides evidence that contextual modelling improves performance.

**Training configuration** (`configs/m1_phase2.yaml`):

| Hyperparameter | Configured value |
| --- | --- |
| Encoder | `allenai/scibert_scivocab_uncased` |
| Sentence token limit | 128 |
| Context hidden dimension | 128 per direction |
| Loss | Weighted cross-entropy; weights proportional to inverse square root of training class frequency |
| Optimizer | AdamW |
| Encoder / head learning rates | 2e-5 / 5e-4 |
| Batch size | 4 abstracts (configurable) |
| Maximum epochs | 8 (configurable) |
| Dropout | 0.2 |
| Early stopping | Patience 2; validation macro-F1 |
| Mixed precision | CUDA FP16 |

Actual run settings, parameter count, GPU, training duration and scores are stored in `results/phase2/m1_summary.json`. Configured defaults are not a claim that all eight epochs ran. Only one new seed is currently reported; the historical three-seed results are separate.

### M2 — Dense evidence retrieval

The tiny BiLSTM bi-encoder maps queries and candidate evidence into a shared embedding space. It uses InfoNCE contrastive learning with in-batch negatives and BM25 hard negatives. Candidate sentences/paragraphs are ranked by embedding similarity. The current local model uses SciTLDR-AIC as a proxy: gold TLDR as query, oracle sentence as positive. BM25 and TF-IDF are non-neural comparison methods. BGE-small fine-tuning on QASPER question/evidence pairs is the planned upgrade.

### M3 — Cited explanation generation

Qwen3-4B runs locally through Ollama and receives retrieved evidence and explanation instructions. It generates structured claims with paragraph citations. The extractive baseline produces only a quick summary. The deep and visual modes require a language model.

**Current mode:** zero-shot generation, not a team-fine-tuned Qwen model. The repository contains a planned QLoRA configuration (`configs/m3_full.yaml`) using 4-bit loading, rank 16, alpha 32 and supervised training data built from SciTLDR, QASPER and silver cards; training and evaluation remain pending.

### M4 — Claim verification

The tiny cross-encoder jointly processes a claim and evidence with a Transformer (128-dimensional hidden state, four attention heads, two layers). It learns to distinguish supported claims from synthetic errors including negation, entities, numbers, comparative errors and unrelated statements, using SciTLDR-A proxy data. Thresholds are calibrated on development data. Rejected generated claims may be rewritten once and then withheld if still unsupported. The planned full verifier uses DeBERTa-v3-base with SciFact and synthetic errors.

## 5. Experimental evaluation

The following tables are **historical measured results** from the repository's tiny CPU experiments, not results from the newly trained checkpoints. Three-seed means are shown unless noted otherwise. Full CSV files and standard deviations are retained in [`results/`](results/).

### M1 — CSAbstruct test

| Method | Micro-F1 | Macro-F1 |
| --- | ---: | ---: |
| Majority classifier | 0.312 | 0.095 |
| TF-IDF + logistic regression | 0.661 | 0.599 |
| BiLSTM without context | 0.650 | 0.664 |
| BiLSTM with context | 0.761 | 0.750 |
| SciBERT + Context BiLSTM (Phase 2) | See run JSON | See run JSON |

The historical context ablation improved macro-F1 by approximately 8.6 percentage points. OBJECTIVE was the hardest class for the historical contextual model (F1 ≈ 0.57). The new model's performance must be assessed separately.

![Historical M1 macro-F1 comparison](results/figures/m1_macro_f1.png)

**Published comparison — CSAbstruct, micro-F1**

| Method | Published micro-F1 |
| --- | ---: |
| Joint SciBERT sentence encoding | 83.1% |
| Hierarchical LSTM + attention + CRF | 81.3% |
| SciBERT + Transformer | 78.8% |
| SciBERT + Transformer + CRF | 78.5% |
| PaperTrace historical contextual BiLSTM | 76.1% |

Source: Cohan et al., EMNLP 2019, [Table 3](https://arxiv.org/abs/1909.04054). These are published historical benchmarks, not a current SOTA leaderboard. Differences in training exclusions and evaluation setup must be considered; macro-F1 and micro-F1 must not be mixed.

### M2 — SciTLDR-AIC proxy test

| Method | Recall@10 | MRR |
| --- | ---: | ---: |
| BM25 | 0.875 | 0.622 |
| TF-IDF cosine | 0.887 | 0.638 |
| Tiny bi-encoder | 0.848 | 0.582 |
| Tiny bi-encoder + historical role prior | 0.848 | 0.587 |

The learned retriever did not outperform TF-IDF in this historical experiment. On the separate QASPER test, BM25 Recall@10 was 0.625 versus 0.412 for tiny M2 (seed 0). This motivates domain-specific BGE training; the old role prior is not reused automatically with SciBERT.

### M3 — SciTLDR-A baseline test

| Method | ROUGE-L max | ROUGE-L mean |
| --- | ---: | ---: |
| Lead-1 sentence | 24.98 | 17.22 |
| Extractive via M2 | 23.04 | 16.39 |
| Qwen3-4B zero-shot | Pending | Pending |

### M4 — SciTLDR-A synthetic error proxy test

| Method | Balanced accuracy | Supported F1 | AUROC |
| --- | ---: | ---: | ---: |
| Lexical overlap | 0.682 | 0.737 | 0.668 |
| TF-IDF pair features + LR | 0.771 | 0.786 | 0.822 |
| Tiny Transformer cross-encoder | 0.820 | 0.828 | 0.875 |

The tiny verifier improves over the baselines on this proxy dataset, but number and entity errors remain difficult. Its accuracy does not establish the factual consistency of generated explanations on unseen papers.

### Latest Phase 2 evidence

Run from the repository root after extracting the Colab export:

```bash
python -m json.tool results/phase2/m1_summary.json
python -m json.tool results/phase2/dataset.json
```

The summary's `selected` object contains the actual selected run; `macro_mean`, `micro_mean`, `runs` and `ablation_runs` document the experiment set. The evaluation export also contains `history.json`, `confusion.png`, `loss.png` and `errors.json`. Do not substitute historical baseline values for these new results. If these files are missing from a clone, obtain the team's evaluation export.

### Required university KPIs

| Worklet KPI | Target | Evidence / status |
| --- | --- | --- |
| ROUGE-L | ≥ 35 | Historical extractive max 23.04; evaluate generative outputs |
| Extraction F1 | ≥ 80% | Independent evidence-extraction evaluation pending |
| Factual consistency | ≥ 90% | Human-judged supported-claim evaluation pending |
| Paper processing time | ≤ 30 s | Measure real PDFs with active models, including generation |

Historical synthetic PDF smoke runs are not real-paper latency evidence. M1 classification F1 is not extraction F1, and verifier acceptance is not independent factual validation.

## 6. Technology stack

| Layer | Technologies |
| --- | --- |
| Deep learning | Python, PyTorch, Hugging Face Transformers |
| Models | SciBERT, BiLSTM, Qwen3-4B, tiny Transformer |
| Retrieval and metrics | BM25, TF-IDF, dense similarity, scikit-learn, ROUGE |
| Backend | FastAPI, Uvicorn |
| Frontend | React, TypeScript, Vite, Tailwind CSS, Recharts |
| Local inference | Ollama |
| Training and experiments | Google Colab, local CPU, notebooks, Git/GitHub |

## 7. Setup and live evaluation

### Prerequisites

Python 3.11+, Node.js 20.19+, Git, Ollama (for generation). GPU access is required for the supplied CUDA Phase 2 trainer, but local inference and tiny M2/M4 training do not require CUDA.

```bash
git clone https://github.com/Bhoomified/Scientific-paper-understander.git
cd Scientific-paper-understander
# If Phase 2 is not yet merged:
# git switch phase-2
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . "transformers>=4.51,<5"
make samples
```

### Restore model checkpoints

Obtain the trusted team-generated `papertrace_m1_trained.zip` and extract it into the repository root. It contains the M1 checkpoint and Phase 2 evaluation evidence. The trained checkpoints and raw data are not stored in Git. Obtain M2/M4 checkpoints separately or train them using the commands below.

```bash
unzip -o /path/to/papertrace_m1_trained.zip -d .
ls -lh checkpoints/m1_phase2/model.pt \
  checkpoints/m2_tiny/model.pt \
  checkpoints/m4_tiny/model.pt
```

To generate missing tiny checkpoints (skip if already restored):

```bash
python scripts/download_data.py --datasets scitldr
python -m papertrace.retrieval.train --config configs/m2_tiny.yaml
python -m papertrace.verification.train --config configs/m4_tiny.yaml
python -m papertrace.verification.calibrate --config configs/m4_tiny.yaml
```

Do not use `make train-tiny` for this review setup: it also trains the old M1 and fits a role prior for that model.

### Start Ollama, backend and frontend

Install Ollama if absent, start its server (or use the running desktop app) and ensure Qwen3-4B is available:

```bash
ollama list
ollama pull qwen3:4b  # only if missing
```

Terminal 1 — backend:

```bash
source .venv/bin/activate
PAPERTRACE_CONFIG=configs/pipeline_phase2.yaml \
python -m uvicorn papertrace.api.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 — frontend:

```bash
cd web
npm ci
npm run dev
```

Open **http://localhost:5173**. In Settings select M2 dense retrieval, Qwen3-4B through Ollama (zero-shot), M4 verifier and role prior OFF. If a checkpoint is missing, use BM25 or the lexical fallback while diagnosing the issue. Re-upload/regenerate the paper after changing settings. If the locally created `configs/pipeline_demo_local.yaml` is used instead, verify its fallback defaults and explicitly select the desired components for the demonstration.

### Five-minute live demo

1. Open Model Reviews → M1 Role Classifier (`http://localhost:5173/review/m1`); show the dataset, architecture, training history and comparison tables.
2. Classify the following sentences together: “Scientific papers contain complex technical information. This study aims to improve scientific text understanding. We fine-tune SciBERT on annotated abstracts. The proposed system improves classification performance.” Discuss the predicted roles and confidence (not guaranteed labels).
3. Open the sample QASPER paper (arXiv ID `2105.03011`) and show the quick summary, deep explanation and visual map. Click citations to inspect supporting text.
4. Demonstrate model settings and claim verification; explain verified, rewritten and withheld outputs.
5. Show actual experimental evidence and disclose the remaining KPI work.

![Existing PaperTrace interface (historical screenshot)](docs/img/v2_summary.png)

### API and tests

```bash
curl -s http://127.0.0.1:8000/api/health | python -m json.tool
curl -s http://127.0.0.1:8000/api/components | python -m json.tool
curl -s -X POST http://127.0.0.1:8000/api/roles/predict \
  -H 'Content-Type: application/json' \
  -d '{"sentences":["This study aims to improve paper understanding.","We fine-tuned SciBERT on annotated abstracts."]}' \
  | python -m json.tool
```

The prediction response should identify `checkpoints/m1_phase2` when the Phase 2 configuration is active. Inspect component status; successful server startup alone does not prove every model loaded.

```bash
python -m pytest -q
cd web && npm run test && npm run build
```

API documentation: http://127.0.0.1:8000/docs. Record actual test results before merging.

## 8. Reproducibility and repository structure

For a new CUDA training experiment, use [`notebooks/m1_phase2_colab.ipynb`](notebooks/m1_phase2_colab.ipynb), or the following on a configured GPU machine after downloading CSAbstruct and running leakage checks:

```bash
python scripts/download_data.py --datasets csabstruct
python scripts/check_leakage.py --write --report data/m1_phase2_leakage.json
python scripts/train_m1_phase2.py --seed 0 --batch-size 4 --epochs 8 --out results/raw/m1_phase2_run
```

The CUDA script exports `papertrace_m1_trained.zip`. Additional seeds and `--no-context` provide the basis for repeated trials and ablations. Use separate run outputs as needed. Select checkpoints using validation scores only.

```text
src/papertrace/
  parsing/        PDF processing
  roles/          M1 role classification
  retrieval/      M2 evidence retrieval
  generation/     M3 explanation generation
  verification/   M4 claim verification
  pipeline/       Pipeline orchestration
  api/            FastAPI endpoints
  common/         Shared utilities
web/              React application
configs/          Model and pipeline settings
notebooks/        Training and evaluation notebooks
scripts/          Data preparation, training exports and tools
experiments/      Baselines, comparisons and evaluations
results/          Metrics, plots and exported Phase 2 evidence
checkpoints/      Local weights (gitignored)
data/             Raw datasets (gitignored, documentation retained)
docs/             Architecture, report, testing and demo guides
```

## 9. Limitations and next phase

- Repeat M1 fine-tuning across independent seeds and compare with a SciBERT no-context ablation; report mean and standard deviation.
- Fine-tune BGE-small on QASPER and recalibrate the role prior with the new M1 model.
- Fine-tune Qwen3-4B using QLoRA and evaluate generated summaries against SciTLDR references.
- Train DeBERTa-v3-base on SciFact and synthetic scientific claim errors; compare with lexical and other verifier baselines.
- Independently annotate claims, measure evidence extraction and supported-claim rates, record real-paper processing latency, and validate the four university KPIs.
- Evaluate domain transfer: M1 is trained on abstracts, whereas the application may classify full-paper paragraphs; generalization is not guaranteed.

## 10. Team contributions

| Team member | Model ownership | System responsibility |
| --- | --- | --- |
| Bhoomi | M1 role classifier | PDF parsing, dataset preparation |
| Srinidhi | M2 evidence retrieval | Experiments and evaluation |
| Vaishnavi | M3 explanation generation | Pipeline and API |
| Sneha | M4 claim verification | Web application |

See [CONTRIBUTIONS.md](docs/CONTRIBUTIONS.md) for the original detailed ownership breakdown, [ARCHITECTURE.md](docs/ARCHITECTURE.md) for system design and [REPORT.md](docs/REPORT.md) for the full report.

## 11. Research references

- Cohan et al. (2019), [Pretrained Language Models for Sequential Sentence Classification](https://arxiv.org/abs/1909.04054).
- Beltagy, Lo and Cohan (2019), [SciBERT: A Pretrained Language Model for Scientific Text](https://arxiv.org/abs/1903.10676).
- Cachola et al. (2020), [TLDR: Extreme Summarization of Scientific Documents](https://arxiv.org/abs/2004.15011).
- Dasigi et al. (2021), [A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers](https://arxiv.org/abs/2105.03011).
- Wadden et al. (2020), [Fact or Fiction: Verifying Scientific Claims](https://arxiv.org/abs/2004.14974).

## License

Source code: [MIT](LICENSE). Datasets, pretrained model weights and sample papers remain subject to their original licenses. See [data/README.md](data/README.md) and [samples/README.md](samples/README.md).
