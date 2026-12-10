# PaperTrace: Role-Aware Retrieval and Science-Domain Verification for Faithful Generative Explanation of Research Papers

*Course project report, Deep Learning. Team: Vaishnavi, Bhoomi, Srinidhi, Sneha (chapter ownership in
[CONTRIBUTIONS.md](CONTRIBUTIONS.md)). Every number in the Results, Ablations and Error-analysis chapters is generated
from `results/*.csv` by `scripts/make_figures.py`; GPU experiments are listed as planned and have no numbers.*

## Abstract

Students increasingly read research papers through AI-generated summaries, yet they cannot tell which generated
statements the paper actually supports. PaperTrace generates a structured explanation card for a computer-science
paper (objective, method, setup, results, claims, stated limitations and a one-sentence TLDR) in which every claim
cites paragraph ids and must pass a learned verifier before it is shown; a claim that fails is rewritten once with
feedback and otherwise withheld and listed as "could not verify". The system combines four trained models: a
rhetorical-role classifier (M1), a dense in-paper retriever with a role prior (M2), a generative explainer (M3,
Qwen3-4B with QLoRA) and a science-domain claim verifier (M4). This report describes the complete implementation and
the CPU experiments run so far with small, randomly initialised ("tiny") versions of M1, M2 and M4 on CSAbstruct and
on SciTLDR-based proxy tasks, plus extractive baselines for M3 and an end-to-end smoke run. The GPU experiments that
test our four hypotheses (fine-tuned generator, role priors on QASPER, verifier versus MiniCheck, ablation of
verification) are implemented and scripted but not yet run.

## 1. Introduction

*(Owner: Vaishnavi)*

Generated summaries are now a common entry point into the research literature, but they fail in a way readers
cannot see: a fluent sentence that the paper never says. Tools today either summarise (Semantic Scholar TLDRs) or
attach passages to an answer (NotebookLM, citation-returning LLM APIs). We did not find a reading tool that checks
each generated statement against the paper before showing it, and reports what it could not check.

PaperTrace is built around one rule: **a generated sentence is shown only if a verifier, reading the paragraphs it
cites, judges it supported.** The generator (M3) writes everything the reader sees; the other three models decide
what M3 reads (M1, M2) and what may be shown (M4). This keeps the system generative, as the course requires, while
making each displayed claim auditable: the reader can click it and see the highlighted evidence.

Contributions of this project:

1. a complete, tested pipeline (parser, four models, verify-rewrite-withhold loop, REST API and web demo) where every
   component can be swapped for a baseline from configuration;
2. a role prior that injects rhetorical structure, learned on abstracts, into full-paper evidence retrieval;
3. a science-domain verifier trained on SciFact plus synthetic errors built from CS papers (number, entity,
   negation, comparative, unrelated evidence), with a dev-calibrated threshold;
4. a leakage audit across all datasets, which found and removed duplicated papers across official splits;
5. CPU experiments for M1, M2 and M4 in tiny mode (3 seeds), M3 extractive baselines and an end-to-end run, with
   the GPU experiments fully scripted.

## 2. Background and related work

*(Owner: Vaishnavi)*

**Scientific summarisation and QA.** SciTLDR (Cachola et al., Findings EMNLP 2020) introduced extreme one-sentence
summaries of CS papers with multiple references per test paper. QASPER (Dasigi et al., NAACL 2021) poses
information-seeking questions over full NLP papers with annotated evidence paragraphs.

**Rhetorical structure.** CSAbstruct (Cohan et al., EMNLP 2019) labels sentences of CS abstracts as background,
objective, method, result or other, and showed that modelling sentences jointly in their abstract context helps.
SciBERT (Beltagy et al., EMNLP 2019) provides a scientific-vocabulary encoder for such tasks.

**Dense retrieval.** DPR (Karpukhin et al., EMNLP 2020) trains bi-encoders with in-batch negatives and BM25 hard
negatives; we use the same objective inside a single paper.

**Attribution and factuality.** ALCE (Gao et al., EMNLP 2023) evaluates LLM answers with citations; FActScore (Min
et al., EMNLP 2023) scores long-form generations by atomic facts; MiniCheck (Tang et al., EMNLP 2024) is a small,
efficient grounding checker. SciFact (Wadden et al., EMNLP 2020) verifies scientific claims against abstracts.
OpenScholar (Asai et al., arXiv 2411.14199) synthesises literature with retrieval and self-feedback.

**Reading interfaces.** Paper Plain (August et al., TOCHI 2023) and ScholarPhi (Head et al., CHI 2021) augment the
reading of papers with plain-language summaries and in-situ definitions.

**Limitations generation.** LimGen (Faizullah et al., arXiv 2403.15529) and LimitGen (Xu et al., ACL 2025) study
generating or identifying the limitations of papers.

**Models and efficient fine-tuning.** Qwen3 (arXiv 2505.09388) is our generator family; LoRA (arXiv 2106.09685) and
QLoRA (arXiv 2305.14314) make fine-tuning a 4B model feasible on one T4; DeBERTaV3 (arXiv 2111.09543) is our
full-mode verifier encoder.

## 3. Literature review

*(Owner: Vaishnavi)*

| Work | What it contributes | What it leaves open for PaperTrace |
|---|---|---|
| QASPER (Dasigi et al., 2021) | full-paper QA with evidence | the authors report that models trail humans by at least 27 F1 and that 55.5% of questions need evidence from several paragraphs: evidence retrieval across a paper is the bottleneck |
| SciFact (Wadden et al., 2020) | claim verification against abstracts | the authors report that fact-checkers trained on Wikipedia or news generalise poorly to scientific claims |
| ALCE (Gao et al., 2023) | benchmark for generation with citations | the authors report that the best models lacked complete citation support 50% of the time on ELI5 |
| MiniCheck (Tang et al., 2024) | small grounding checker | benchmarked on general grounding data, not on claims about CS papers |
| CSAbstruct (Cohan et al., 2019) | sentence roles in abstracts | role models are trained on abstracts; full-paper retrieval does not use roles |
| FActScore (Min et al., 2023) | atomic-fact precision | evaluation metric, not a filter applied before display |
| OpenScholar (Asai et al., 2024) | retrieval-augmented synthesis with feedback | literature-level synthesis rather than verified reading of a single paper |
| Paper Plain / ScholarPhi | reading support interfaces | do not verify generated statements |

*(The percentages above are quoted from the cited papers, not produced by this project.)*

## 4. Research gap

1. **Author-acknowledged:** full-paper QA needs multi-paragraph evidence and models lag humans (QASPER).
2. **Author-acknowledged:** general-domain fact-checkers transfer poorly to science (SciFact).
3. **Author-acknowledged:** citation support of LLM outputs is often incomplete (ALCE).
4. **Cross-paper:** the best small grounding checker (MiniCheck) is not evaluated on claims about CS papers.
5. **Cross-paper:** rhetorical-role models exist for abstracts (CSAbstruct) but full-paper retrieval ignores roles.

PaperTrace tests whether role-aware retrieval (gaps 1, 5), a science-domain verifier (gaps 2, 4) and a
verify-before-display loop (gap 3) make generated explanations more faithful.

## 5. Problem formulation

*(Owner: Vaishnavi)*

A paper is a sequence of paragraphs $\mathcal{P} = (p_1, \dots, p_n)$ with ids, sections and pages. A card has fields
$\mathcal{F} = \{\text{objective}, \text{method}, \text{setup}, \text{results}, \text{claims},
\text{stated\_limitations}\}$ and a TLDR. For each field $f$, the system outputs claims $c$ with citation sets
$C(c) \subseteq \mathcal{P}$. A claim is displayed iff

$$ v(c, C(c)) = P_\theta(\text{supported} \mid c, C(c)) \ge \delta, $$

where $\delta$ is calibrated on dev. A rejected claim gets one rewrite $c' = G(c, C(c), \text{feedback})$ and is
displayed iff $v(c', C(c')) \ge \delta$; otherwise it is withheld. The objective is a high **supported-claim rate**
(fraction of displayed claims that humans judge supported by their citations) at useful coverage (claims shown per
field), measured on a 32-paper annotated set (planned).

**Hypotheses (stated, not claimed):**

* **H1:** fine-tuned M3 gives a higher human-judged supported-claim rate than zero-shot Qwen3-4B (Wilcoxon signed-rank over papers).
* **H2:** role priors raise evidence Recall@10 (paired bootstrap 95% CI).
* **H3:** M4 beats MiniCheck on balanced accuracy for generated CS-paper claims (McNemar).
* **H4:** removing verification causes the largest drop in supported-claim rate among all ablations.

## 6. Objectives

1. Build the four models with identical code paths for `tiny` (CPU) and `full` (GPU) modes.
2. Build the end-to-end pipeline, API and demo with swappable baselines.
3. Run all CPU-feasible experiments with 3 seeds and report mean ± std; script all GPU experiments.
4. Audit dataset splits for leakage and never tune on test.
5. Implement the statistical tests needed for H1-H4.

## 7. Methodology

The pipeline is *parse → role → retrieve → generate → verify (→ rewrite → verify) → display*. Each model is trained
separately on public data (Section 11); the pipeline is evaluated end to end. Baselines replace one component at a
time: majority / TF-IDF+LR for M1, BM25 / TF-IDF / untuned encoder for M2, lead-1 / extractive for M3, lexical
overlap / TF-IDF pair LR / MiniCheck / MNLI-only DeBERTa for M4. Because no GPU was available, tiny versions of M1,
M2 and M4 are trained on CPU and evaluated on the official CSAbstruct test set and on SciTLDR proxy tasks that need
no extra annotation; M3's fine-tuning is planned.

## 8. System architecture

*(Owner: Vaishnavi)* Diagrams (system, sequence, training workflow and class diagram) are in
[ARCHITECTURE.md](ARCHITECTURE.md). The summary:

```mermaid
flowchart LR
    PDF --> Parser --> M1[M1 roles] --> M2[M2 retrieval + role prior] --> M3[M3 generator] --> M4[M4 verifier]
    M4 -->|supported| Card
    M4 -->|fail once| Rewrite --> M3
    M4 -->|fail twice| Withheld
```

`pipeline/orchestrator.py` is the only module that wires models together; the FastAPI service and the Streamlit app
call it, and each component is selected by `configs/pipeline.yaml`.

## 9. Detailed deep-learning architecture

### 9.1 M1: hierarchical role classifier *(Owner: Bhoomi)*

For a document (abstract or paragraph) with sentences $s_1..s_m$, each sentence is encoded and mean-pooled:

$$ \mathbf{u}_i = \frac{1}{|s_i|}\sum_{t \in s_i} \mathbf{h}_{i,t}, \qquad \mathbf{h}_{i,\cdot} = \text{Enc}(s_i) $$

with Enc = SciBERT (768-d, full) or embedding(128) + BiLSTM(128 per direction) (tiny). A context BiLSTM (256 per
direction) runs over $\mathbf{u}_1..\mathbf{u}_m$, followed by dropout 0.1 and a linear layer:

$$ \mathbf{z}_i = W\,\text{Dropout}(\text{BiLSTM}(\mathbf{u}_{1:m})_i) + \mathbf{b}, \qquad
\mathcal{L}_{M1} = -\frac{1}{\sum_i w_{y_i}}\sum_i w_{y_i} \log \text{softmax}(\mathbf{z}_i)_{y_i}, \qquad
w_c \propto \frac{1}{\sqrt{\text{freq}_c}} $$

The ablation removes the context BiLSTM ($\mathbf{z}_i = W\,\text{Dropout}(\mathbf{u}_i)$). A paragraph's role
distribution is the mean of its sentences' softmax outputs.

### 9.2 M2: bi-encoder with role prior *(Owner: Srinidhi)*

*(Chapter owner: Srinidhi. Written in a following commit.)*

### 9.3 M3: cited generator with QLoRA *(Owner: Vaishnavi)*

Qwen3-4B is loaded in 4-bit NF4; LoRA adapters ($r=16$, $\alpha=32$, dropout 0.05) are added to the q, k, v, o,
gate, up and down projections: $W' = W_0 + \frac{\alpha}{r} BA$ with $A \in \mathbb{R}^{r \times d}$,
$B \in \mathbb{R}^{d \times r}$ and only $A, B$ trained. For a prompt $x$ and target $y$, the loss counts target
tokens only (prompt labels are $-100$):

$$ \mathcal{L}_{M3} = -\frac{1}{|y|}\sum_{t=1}^{|y|} \log P_\theta(y_t \mid x, y_{<t}) $$

Training: paged AdamW 8-bit, learning rate 2e-4 with cosine decay and 3% warmup, 2 epochs, max length 4096, batch 1
× gradient accumulation 16, gradient checkpointing. Output schema: `{"tldr": str, "fields": {name: [{"claim": str,
"cites": ["P12"]}]}}`, validated with pydantic.

### 9.4 M4: cross-encoder verifier *(Owner: Sneha)*

Input `[CLS] claim [SEP] evidence [SEP]` (max 512 tokens full, 256 tiny). Full: DeBERTa-v3-base, first-token state,
Linear(768→2). Tiny: word + position + segment + exact-match embeddings, 2 pre-norm Transformer layers
($d=128$, 4 heads, FFN 256), [CLS] state, Linear(128→2). The exact-match embedding marks tokens present in the
other segment. Loss: cross-entropy with label smoothing $\epsilon = 0.1$,

$$ \mathcal{L}_{M4} = -\sum_{k \in \{0,1\}} \big((1-\epsilon)\,\mathbb{1}[k=y] + \tfrac{\epsilon}{2}\big) \log \text{softmax}(\mathbf{z})_k $$

and the decision threshold $\delta = \arg\max_t \text{BalAcc}_{\text{dev}}(t)$. For several citations,
$v = \max\big(v(c, \text{concat}(C)), \max_{p \in C} v(c, p)\big)$.

## 10. Datasets

*(Owner: Bhoomi)* Sources, licences and download commands: [data/README.md](../data/README.md).

| Dataset | Content | Used for |
|---|---|---|
| CSAbstruct | CS abstracts, sentence roles (5 labels), official train/dev/test | M1 |
| SciTLDR-A / AIC / FullText | CS papers (OpenReview) with author and peer-review TLDRs; source sentences with oracle labels | M3 TLDR SFT; M2 and M4 offline proxies; end-to-end text |
| QASPER v0.3 | NLP papers, questions, answers, evidence paragraphs | M2 full, role prior, M3 QA SFT |
| SciFact | scientific claims with SUPPORT / CONTRADICT evidence in abstracts | M4 full |
| LimGen | limitations of papers | not obtained (unreachable) |

Statistics below are computed by `scripts/dataset_stats.py` with the same loaders the models use, after leakage
exclusion (`results/leakage_report.json` lists what was removed).

<!-- RESULTS:data -->
**Datasets as loaded (after leakage exclusion)**

| Dataset | Statistic | Train | Dev | Test |
|---|---|---|---|---|
| CSAbstruct | abstracts | 1,642 | 289 | 226 |
| CSAbstruct | sentences | 11,175 | 1,984 | 1,349 |
| CSAbstruct | sentences per abstract | 6.81 | 6.87 | 5.97 |
| CSAbstruct | share background | 0.318 | 0.337 | 0.365 |
| CSAbstruct | share objective | 0.118 | 0.118 | 0.115 |
| CSAbstruct | share method | 0.319 | 0.307 | 0.312 |
| CSAbstruct | share result | 0.214 | 0.205 | 0.162 |
| CSAbstruct | share other | 0.0309 | 0.0328 | 0.0452 |
| SciTLDR-A | papers | 1,992 | 619 | 618 |
| SciTLDR-A | TLDRs per paper | 1 | 2.35 | 3.18 |
| SciTLDR-A | words per TLDR | 21 | 23.9 | 22.4 |
| SciTLDR-AIC | proxy queries | 1,982 | 615 | 618 |
| SciTLDR-AIC | candidate sentences per query | 40.1 | 39.2 | 40.2 |
| QASPER | papers with evidence questions | 822 | 276 | 408 |
| QASPER | questions with paragraph evidence | 2,097 | 888 | 1,309 |
| QASPER | candidate paragraphs per question | 53.8 | 46.1 | 47.2 |
| QASPER | share with multi-paragraph evidence | 0.326 | 0.453 | 0.579 |
| SciFact | claim-evidence pairs | 1,129 | 128 | 450 |
| SciFact | share supported | 0.498 | 0.422 | 0.48 |
<!-- /RESULTS:data -->

## 11. Preprocessing

*(Owner: Bhoomi)*

* **PDF parsing.** PyMuPDF text blocks with font statistics: the dominant size is body text; short larger or bold
  lines without final punctuation (or numbered like "3.1 Results") are headings; blocks repeated at page edges on at
  least half the pages are running headers/footers; page numbers and small-type fragments are dropped; text after
  "References" is dropped. Blocks that end mid-sentence are merged across columns and pages, fragments shorter than
  40 characters join their neighbour, and paragraphs over 220 words are split at sentence boundaries. Ids `P1..Pn`
  follow reading order. When a GROBID server is configured, its TEI output is used instead.
* **Text.** NFKC normalisation, de-hyphenation across line breaks, a rule-based sentence splitter that respects
  scientific abbreviations (e.g., et al., Fig., Eq.), and a word tokenizer that keeps numbers like `93.5%` intact.
* **Vocabulary (tiny).** Built from training text only, min frequency 2, capped at 20-30k types; ids 0-3 are
  `[PAD] [UNK] [CLS] [SEP]`.
* **Leakage.** Papers keyed by id and normalised title (abstract/claim text where no id exists) across all datasets;
  duplicates are removed from train/dev, never from test (Section 15).
* **Synthetic errors (M4).** From each training TLDR: number change, entity swap with names harvested from *other
  training* papers, negation insertion, comparative flip, and pairing with another paper's TLDR.

## 12. Implementation

Python package `papertrace` (`src/` layout) with one sub-package per model plus `parsing`, `pipeline`, `api`;
PyTorch for all models, Hugging Face Transformers/PEFT/bitsandbytes for full mode, scikit-learn and rank-bm25 for
baselines, FastAPI and Streamlit for serving. Configuration is YAML with inheritance (`_base`) and command-line
overrides. 100+ unit and integration tests run offline on CPU ([TESTING.md](TESTING.md)); CI runs ruff and pytest.

### 12.1 Demo application *(Owner: Sneha)*

The demo runs the real pipeline with the trained checkpoints in `checkpoints/`. It never shows stored or hard-coded
outputs. It has two front ends over one orchestrator:

* **FastAPI** (`src/papertrace/api/main.py`): `POST /papers` uploads a PDF and returns paragraphs with role
  distributions (413 above the size limit, 415 for a non-PDF, 422 when nothing can be parsed). `POST /card` takes
  a paper id and component choices and returns a card. `POST /ask` returns a cited, verified answer to a question.
  `GET /health` reports which components can be loaded. A missing checkpoint gives 503 with the command that
  creates it.
* **Streamlit** (`app/streamlit_app.py`): upload a PDF or pick the bundled sample. The page shows the TLDR and the
  card. Each claim has a badge (verified, rewritten, unverified), the verifier score and its paragraph ids. An
  *Evidence* button highlights the cited paragraphs in the paper text, and each paragraph is tinted by its M1 role.
  Withheld claims are listed in grey under "Could not verify". Sidebar toggles switch the generator (fine-tuned,
  zero-shot, extractive baseline, auto), the retriever (M2 or BM25), the role prior and the verifier (M4, lexical
  or off). These are the same switches as the API and `configs/pipeline.yaml`. An *Evaluation* tab renders the
  tables and figures in `results/`. If no generative backend is configured, the extractive baseline runs and the
  page says so. Setting `PAPERTRACE_API_URL` makes the app call the API instead of loading models itself.

How to run it, including with Ollama or the LoRA adapter, is in [DEMO.md](DEMO.md).

## 13. Training and validation

*(Chapter owner: Srinidhi. Written in a following commit.)*

## 14. Experimental setup

*(Chapter owner: Srinidhi. Written in a following commit.)*

## 15. Baselines

*(Owner: Sneha)*

| Component | Baselines | Why |
|---|---|---|
| M1 | majority class; TF-IDF (1-2 grams) + logistic regression per sentence; tiny M1 without the context BiLSTM | floor; strong lexical model without context; isolates the effect of context |
| M2 | BM25 (Okapi); TF-IDF cosine; untuned (randomly initialised) encoder with the same vocabulary | lexical retrieval is strong on short in-paper candidate sets; the untuned encoder shows what training adds |
| M3 | lead-1 sentence; extractive via M2 (top M2 sentence for the TLDR query) | standard extractive references for SciTLDR |
| M4 | lexical overlap (fraction of claim content words in the evidence) with a dev-calibrated threshold; TF-IDF pair features (product, absolute difference, cosine, overlap, unmatched numbers, negation mismatch) + logistic regression; MiniCheck and MNLI-only DeBERTa-v3 (full, planned) | lexical signals catch unrelated evidence but not negation or swapped names; MNLI-only tests the SciFact domain-transfer claim |

## 16. Results (executed runs only)

*(Chapter owner: Srinidhi. Written in a following commit.)*

### 16.1 M1 rhetorical roles, CSAbstruct test

*(Chapter owner: Srinidhi. Written in a following commit.)*

### 16.2 M2 evidence retrieval, SciTLDR proxy test

*(Chapter owner: Srinidhi. Written in a following commit.)*

### 16.3 M4 verification, SciTLDR synthetic-error proxy test

*(Chapter owner: Srinidhi. Written in a following commit.)*

### 16.4 M3 extractive baselines, SciTLDR-A test

*(Chapter owner: Srinidhi. Written in a following commit.)*

### 16.5 End-to-end smoke run

*(Chapter owner: Srinidhi. Written in a following commit.)*

### 16.6 M2 tiny on QASPER test (cross-dataset)

*(Chapter owner: Srinidhi. Written in a following commit.)*

## 17. Ablations

*(Chapter owner: Srinidhi. Written in a following commit.)*

## 18. Error analysis

*(Chapter owner: Srinidhi. Written in a following commit.)*

## 19. Limitations

*(Owner: Bhoomi)*

* **No GPU results.** M1-M4 full models, M3 fine-tuning and every end-to-end hypothesis test are planned only. The
  tiny models are much weaker than pretrained encoders and their numbers must not be read as estimates of the full
  system.
* **Proxy tasks.** M2 and M4 tiny are evaluated on SciTLDR-derived proxies (TLDR→oracle sentence; TLDR vs abstract
  with synthetic errors). Synthetic perturbations are easier and more regular than real generation errors; claims
  produced by an LLM can be unsupported in subtler ways (over-generalisation, merged facts).
* **Role transfer.** M1 is trained on abstract sentences and applied to full-paper paragraphs; the distribution shift
  is not measured until the planned annotated set exists.
* **Verifier as gatekeeper.** A false negative hides a correct claim; a false positive shows an unsupported one with
  a "verified" badge. The threshold trades the two on dev data that differs from real generated claims.
* **PDF parsing.** Heuristic layout analysis fails on unusual templates, tables, equations and scanned PDFs; GROBID
  is optional. Figures and tables are not read.
* **Data obtained.** LimGen, Hugging Face Hub weights and arXiv were not reachable in the build environment
  (`data/raw/download_report.json`, [DECISIONS.md](DECISIONS.md)); stated limitations are generated without LimGen
  supervision for now.
* **Scope.** English CS papers only; one paper at a time; no cross-paper synthesis.

## 20. Future scope

*(Owner: Sneha)*

1. Run the planned GPU table (notebook `notebooks/colab_full_training.ipynb`), then E0/E1/E2 on the 32-paper set
   annotated by the four members (8 each, double-annotated subset for Cohen's kappa).
2. Train M4 on real rejected generations (hard negatives from M3 itself) instead of synthetic edits only.
3. Atomic-claim decomposition before verification (FActScore-style) for long claims.
4. Table and figure understanding, and equations, in the parser.
5. Calibrated per-field thresholds and an uncertainty display instead of a binary badge.
6. User study on whether verified cards change reading accuracy and trust.

## 21. Conclusion

PaperTrace implements a verify-before-display explanation system for CS papers in which a generative model writes
every sentence and three supporting models decide what it reads and what may be shown. The full code, tests, data
pipeline with a leakage audit, demo, and scripted GPU experiments are in place; the CPU experiments in Section 16 check
that each component trains and is measured correctly. Whether the design improves faithfulness (H1-H4) is decided by
the planned GPU runs and human evaluation, not by this report.

## 22. References

1. Cachola, I., Lo, K., Cohan, A., Weld, D. S. TLDR: Extreme Summarization of Scientific Documents. Findings of EMNLP 2020. (SciTLDR)
2. Dasigi, P., Lo, K., Beltagy, I., Cohan, A., Smith, N. A., Gardner, M. A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers. NAACL 2021. (QASPER)
3. Wadden, D., et al. Fact or Fiction: Verifying Scientific Claims. EMNLP 2020. (SciFact)
4. Cohan, A., Beltagy, I., King, D., Dalvi, B., Weld, D. S. Pretrained Language Models for Sequential Sentence Classification. EMNLP 2019. (CSAbstruct)
5. Beltagy, I., Lo, K., Cohan, A. SciBERT: A Pretrained Language Model for Scientific Text. EMNLP 2019.
6. Karpukhin, V., et al. Dense Passage Retrieval for Open-Domain Question Answering. EMNLP 2020. (DPR)
7. Gao, T., Yen, H., Yu, J., Chen, D. Enabling Large Language Models to Generate Text with Citations. EMNLP 2023. (ALCE)
8. Min, S., et al. FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation. EMNLP 2023.
9. Tang, L., Laban, P., Durrett, G. MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents. EMNLP 2024.
10. Asai, A., et al. OpenScholar: Synthesizing Scientific Literature with Retrieval-augmented LMs. arXiv:2411.14199.
11. Xu, et al. LimitGen. ACL 2025. *(full author list and title: to verify)*
12. Faizullah, A. R. B. M., et al. LimGen: Probing the LLMs for Generating Suggestive Limitations of Research Papers. arXiv:2403.15529.
13. August, T., et al. Paper Plain: Making Medical Research Papers Approachable to Healthcare Consumers with Natural Language Processing. ACM TOCHI 2023.
14. Head, A., et al. Augmenting Scientific Papers with Just-in-Time, Position-Sensitive Definitions of Terms and Symbols. CHI 2021. (ScholarPhi)
15. Qwen Team. Qwen3 Technical Report. arXiv:2505.09388.
16. Hu, E. J., et al. LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685.
17. Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. QLoRA: Efficient Finetuning of Quantized LLMs. arXiv:2305.14314.
18. He, P., Gao, J., Chen, W. DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing. arXiv:2111.09543.

Author lists marked "et al." are abbreviated; exact author lists and titles beyond the venue/arXiv id given by the
team should be checked against the papers before submission (to verify).
