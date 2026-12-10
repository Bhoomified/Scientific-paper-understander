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

`pipeline/orchestrator.py` is the only module that wires models together; the FastAPI service calls it (the web app
talks only to the API), and each component is selected by `configs/pipeline.yaml`.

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

$$ \mathbf{e}_x = \frac{\text{MeanPool}(\text{Enc}(x))}{\lVert \text{MeanPool}(\text{Enc}(x)) \rVert_2}, \qquad
s(q,p) = \frac{\mathbf{e}_q^\top \mathbf{e}_p}{\tau} + \lambda \log \sum_{r} P(r \mid f(q))\, q_p(r) $$

with $\tau = 0.05$, $q_p$ the M1 distribution of passage $p$, and $P(r \mid f)$ estimated from M1 predictions on
gold evidence with add-one smoothing. Training uses InfoNCE over in-batch negatives plus one BM25 hard negative
$p_i^-$ per query:

$$ \mathcal{L}_{M2} = -\frac{1}{B}\sum_{i=1}^{B} \log
\frac{\exp(\mathbf{e}_{q_i}^\top \mathbf{e}_{p_i^+}/\tau)}
{\sum_{j=1}^{B} \exp(\mathbf{e}_{q_i}^\top \mathbf{e}_{p_j^+}/\tau) + \sum_{j=1}^{B} \exp(\mathbf{e}_{q_i}^\top \mathbf{e}_{p_j^-}/\tau)} $$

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
baselines, FastAPI for serving and a React + TypeScript web app as the interface. Configuration is YAML with inheritance (`_base`) and command-line
overrides. 100+ unit and integration tests run offline on CPU ([TESTING.md](TESTING.md)); CI runs ruff and pytest.

### 12.1 Demo application *(Owner: Sneha)*

The demo runs the real pipeline with the trained checkpoints in `checkpoints/`. It never shows stored or hard-coded
outputs. It has one service over the orchestrator and one web interface over the service:

* **FastAPI** (`src/papertrace/api/main.py`): `POST /papers` uploads a PDF and returns paragraphs with role
  distributions (413 above the size limit, 415 for a non-PDF, 422 when nothing can be parsed). `POST /card` takes
  a paper id and component choices and returns a card. `POST /ask` returns a cited, verified answer to a question.
  `GET /health` reports which components can be loaded. A missing checkpoint gives 503 with the command that
  creates it.
* **Web app** (`web/`, React + Vite + TypeScript, served by FastAPI): upload a PDF, enter an arXiv id or pick a
  CC BY sample paper. The workspace shows the explanation on the left and the PDF on the right. Each claim has a
  badge (Verified, Rewritten, Could not verify, Not checked), the verifier score on hover and citation chips;
  clicking a chip highlights the cited paragraph in the PDF, coloured by its M1 role. Withheld claims are
  collected in a "Could not verify" panel. The Settings drawer switches the generator (extractive baseline, an
  Ollama model, the fine-tuned adapter when present), the retriever (M2 or BM25), the role prior and the verifier
  (M4, lexical or off); these are the same switches as the API and `configs/pipeline.yaml`, and options that
  cannot be loaded are greyed out with the reason. An Evaluation page renders the tables in `results/` through
  `GET /results`, and Export downloads the explanation as Markdown or as JSON with the cited paragraphs. If no
  generative backend is configured, the extractive baseline runs and the page says so. Section 12.2 describes the
  explanation levels and reader profiles.

How to run it, including with Ollama or the LoRA adapter, is in [DEMO.md](DEMO.md).

### 12.2 Explanation levels and reader profiles *(Owner: Vaishnavi)*

The card answers "what does the paper claim?". Readers asked us for more: a short overview, a slower walk-through
in plain language, and pictures. Version 2 adds three **explanation levels**, all written by M3 from evidence that
M2 retrieves with M1's role prior, and all checked by M4:

* **Quick summary**: TLDR, five key points, up to four key numbers (`{value, meaning, cites}`) and one sentence on
  who should read the paper.
* **Deep explanation**: six sections (problem, idea, method, experiments, results, limitations), each with plain
  statements that cite paragraphs, an optional analogy `{text, maps_to}` and a sentence on why it matters, plus a
  glossary of terms whose definitions cite paragraphs.
* **Visual**: structured data only, never drawing code. Method steps `{id, label, detail, cites, next}` become a
  flowchart; numeric results `{metric, method, dataset, value, cites}` become a grouped bar chart; up to 12 concept
  nodes with `uses / improves / compares with` edges become a concept map. The paper map (paragraphs coloured by
  M1 role) and the claim-trust counts come from the pipeline, not from M3.

Each level is a separate prompt (`generation/levels.py`) with its own pydantic schema. Decoding reuses the card's
strict parse, repair and single regeneration. Every factual item (statements, key points, key numbers, glossary
definitions, method steps and concept edges) goes through the same verify, rewrite-once and withhold loop as a
card claim. Two further rules are enforced in code (`pipeline/levels.py`):

1. A number is shown only if its string occurs in a paragraph it cites (`68.4` does not match `168.4` or `6.84`).
   Values that fail are dropped from key numbers and from the results chart; if none pass, the chart says "No
   numeric results could be verified".
2. An analogy is not from the paper, so it is never marked verified. It is shown in a separate box labelled
   "Teaching aid, not from the paper", and only if its `maps_to` concept names a statement of the same section that
   the verifier accepted (at least 60% of the concept's content words). With the verifier off, analogies are hidden.

The extractive baseline can produce only the quick summary (it copies sentences); the deep and visual levels need
a generative backend. Without one, the app shows how to install Ollama and run `ollama pull qwen3:4b` instead of
any text. Results are cached per paper hash, level, profile and components, so switching levels is instant after
the first run.

A **reader profile** has a level (beginner, undergraduate, researcher), the topics the reader already knows (for
example CNNs, RNN/LSTM, Transformers, RAG, LoRA) plus free text, and a preferred style (more analogies, more
technical detail, more visuals). It is stored in the browser and sent with each request. The prompt turns it into
instructions: vocabulary for the level, no definitions for known topics, definitions for unknown ones the paper
relies on, and analogies built on what the reader knows. The default preset, "Our course", describes our own
background: undergraduate CS (AI) students who know Python, CNNs, RNN/LSTM, embeddings, Transformer basics, RAG and
fine-tuning.

**Status.** The levels and profiles are implemented and tested with stub generators (schema validation, the number
check, the `maps_to` rule, cache keys and every endpoint), and the quick summary runs with the extractive baseline
on real papers. They have **not been user-tested**, and the deep and visual levels have not been run with a real
language model in this repository's build environment, which had none. We make no claim that they improve
understanding; measuring that (items 6 and 7 of Section 20) is future work.

## 13. Training and validation

All models use AdamW, linear warmup (10% of steps, 3% for M3) then linear decay (cosine for M3), gradient clipping
at 1.0, and early stopping on a dev metric: macro-F1 (M1, patience 2), MRR (M2, patience 2), AUROC (M4, patience 3).
The best dev checkpoint is restored before testing; test sets are evaluated once per seed. Training and validation
loss curves are saved per run in `results/curves/`.

<!-- RESULTS:stats -->
**Model size and cost** (CPU, 4 cores; mean ± std over seeds)

| Model | Parameters | Train time (s) | Inference ms / item | Item |
|---|---|---|---|---|
| M1 tiny_no_context | 1,441,541 | 79 ± 10 | 0.272 | sentence |
| M1 tiny_context | 2,495,493 | 95 ± 36 | 0.313 | sentence |
| M2 tiny bi-encoder | 3,062,016 | 170 ± 140 | 0.569 | candidate sentence (incl. query encoding) |
| M4 tiny cross-encoder | 2,203,138 | 1003 ± 62 | 3.427 | claim-evidence pair |
<!-- /RESULTS:stats -->

![Training and validation loss, seed 0](../results/figures/loss_curves.png)

## 14. Experimental setup

*(Owner: Srinidhi)*

* Hardware: CPU only (4 cores); no GPU in the build session.
* Seeds 0, 1, 2 for every trained tiny model; mean ± sample standard deviation reported. Deterministic baselines
  are evaluated once per seed for uniform tables (their std is 0).
* Hyperparameters: `configs/m1_tiny.yaml`, `configs/m2_tiny.yaml`, `configs/m4_tiny.yaml` (tiny);
  `configs/*_full.yaml` (planned).
* Metrics: micro/macro/per-class F1 and confusion matrix (M1); Recall@1/3/5/10 and MRR (M2); balanced accuracy, F1 of
  the supported class, AUROC and accuracy per error type (M4); ROUGE-1/2/L F1 with max-over-references and
  mean-over-references (M3).
* Statistics (`papertrace.common.stats`): paired bootstrap CI (H2), Wilcoxon signed-rank (H1), McNemar (H3), Cohen's
  kappa for annotator agreement; each is unit-tested against hand-computed values.
* Tuning: λ for the role prior and every decision threshold are chosen on dev only.
* Reproduce: `make experiments-tiny` then `make figures`.

## 15. Baselines

*(Owner: Sneha)*

| Component | Baselines | Why |
|---|---|---|
| M1 | majority class; TF-IDF (1-2 grams) + logistic regression per sentence; tiny M1 without the context BiLSTM | floor; strong lexical model without context; isolates the effect of context |
| M2 | BM25 (Okapi); TF-IDF cosine; untuned (randomly initialised) encoder with the same vocabulary | lexical retrieval is strong on short in-paper candidate sets; the untuned encoder shows what training adds |
| M3 | lead-1 sentence; extractive via M2 (top M2 sentence for the TLDR query) | standard extractive references for SciTLDR |
| M4 | lexical overlap (fraction of claim content words in the evidence) with a dev-calibrated threshold; TF-IDF pair features (product, absolute difference, cosine, overlap, unmatched numbers, negation mismatch) + logistic regression; MiniCheck and MNLI-only DeBERTa-v3 (full, planned) | lexical signals catch unrelated evidence but not negation or swapped names; MNLI-only tests the SciFact domain-transfer claim |

## 16. Results (executed runs only)

*(Owner: Srinidhi)* All tables in this chapter are generated by `scripts/make_figures.py` from `results/*.csv`
written by `scripts/run_experiments.py` in the build session. Tiny models are small, randomly initialised and trained
on CPU; their numbers say nothing about the full models and are not evidence for H1-H4.

### 16.1 M1 rhetorical roles, CSAbstruct test

<!-- RESULTS:m1 -->
**M1 on CSAbstruct test** (226 abstracts, 1349 sentences; mean ± std over 3 seeds)

| Model | Micro-F1 | Macro-F1 | F1 background | F1 objective | F1 method | F1 result | F1 other |
|---|---|---|---|---|---|---|---|
| Majority class | 0.312 ± 0.000 | 0.095 ± 0.000 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.48 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| TF-IDF + LR | 0.661 ± 0.000 | 0.599 ± 0.000 | 0.73 ± 0.00 | 0.43 ± 0.00 | 0.66 ± 0.00 | 0.66 ± 0.00 | 0.52 ± 0.00 |
| Tiny M1 (no context BiLSTM) | 0.650 ± 0.003 | 0.664 ± 0.007 | 0.72 ± 0.01 | 0.56 ± 0.00 | 0.61 ± 0.01 | 0.62 ± 0.01 | 0.81 ± 0.03 |
| Tiny M1 (with context BiLSTM) | 0.761 ± 0.016 | 0.750 ± 0.013 | 0.86 ± 0.01 | 0.57 ± 0.01 | 0.72 ± 0.04 | 0.75 ± 0.03 | 0.86 ± 0.01 |
<!-- /RESULTS:m1 -->

**Reading.** Both tiny M1 variants beat TF-IDF + LR on macro-F1. Adding the context BiLSTM gives the largest gain
of any change we tested (Section 17), most of it on *background*, *method* and *result*. *Objective* stays the
hardest class for every model: it is the second-rarest label, and its sentences share cue phrases with *method*
sentences (Section 18). This supports the design choice "context helps" on CSAbstruct. Whether it transfers to
full-paper paragraphs is untested.

![M1 macro-F1](../results/figures/m1_macro_f1.png)
![M1 confusion matrix](../results/figures/m1_confusion.png)

### 16.2 M2 evidence retrieval, SciTLDR proxy test

Query = gold TLDR; positive = an oracle source sentence of the same paper; candidates = all sentences of that paper.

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

**Reading.** On this proxy the tiny bi-encoder does **not** beat the lexical baselines: TF-IDF and BM25 lead on
every metric. Training does help relative to the same encoder untrained. Adding the role prior raises MRR by a
small amount on average. The paired bootstrap CI excludes zero for one seed only, and Recall@10 does not change
(Section 17). This proxy cannot test H2 well: every query is a TLDR (one field), and candidates come from the
abstract, introduction and conclusion, where role variation is limited. H2 is tested on QASPER (Section 16.6 for
the tiny models, and the planned full run).

![M2 MRR](../results/figures/m2_mrr.png)

### 16.3 M4 verification, SciTLDR synthetic-error proxy test

Claim = gold TLDR or a perturbed / foreign TLDR; evidence = the paper's abstract.

<!-- RESULTS:m4 -->
**M4 proxy on SciTLDR-A test synthetic errors** (2515 pairs; comparative: 106, entity: 189, negation: 338, none: 1236, number: 28, unrelated: 618; mean ± std over 3 seeds; thresholds calibrated on dev)

| Model | Balanced acc. | F1 (supported) | AUROC | Acc. supported | Acc. number | Acc. entity | Acc. negation | Acc. comparative | Acc. unrelated |
|---|---|---|---|---|---|---|---|---|---|
| Lexical overlap | 0.682 ± 0.002 | 0.737 ± 0.004 | 0.668 ± 0.001 | 0.92 ± 0.02 | 0.02 ± 0.02 | 0.02 ± 0.00 | 0.04 ± 0.01 | 0.06 ± 0.02 | 0.89 ± 0.03 |
| TF-IDF pair features + LR | 0.771 ± 0.001 | 0.786 ± 0.004 | 0.822 ± 0.001 | 0.86 ± 0.03 | 0.45 ± 0.05 | 0.11 ± 0.03 | 0.73 ± 0.02 | 0.21 ± 0.03 | 0.92 ± 0.03 |
| Tiny M4 cross-encoder | 0.820 ± 0.004 | 0.828 ± 0.002 | 0.875 ± 0.002 | 0.89 ± 0.01 | 0.18 ± 0.04 | 0.10 ± 0.02 | 0.96 ± 0.04 | 0.65 ± 0.02 | 0.88 ± 0.02 |

McNemar, tiny cross-encoder vs TF-IDF pair LR on test (b = only TF-IDF correct, c = only M4 correct): seed 0: b=147, c=268, p=3.8e-09; seed 1: b=134, c=271, p=1.4e-11; seed 2: b=143, c=259, p=9.7e-09.
<!-- /RESULTS:m4 -->

**Reading.** The tiny cross-encoder has the best balanced accuracy and AUROC, and McNemar's test against TF-IDF
pair LR is significant for every seed. Accuracy per error type differs sharply:

* Lexical overlap catches almost only unrelated evidence.
* The cross-encoder catches negations and most comparative flips.
* Every model fails on swapped entity names, and number changes are rare in this data (count in the caption) and
  poorly detected.

These are synthetic errors on a proxy task, so they show what the training signal teaches, not how the verifier
does on real generated claims (H3, planned).

![M4 balanced accuracy](../results/figures/m4_balanced_accuracy.png)
![M4 accuracy per error type](../results/figures/m4_per_type.png)

### 16.4 M3 extractive baselines, SciTLDR-A test

<!-- RESULTS:m3 -->
**M3 baselines on SciTLDR-A test** (618 papers; ROUGE F1 × 100, best-matching reference (max) and averaged over references (mean))

| Model | R-1 max | R-2 max | R-L max | R-1 mean | R-2 mean | R-L mean |
|---|---|---|---|---|---|---|
| Lead-1 sentence | 31.29 | 12.33 | 24.98 | 22.50 | 5.94 | 17.22 |
| Extractive via M2 | 30.41 | 9.33 | 23.04 | 22.07 | 4.43 | 16.39 |
<!-- /RESULTS:m3 -->

**Reading.** Lead-1 scores higher than our extractive-via-M2 baseline on every ROUGE variant. The M2 query for
the TLDR field is a fixed generic description of a paper's contribution, and the tiny M2 often ranks background
sentences first (Section 18). These baselines set the floor that the fine-tuned M3 must beat on the TLDR task.

### 16.5 End-to-end smoke run

arXiv was unreachable from the build environment, so the three PDFs were rendered with PyMuPDF from SciTLDR-FullText
test papers (`experiments/e2e_smoke.py`). Generator: extractive baseline; retriever: tiny M2 + role prior; verifier:
tiny M4.

<!-- RESULTS:e2e -->
**End-to-end smoke run** (arXiv unreachable from this environment; synthetic PDFs used; generator: extractive baseline (copies top M2 sentence per field); retriever: dense+prior; verifier: m4; CPU)

| Paper | Paragraphs | Claims shown | Withheld | TLDR verified | Parse ms | Roles ms | Retrieve ms | Generate ms | Verify ms | Total ms |
|---|---|---|---|---|---|---|---|---|---|---|
| SJ1Xmf-Rb | 31 | 6 | 0 | True | 35 | 55 | 28 | 58 | 41 | 218 |
| S1xzyhR9Y7 | 31 | 6 | 0 | True | 25 | 45 | 29 | 48 | 41 | 188 |
| HJDUjKeA- | 37 | 5 | 1 | True | 26 | 70 | 38 | 54 | 53 | 241 |
<!-- /RESULTS:e2e -->

**Reading.** The whole pipeline runs on CPU in a fraction of a second per paper with tiny models. Most claims
from the extractive generator pass M4. That is expected: they are copied from the cited paragraph, so the check is
nearly trivial and shows plumbing, not faithfulness. Real latency with Qwen3-4B on a GPU is planned.

### 16.6 M2 tiny on QASPER test (cross-dataset)

The seed-0 tiny checkpoints are evaluated on full-paper QASPER
evidence retrieval (`experiments/m2_qasper_eval.py`, the same script planned for the full models). The encoders never saw QASPER
text; only the role-prior table uses M1 predictions on QASPER *training* papers.

<!-- RESULTS:qasper -->
**M2 tiny on QASPER test** (1309 questions with paragraph evidence; seed-0 M1 and M2 tiny checkpoints, trained on CSAbstruct and SciTLDR only; λ tuned on SciTLDR dev)

| Model | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|---|
| BM25 | 0.174 | 0.350 | 0.464 | 0.625 | 0.449 |
| Tiny M2 bi-encoder | 0.074 | 0.180 | 0.261 | 0.412 | 0.284 |
| Tiny M2 + role prior (M1) | 0.079 | 0.182 | 0.265 | 0.416 | 0.289 |

Paired bootstrap 95% CI of the per-question Recall@10 difference (role prior − plain, λ = 2): +0.0042 [-0.0005, +0.0090]; share of resamples with no gain: 0.043.
<!-- /RESULTS:qasper -->

**Reading.** On full papers the tiny dense retriever falls far behind BM25, so a word-level encoder trained on
SciTLDR sentences does not transfer to QASPER questions. The role prior adds a small Recall@10 gain whose 95% CI
just includes zero. This is a weak, single-seed signal in the direction of H2 for tiny models only. H2 itself is
tested with the full models (planned).

## 17. Ablations

*(Owner: Srinidhi)*

**Executed (tiny, CPU):**

| Ablation | Where | Table |
|---|---|---|
| context BiLSTM removed (M1) | CSAbstruct test | 16.1, row `tiny_no_context` vs `tiny_context` |
| role prior λ = 0 vs tuned λ (M2) | SciTLDR proxy | 16.2, rows `tiny_biencoder` vs `tiny_biencoder+role_prior`; paired bootstrap below |
| training removed (untuned encoder, M2) | SciTLDR proxy | 16.2, row `untuned_encoder` |
| learned vs lexical verifier (M4) | synthetic errors | 16.3; McNemar below |

<!-- RESULTS:ablation -->
**Executed ablations** (difference in the test metric, paired by seed; mean ± std over seeds)

| Model | Change | Metric | Δ (with − without) | Seeds |
|---|---|---|---|---|
| M1 | context BiLSTM added | macro_f1 | +0.0868 ± 0.0201 | 3 |
| M2 | training (vs untuned encoder) | mrr | +0.0255 ± 0.0057 | 3 |
| M2 | role prior added | mrr | +0.0048 ± 0.0036 | 3 |
| M2 | role prior added | recall@10 | +0.0000 ± 0.0032 | 3 |
| M4 | learned cross-encoder (vs lexical overlap) | balanced_accuracy | +0.1378 ± 0.0031 | 3 |
| M4 | learned cross-encoder (vs TF-IDF pair LR) | balanced_accuracy | +0.0492 ± 0.0037 | 3 |
<!-- /RESULTS:ablation -->

![Role-prior weight on dev](../results/figures/m2_lambda_dev.png)

**Planned (not yet run; need a GPU and the annotated set):**

All conditions are defined in `experiments/e2e_eval.py` and use the same switches as the API and UI. Each runs
on the annotated test PDFs with
`python experiments/e2e_eval.py cards --pdf-dir data/annotated/pdfs --condition <ID> --config configs/pipeline_full.yaml`.
They are then scored together with
`python experiments/e2e_eval.py score --sheets "results/e2e_eval/*/annotations_*.csv" --compare E2:E1 E1:E0 E2:A1 ...`.

| ID | Condition | Generator | Retriever | Role prior | Verifier | Tests |
|---|---|---|---|---|---|---|
| E0 | plain cited RAG | zero-shot | BM25 | no | off | baseline |
| E1 | our retrieval + verification | zero-shot | M2 | yes | M4 | E1 vs E0 |
| E2 | full PaperTrace | fine-tuned | M2 | yes | M4 | H1 (E2 vs E1) |
| A1 | no verification | fine-tuned | M2 | yes | off | H4 |
| A2 | no rewrite | fine-tuned | M2 | yes | M4, no rewrite | value of the rewrite step |
| A3 | no role prior | fine-tuned | M2 | no | M4 | H2 end to end |
| A4 | lexical retrieval | fine-tuned | BM25 | no | M4 | value of M2 |
| A5 | lexical verifier | fine-tuned | M2 | yes | lexical | value of M4 |
| A6 | extractive generator | extractive | M2 | yes | M4 | generative vs extractive |

H4 holds if A1 shows the largest drop in supported-claim rate from E2 among A1 to A5. H2 at the retrieval level
is tested on QASPER with `experiments/m2_qasper_eval.py`, and H3 with `experiments/m4_compare.py` (README, planned table).

## 18. Error analysis

*(Owner: Srinidhi)*

Each trained tiny model's experiment script saves a random sample of 30 test errors from the seed-0 model to
`results/errors/` (seeded shuffle). The extractive M3 baseline saves 30 predictions. We read all of them. The counts
below are our manual categories over those files, not model outputs.

**M1 (30 misclassified CSAbstruct test sentences, `m1_errors.jsonl`).**

* 19 of 30 have gold label *method*: 8 predicted *objective*, 7 *result*, 4 *background*. The confusion matrix
  shows the same pattern, with method→result and method→objective as its two largest off-diagonal cells.
* Method→objective errors are sentences that open with objective cues but describe the approach ("In this paper,
  we use a recurrent network to generate ...", "To address this problem, we propose a novel convolutional neural
  network variant ..."). The cue phrase wins over the content.
* Method→result errors contain result-style verbs ("We show that, by using such techniques, inpainting reduces to
  ...").
* 12 of 30 errors have a top-class probability below 0.5, so the model was unsure in many of its mistakes.
* Only 3 of 30 are the first sentence of an abstract. Most errors are in the middle, where the background →
  objective → method → result order gives the context BiLSTM the least help.
* About 5 of 30 look like data problems rather than model errors:
  * sentence-splitting fragments ("only yield very small improvements or even a decrease in accuracy.", gold
    *method*; "3: An efficient approach ...", gold *background*);
  * debatable gold labels ("In this letter, we develop a gaussian process model for clustering.", gold
    *background*, predicted *objective*; "We employ data gathered from users ... (N = 200).", gold *result*).
* *Implication:* the context layer helps (Section 17), but the method class is still the bottleneck. The full
  SciBERT model should be checked on the same categories.

**M2 (30 test queries whose gold sentence was not ranked first, `m2_errors.jsonl`).**

* Rank of the gold sentence: 2 for 8 queries, 3–5 for 6, 6–10 for 9, beyond 10 for 7.
* **The top-1 sentence is another valid piece of evidence (about 10 of 30).** For example, for "Teacher-Student
  framework for efficient video classification using fewer frames", the top-1 sentence is "We propose to achieve
  this by using the idea of distillation ...", which supports the TLDR as well as the single oracle sentence does.
  The one-positive proxy therefore underestimates retrieval quality, which is a reason QASPER (several gold
  paragraphs) is the planned main evaluation.
* **Sentence fragmentation in the SciTLDR source (at least 4).** The oracle and the top-1 are halves of one
  sentence ("Inspired by prior work on Sliced-Wasserstein Autoencoders (SWAE) and" / "kernel smoothing we
  construct a new generative model ...").
* **Very short or abstractive TLDRs (about 6).** Queries such as "Variational inference is biased, let's debias
  it." or "Compact perception of dynamical process" share almost no words with the oracle sentence. The gold
  sentence then ranks far down (28 and 24 in those cases). A word-level encoder trained from scratch on a few
  thousand pairs cannot bridge that gap, which is consistent with the tiny model trailing BM25 and TF-IDF here.
* *Implication:* the tiny bi-encoder learns something (it beats the untuned encoder) but not enough to beat
  lexical baselines on this proxy. The planned BGE-small model starts from pretrained semantics.

**M4 (30 misclassified synthetic-error test pairs, `m4_errors.jsonl`).**

* *Entity swaps accepted (11 of 30, scores 0.61–0.90).* The swapped name is in the vocabulary but absent from the
  evidence (for example "LookAhead", "RedSync", "UBDI", "DenseNet"). The exact-match embedding marks that one
  token as unmatched, but one unmatched token among many matched ones barely changes the pooled [CLS]
  representation. This agrees with the low entity accuracy of every model in Table 16.3. Two of the 11 are
  artifacts of our generator: an all-caps common word ("REPRESENTATIONS", "POLICY") harvested as a "name".
  Filtering such names is a fix for `synthetic.py`.
* *Supported claims rejected (10 of 30, scores 0.07–0.22).* Nearly all are reviewer-style TLDRs ("Proposes using
  the k-DPP to select candidate points ...", "Suggests a method for creation of semantical adversary examples.",
  "Claims results of ...") that paraphrase the abstract with little word overlap. SciTLDR-A test contains such
  peer-review TLDRs, while our training positives came from author TLDRs. This is a train/test style shift.
* *Unrelated TLDRs accepted (5 of 30).* Generic statements ("We introduce a fast and easy-to-implement algorithm
  that is robust to dataset noise.") paired with an abstract on a related topic.
* *Comparative flips accepted (4 of 30).* Some flips create text that is still fluent and plausible, e.g.
  "fine-tuning pre-trained convolutional networks substantially underperforms training from scratch". Others
  produce odd wording ("higher bounding the rate") that a reader would reject, but the model scores it on topic.
* *Implication:* the verifier is strongest on negation and weakest on swapped names and numbers, which are exactly
  the errors most dangerous in a results card. The planned DeBERTa model and number/entity-aware features are
  the next step. Until then, a "verified" badge should not be read as a guarantee for named entities and numbers.

**M3 extractive baseline (30 sampled SciTLDR-A test predictions, `m3_extractive_samples.jsonl`).**

* 9 of 30 picked sentences state background or motivation ("Most recent gains in visual recognition have
  originated from ...").
* 11 describe a narrow method or setup detail ("As the first step, spatial-domain weights are pruned ...").
* 9 state the paper's contribution or main result, which is what a TLDR should do. One of these starts with a
  stray "." from sentence splitting.
* 1 is non-content ("Python source code will be open-sourced with the camera-ready paper.").
* This explains why the extractive baseline does not beat lead-1 on ROUGE: one fixed generic TLDR query does not
  separate contribution sentences from background. It is one reason the card is generated rather than extracted.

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
7. Evaluate the explanation levels and reader profiles: run the deep and visual levels with Qwen3-4B (zero-shot
   and fine-tuned), measure the supported-statement and withheld rates per level, and ask readers with different
   profiles to judge clarity and the usefulness of the analogies.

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
