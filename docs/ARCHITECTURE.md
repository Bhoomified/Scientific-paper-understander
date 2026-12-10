# PaperTrace architecture

PaperTrace turns a computer-science paper (PDF) into an explanation card whose every displayed claim cites
paragraph ids and has passed a verifier. Four trained models cooperate; only M3 writes text the reader sees.

| Model | Role | `tiny` (CPU, this PR) | `full` (GPU, planned) |
|---|---|---|---|
| M1 | rhetorical role per sentence → paragraph role distribution | embedding + BiLSTM + context BiLSTM | SciBERT + context BiLSTM |
| M2 | in-paper evidence retrieval per card field (+ role prior) | embedding + BiLSTM bi-encoder | BGE-small-en-v1.5 bi-encoder |
| M3 | writes the TLDR and cited claims (JSON) | extractive baseline only | Qwen3-4B + QLoRA |
| M4 | P(supported \| claim, cited evidence) | 2-layer Transformer cross-encoder | DeBERTa-v3-base cross-encoder |

## System architecture

```mermaid
flowchart LR
    PDF[PDF upload] --> P[Parser<br/>PyMuPDF / GROBID]
    P --> PARAS[(Paragraphs P1..Pn<br/>section, page, text)]
    PARAS --> M1[M1 role classifier]
    M1 --> ROLES[(role_probs per paragraph)]
    ROLES --> M2[M2 dense retriever<br/>+ role prior]
    PARAS --> M2
    M2 --> EV[(top-k evidence per field)]
    EV --> M3[M3 generator<br/>hf / openai_compat / extractive]
    M3 --> JSON[(claims + cites JSON)]
    JSON --> M4[M4 verifier]
    M4 -->|supported| SHOW[Card: shown with badge]
    M4 -->|1st fail| RW[Rewrite prompt with feedback] --> M3
    M4 -->|2nd fail| WH[Withheld: 'could not verify']
    SHOW --> UI[Web app / FastAPI]
    WH --> UI
```

## Data flow for one request

```mermaid
sequenceDiagram
    participant U as User (web app)
    participant O as orchestrator.explain
    participant R as M1 RolePredictor
    participant S as M2 Retriever
    participant G as M3 Generator
    participant V as M4 Verifier
    U->>O: PDF bytes + component choices
    O->>O: parse_document -> paragraphs
    O->>R: predict(paragraphs)
    R-->>O: paragraphs with role_probs
    loop tldr + six card fields
        O->>S: search(field query, paragraphs, field, k)
        S-->>O: ranked (paragraph id, score)
    end
    O->>G: generate(card prompt with paragraph ids)
    G-->>O: raw text
    O->>O: strict JSON -> repair -> (regenerate once)
    loop every claim
        O->>V: score(claim, cited paragraph texts)
        alt score >= threshold
            V-->>O: supported
        else first failure
            O->>G: generate(rewrite prompt + cited evidence)
            G-->>O: restated claim
            O->>V: score(restated claim)
            V-->>O: supported (rewritten) or withheld
        end
    end
    O-->>U: Card (fields, withheld, meta.latency_ms)
```

## Training workflow

```mermaid
flowchart TB
    D[scripts/download_data.py] --> L[scripts/check_leakage.py --write<br/>exclusion list for train/dev]
    L --> T1[M1: CSAbstruct<br/>weighted CE, early stop on dev macro-F1]
    L --> T2[M2: SciTLDR proxy / QASPER<br/>InfoNCE + BM25 hard negative]
    L --> T4[M4: synthetic errors / SciFact<br/>CE + label smoothing, dev-calibrated threshold]
    T1 --> PR[fit_prior: P(role / field) from M1 on gold evidence<br/>λ tuned on dev]
    T2 --> PR
    L --> B[data_builder: SciTLDR TLDR + QASPER QA (+ silver cards verified by M4)]
    T4 --> SV[build_silver.py: keep only fully verified cards]
    SV --> B
    B --> T3[M3: QLoRA Qwen3-4B, loss on target tokens only]
    T1 & PR & T3 & T4 --> E[run_experiments.py -> results/*.csv -> make_figures.py]
```

## Main interfaces

```mermaid
classDiagram
    class Paragraph {
      id: str
      section: str
      page: int
      text: str
      role_probs: dict
    }
    class Claim {
      text: str
      cites: list
      verified: bool
      score: float
      status: str
      field: str
    }
    class Card {
      tldr: str
      fields: dict
      withheld: list
      meta: dict
    }
    class RolePredictor {
      +predict(paragraphs) list~Paragraph~
    }
    class Retriever {
      +search(query, paragraphs, field, k) list
      +score_texts(query, texts, field, role_probs)
    }
    class Generator {
      <<abstract>>
      +generate(prompt) str
      supports_rewrite: bool
    }
    class HFGenerator
    class OpenAICompatGenerator
    class ExtractiveGenerator
    class Verifier {
      +score(claim, evidence_texts) float
      +is_supported(score) bool
      threshold: float
    }
    class LexicalOverlapVerifier
    class Components {
      retriever
      generator
      role_predictor
      verifier
    }
    Generator <|-- HFGenerator
    Generator <|-- OpenAICompatGenerator
    Generator <|-- ExtractiveGenerator
    ExtractiveGenerator --> Retriever
    Components --> RolePredictor
    Components --> Retriever
    Components --> Generator
    Components --> Verifier
    Components ..> LexicalOverlapVerifier : baseline
    Card *-- Claim
```

## Module boundaries

* `common/`: schema, config, metrics, statistics, text, vocabulary, leakage keys, I/O; no model code.
* Each model package (`roles/`, `retrieval/`, `generation/`, `verification/`) owns its dataset loader, model,
  training loop, baselines and inference wrapper, and depends only on `common/`. The exceptions are deliberate:
  `retrieval.fit_prior` uses M1's predictor, `generation.extractive` uses M2's `Retriever`, and
  `generation.data_builder` reuses the QASPER loader and BM25.
* `pipeline/orchestrator.py` is the only place that wires models together; `api/` calls it and the web app talks
  only to `api/`.
* Every component is selected by `configs/pipeline.yaml` and can be swapped for its baseline through
  `orchestrator.apply_choices` (the web app's Settings drawer and the API's `/explain` and `/card` options).
