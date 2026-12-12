# Running the demo

## One command (CPU laptop)

```bash
make setup
make demo
```

`make demo` (also available as `make app`) runs `scripts/demo_setup.py` and then serves the app:

1. downloads CSAbstruct and SciTLDR if `data/raw/` is missing them (`make data`);
2. trains the tiny M1, M2 and M4 checkpoints if `checkpoints/` is missing them (`make train-tiny`, a few minutes
   on a laptop; `make demo SUBSET=200` trains on a subset for a faster first start);
3. downloads the CC BY sample papers listed in `samples/manifest.json` (the QASPER paper is bundled);
4. runs `npm ci` in `web/` if needed and builds the web app (`make web-build`);
5. starts FastAPI on http://127.0.0.1:8000, which serves the API under `/api` and the built web app at `/`.

Node.js 20.19 or newer is needed for the web app. `PORT=8080 make demo` changes the port.

If checkpoints or data are still missing when the server starts, the app shows a setup screen with the exact
commands instead of failing.

For frontend development, run the API and the Vite dev server side by side:

```bash
make api
```

```bash
make web-dev
```

Vite serves http://localhost:5173 and forwards `/api` to the API on port 8000.

## Deep and visual explanations need a language model

The quick summary works with the **extractive baseline**, which copies sentences from the paper and cites them.
Deep explanations, analogies and visual specifications need a generative model. Without one, those two levels
show a setup panel instead of text. To run Qwen3-4B locally with [Ollama](https://ollama.com):

```bash
ollama pull qwen3:4b
```

```bash
ollama serve
```

Then open **Settings → Generator** and choose `qwen3:4b`; the list is read live from the Ollama server
(`GET /api/ollama/models`). If Ollama runs elsewhere, start the app with
`PAPERTRACE_OLLAMA_URL=http://host:11434 make demo`.

Qwen3 may emit a `<think>...</think>` block; the decoder strips it. To ask Ollama to skip reasoning, set
`generator.variants.zero_shot.openai_compat.extra_body` to `{"think": false}` in `configs/pipeline.yaml`.

## Using the fine-tuned M3 (LoRA adapter)

Train it with `notebooks/colab_full_training.ipynb` and copy `checkpoints/m3_qlora/adapter` into the repository.
"Fine-tuned Qwen3-4B (LoRA)" then becomes selectable in Settings; it loads `Qwen/Qwen3-4B` in 4-bit with the
adapter and needs a CUDA GPU with bitsandbytes. Without a GPU, merge the adapter, serve it as an Ollama model and
choose that model under Generator.

## Five-minute demo script

1. **Upload (30 s).** On the landing page, drop a PDF, type an arXiv id such as `2105.03011`, or press one of the
   sample papers. The stepper shows Parse → Roles → Retrieve → Generate → Verify as each stage finishes.
2. **Quick summary (60 s).** Show the TLDR, the key points and the key numbers. Point at the badges: *Verified*,
   *Rewritten* (accepted after one rewrite) and the collapsed **Could not verify** panel. Hover a badge to show
   the verifier score. Mention that with the extractive baseline every sentence is copied from the paper.
3. **Deep explanation with analogies (60 s, needs Ollama).** Switch the level. Each section (problem, idea,
   method, experiments, results, limitations) lists verified statements; analogies sit in a separate box
   labelled "Teaching aid, not from the paper" and name the verified statement they explain. Open **Profile**,
   switch from "Our course" to "Beginner", and show that the wording and the glossary change.
4. **Visual (45 s, needs Ollama for the diagrams).** The paper map colours every paragraph by its M1 role; click a
   block to open that paragraph. The method flow and the concept map are built from validated JSON, and every
   step cites a paragraph. The results chart only plots numbers whose text appears in the cited paragraph;
   otherwise it says "No numeric results could be verified".
5. **Click the evidence (30 s).** Click a citation chip such as `P12`: the PDF scrolls to the paragraph and
   highlights it in its role colour. Hovering a chip previews the paragraph.
6. **Verifier on and off (45 s).** Press **Compare**, set the right-hand column to the lexical verifier or "Off",
   and show which claims change status. With the verifier off, claims are marked *Not checked* and analogies are
   hidden, because there is no verified statement to anchor them.
7. **Evaluation dashboard (30 s).** Open **Evaluation**: one card per model with its table and chart, read from
   `results/` through `GET /api/results`. A banner says these are tiny CPU models and that the full models are planned for a GPU.

**Export** (top bar) downloads the current explanation as Markdown, or as JSON with the cited paragraphs, which
is the format annotators use to judge claims offline. **Ask** opens a drawer for follow-up questions with cited,
verified answers.

## Review 2: M1 walkthrough (about 5 minutes)

Start the app (`make app`), open <http://127.0.0.1:8000/review/m1> (or **Model reviews → M1 Role Classifier**) and
press **Presentation mode** for a projector. Every number on the page is read from `results/` and `configs/`.

1. **Problem (40 s).** Read the three cards. Point at the real test sentence → M1 → role chip. Pick *Example 1* in the
   live demo and press **Label sentences**: the trained checkpoint labels each sentence; ✓/✗ compares with the gold
   label from the dataset.
2. **CSAbstruct paper (30 s).** The three contributions, in our words, with the arXiv link.
3. **Dataset (40 s).** Split sizes (official files and after leakage exclusion), the role-share bars (OTHER ≈ 3%,
   OBJECTIVE ≈ 12%), and two real abstracts coloured by gold role.
4. **Model (50 s).** Click **Context BiLSTM** in the diagram: shape, parameters, why it is there. Switch to
   *Without context BiLSTM* and show the parameter and macro-F1 difference in the two cards.
5. **Training (40 s).** The seven-step stepper, the class weights (computed from the train shares), the
   hyperparameters and the measured CPU time per run. The SciBERT card is marked **planned, not yet run**.
6. **Baselines and SOTA (50 s).** Table A: our four methods. Table B: published micro-F1 (83.1 for Cohan et al.),
   with the greyed "not directly comparable" row, and our 76.1 for reference. Read the "Why a gap is expected" card.
7. **Results (60 s).** Macro- and micro-F1 bars, per-role F1 (context helps most on background, result and method;
   barely on objective), the confusion matrix (toggle **Row-normalised**), loss curves (switch seeds), then the three
   analysis cards.

The same story, with code and a live training run, is in `notebooks/m1_role_classifier_review.ipynb`.

## Through the API

```bash
make api
```

```bash
curl -F file=@paper.pdf localhost:8000/api/papers
```

```bash
curl -H 'content-type: application/json' -d '{"paper_id": "<id>", "level": "summary", "components": {"generator": "extractive", "verifier": "m4"}}' localhost:8000/api/explain
```

```bash
curl -N -H 'content-type: application/json' -d '{"paper_id": "<id>", "level": "summary"}' 'localhost:8000/api/explain?stream=true'
```

```bash
curl -H 'content-type: application/json' -d '{"paper_id": "<id>", "question": "Which datasets are used?"}' localhost:8000/api/ask
```

The other endpoints are `GET /api/health`, `/api/components`, `/api/ollama/models`, `/api/profiles`,
`/api/results`, `/api/samples`, `POST /api/samples/{id}`, `POST /api/papers/arxiv`, `GET /api/papers/{id}`,
`/api/papers/{id}/map`, `/api/papers/{id}/pdf` and `POST /api/card`. The same routes also answer without the
`/api` prefix.

Uploads are limited to `PAPERTRACE_MAX_UPLOAD_MB` (default 20). Non-PDF files get 415, unparsable PDFs 422,
unknown paper ids 404, a level the chosen generator cannot write 409, and missing checkpoints 503 with the
command that fixes them.
