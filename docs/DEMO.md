# Running the demo

## Locally (CPU)

```bash
make setup          # pip install -r requirements.txt && pip install -e .
make data           # download datasets and write the leakage exclusion list
make train-tiny     # trains M1, M2, M4 (tiny), fits the role prior, calibrates the lexical baseline
make app            # streamlit run app/streamlit_app.py  -> http://localhost:8501
```

`make experiments-tiny` also produces the checkpoints in `checkpoints/` (seed 0 of each model) and the results
shown in the app's **Evaluation** tab (`make figures` renders the tables and figures).

In the app:

1. Upload a PDF or pick a sample. The bundled "Demo paper" is a short text written for PaperTrace that contains no
   real measurements; the end-to-end test papers appear once `make experiments-tiny` has run.
2. Press **Explain**. The card shows the TLDR and the six fields; every claim has a badge (verified, verified after
   rewrite, not checked), the verifier score, and the cited paragraph ids.
3. Press **Evidence** next to a claim: the paper text below highlights the cited paragraphs (red outline) and every
   paragraph is tinted by its M1 role (legend above the text).
4. Claims that failed verification twice are listed in grey under **Could not verify**. **Download card (JSON)**
   saves the card with its cited paragraphs, which is the format annotators use to judge claims offline.
5. The sidebar swaps components: generator (extractive baseline / auto / zero-shot / fine-tuned), retriever
   (M2 / BM25), role prior on or off, verifier (M4 / lexical baseline / off).

If no generative backend is configured, the app uses the **extractive baseline** and says so above the card. The
app never shows stored or hard-coded outputs: every card comes from the models loaded at that moment.

### Screenshots

These are captured from the running app (`make app`) with the seed-0 tiny checkpoints, the extractive baseline
generator, M2 with the role prior, and the M4 verifier. The uploaded PDF is the end-to-end test PDF
`HJDUjKeA-.pdf`, rendered from the full text of a SciTLDR test paper (see `experiments/e2e_smoke.py`).

| Card with verified TLDR | Evidence for a claim and the "Could not verify" list | Evaluation tab |
|---|---|---|
| ![card](img/demo_card.png) | ![evidence](img/demo_evidence.png) | ![evaluation](img/demo_evaluation.png) |

The texts on screen are sentences copied from the paper by the extractive baseline. The Qwen3-4B generator would
write its own sentences.

## Using a local LLM through Ollama (zero-shot Qwen3-4B)

```bash
ollama pull qwen3:4b
export PAPERTRACE_LLM_BASE_URL=http://localhost:11434/v1
export PAPERTRACE_LLM_MODEL=qwen3:4b
make app
```

Choose "Zero-shot Qwen3-4B" (or "Auto") in the sidebar. Qwen3 may emit a `<think>...</think>` block; the decoder
strips it. To ask Ollama to skip reasoning, set `generator.variants.zero_shot.openai_compat.extra_body` to
`{"think": false}` in `configs/pipeline.yaml` (vLLM: `{"chat_template_kwargs": {"enable_thinking": false}}`).

## Using the fine-tuned M3 (LoRA adapter)

Train it with `notebooks/colab_full_training.ipynb` and copy `checkpoints/m3_qlora/adapter` into the repository.
"Fine-tuned M3" loads `Qwen/Qwen3-4B` in 4-bit with the adapter (CUDA GPU with bitsandbytes). Without a GPU, merge
the adapter and serve it with vLLM or as an Ollama model, then point `PAPERTRACE_LLM_*` at it and choose "Zero-shot"
or "Auto"; that serves the fine-tuned model through the OpenAI-compatible backend.

## Through the API

```bash
make api                                   # uvicorn papertrace.api.main:app --port 8000
curl -F file=@paper.pdf localhost:8000/papers             # -> {"paper_id": ..., "paragraphs": [...]}
curl -H 'content-type: application/json' -d '{"paper_id": "<id>", "verifier": "m4"}' localhost:8000/card
curl -H 'content-type: application/json' -d '{"paper_id": "<id>", "question": "Which datasets are used?"}' localhost:8000/ask
PAPERTRACE_API_URL=http://localhost:8000 make app          # the app then calls the API instead of running in-process
```

Uploads are limited to `PAPERTRACE_MAX_UPLOAD_MB` (default 20). Non-PDF files get 415, unparsable PDFs 422,
unknown paper ids 404, and missing checkpoints 503 with the command that fixes them.
