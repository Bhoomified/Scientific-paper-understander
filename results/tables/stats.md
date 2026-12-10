**Model size and cost** (CPU, 4 cores; mean ± std over seeds)

| Model | Parameters | Train time (s) | Inference ms / item | Item |
|---|---|---|---|---|
| M1 tiny_no_context | 1,441,541 | 79 ± 10 | 0.272 | sentence |
| M1 tiny_context | 2,495,493 | 95 ± 36 | 0.313 | sentence |
| M2 tiny bi-encoder | 3,062,016 | 170 ± 140 | 0.569 | candidate sentence (incl. query encoding) |
| M4 tiny cross-encoder | 2,203,138 | 1003 ± 62 | 3.427 | claim-evidence pair |
