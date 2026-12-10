**M2 tiny on QASPER test** (1309 questions with paragraph evidence; seed-0 M1 and M2 tiny checkpoints, trained on CSAbstruct and SciTLDR only; λ tuned on SciTLDR dev)

| Model | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|---|
| BM25 | 0.174 | 0.350 | 0.464 | 0.625 | 0.449 |
| Tiny M2 bi-encoder | 0.074 | 0.180 | 0.261 | 0.412 | 0.284 |
| Tiny M2 + role prior (M1) | 0.079 | 0.182 | 0.265 | 0.416 | 0.289 |

Paired bootstrap 95% CI of the per-question Recall@10 difference (role prior − plain, λ = 2): +0.0042 [-0.0005, +0.0090]; share of resamples with no gain: 0.043.
