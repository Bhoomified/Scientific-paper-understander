**Executed ablations** (difference in the test metric, paired by seed; mean ± std over seeds)

| Model | Change | Metric | Δ (with − without) | Seeds |
|---|---|---|---|---|
| M1 | context BiLSTM added | macro_f1 | +0.0868 ± 0.0201 | 3 |
| M2 | training (vs untuned encoder) | mrr | +0.0255 ± 0.0057 | 3 |
| M2 | role prior added | mrr | +0.0048 ± 0.0036 | 3 |
| M2 | role prior added | recall@10 | +0.0000 ± 0.0032 | 3 |
| M4 | learned cross-encoder (vs lexical overlap) | balanced_accuracy | +0.1378 ± 0.0031 | 3 |
| M4 | learned cross-encoder (vs TF-IDF pair LR) | balanced_accuracy | +0.0492 ± 0.0037 | 3 |
