# Classifier prior source capability diagnostic

Reused miniImageNet source development pools,40tasks/cohort,5-way;25identical queries with nested5/10-shot supports. No target data or target adaptation. A pretrained head is not a new method.

| Cohort | Shot | TabICLv2 | Full ridge | Full cosine prototype | PCA ridge | PCA prototype | Matched preprocessing ridge |
|---|---:|---:|---:|---:|---:|---:|---:|
| familiar_fresh | 5 | 91.80 | 93.60 | 93.40 | 93.70 | 93.30 | 93.80 |
| familiar_fresh | 10 | 94.40 | 95.70 | 95.00 | 95.80 | 94.90 | 96.00 |
| novel_validation | 5 | 93.00 | 95.10 | 95.00 | 94.90 | 95.40 | 94.10 |
| novel_validation | 10 | 95.20 | 95.90 | 95.90 | 96.00 | 95.60 | 95.50 |

Continue gate: **False**. Independent audit passed. GPU <=299.80s, reserved <=5.000GiB; CPU charged upper bound <=490.08s (includes a failed audit attempt conservatively charged261.28s).

The fixed GPU alarm interrupted execution after66complete tasks;14remaining tasks were completed on CPU without changing statistical settings. GPU runtime/reserved figures above are enforced bounds; the interrupted main process did not save its measured peak. CPU/CUDA replay predictions agree. The auditor's initial dictionary-order discrepancy changed only some single-method bootstrap endpoints; all per-task means, paired comparisons and gates already matched. The original analysis remained unchanged; the corrected full audit passed. Both execution amendments and original script snapshots are retained in the run directory.

Full settings, paired CIs, seeds and per-episode results: `experiments/results/classifier_prior_source_20261019.json`. Run `experiments/runs/20261019T152604_533435Z_classifier_prior_source`.
