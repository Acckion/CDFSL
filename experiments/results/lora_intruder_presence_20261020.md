# Archived joint LoRA: intruder presence screen

8reused development tasks; all72image/text q/k/v matrices per task. Float64 algebraic merged weights, top10left singular vectors, max absolute overlap against all pretrained directions. No query labels/images or accuracy measured.

| Task | Primary intruder dimensions | Image | Text | Minimum top10 max-cosine |
|---|---:|---:|---:|---:|
| CropDiseases_ep00 | 7 | 3 | 4 | 0.326290 |
| CropDiseases_ep01 | 4 | 2 | 2 | 0.290327 |
| EuroSAT_ep00 | 10 | 4 | 6 | 0.265773 |
| EuroSAT_ep01 | 13 | 2 | 11 | 0.262594 |
| ISIC_ep00 | 8 | 4 | 4 | 0.303955 |
| ISIC_ep01 | 5 | 2 | 3 | 0.290253 |
| ChestX_ep00 | 7 | 4 | 3 | 0.214621 |
| ChestX_ep01 | 6 | 3 | 3 | 0.315416 |

Presence prerequisite passed: **True**. Audit passed. CPU <=563.78s (failed-attempt charge included), GPU0.

Only presence established; causal testing requires a separate registration.

Scope: no inference about all LoRA forgetting, lower spectral ranks, numerical FP16 behavior, or classification benefit. See `experiments/results/lora_intruder_presence_20261020.json`.
