# Frozen Qwen head evidence diagnosis

Status: completed and independently audited. Eight reused 5-way 5-shot development tasks (two per dataset), 200 support and 600 query assignments. These are image-level benchmark results, not patient/lesion holdout or four-domain confirmation.

The existing Qwen3-VL-2B-Instruct observer is NF4/BF16 at the original 224px crop. It receives one image and a fixed task/domain question, without class names or demonstrations. All weights remain frozen. CoOp + both-encoder LoRA uses the archived native 100-step baseline, SDR disabled.

HEC-V inspiration: [Unlocking Few-Shot Capabilities in LVLMs via Prompt Conditioning and Head Selection](https://arxiv.org/html/2603.24181v1). This adapts a published readout to a smaller model and different preprocessing; it is not a full paper reproduction or a new head-selection method. Top20 heads, temperature10, covariance regularizer1, equal score fusion, no parameter/prompt search.

Support LOO refits all statistics and head selection on24 images. All-head DC passes (92/86/38/28%; macro61%). Selected20 DC fails the medical floor (98/96/44/18%; macro64%). Only the all-head branch is eligible for promotion; selected20 remains a descriptive control.

| Method | CropDiseases | EuroSAT RGB | ISIC 2018 Task 3 | ChestX | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint CoOp + LoRA | 98.00 | 92.67 | 60.67 | 20.00 | 67.83 |
| Frozen CLIP + ridge | 94.67 | 82.00 | 54.00 | 29.33 | 65.00 |
| Qwen visual + GDA | 98.00 | 88.67 | 62.67 | 26.00 | 68.83 |
| Qwen selected20 heads | 92.00 | 94.67 | 66.00 | 30.67 | 70.83 |
| Joint + frozen CLIP ridge | 98.67 | 93.33 | 62.67 | 23.33 | 69.50 |
| Joint + Qwen visual GDA | 98.00 | 92.00 | 68.00 | 28.00 | 71.50 |
| Joint + all Qwen heads | 97.33 | 96.67 | 61.33 | 25.33 | 70.17 |
| Joint + selected20 Qwen heads | 97.33 | 98.00 | 65.33 | 27.33 | 72.00 |

All-head fusion improves native by2.33pp (paired97.5% family-adjusted CI1.17 to3.50), but trails the ordinary visual+GDA fusion by1.33pp (CI-3.33 to0.67). Selected20 fusion improves native by4.17pp (CI2.67 to5.67), but adds only0.50pp over ordinary visual+GDA (CI-1.17 to2.00) and failed its prior support eligibility. Both registered co-primary gates fail.

Interpretation: weak generated/category-name scores do not establish an absence of useful visual information in the frozen observer. However, this study does not show a new comparison mechanism or a selection benefit beyond ordinary visual features. Added external pretrained knowledge/compute differs from CLIP; any later comparison method needs the same-observer ordinary-feature control. Do not infer from the support/query discrepancy that all support screening is invalid: LOO fits24 images, full query fitting uses25, and only two tasks/domain are present.

Statistics:4000 paired episode bootstraps stratified by domain, seed83456; two co-primary branches use97.5% intervals. Random20 control is the mean of five individual classifier accuracies, never the best seed or a score ensemble. Query labels are used only for reporting, no transductive adaptation.

Resources: GPU 340.624s total including two loads/smokes/hashes; peak2.1133GiB. CPU prepare 34.302s, support analysis 45.221s, query analysis 9.108s, independent audit 89.519s. No new neural fits or model downloads. Input replay320 batches/32 full processor rebuilds; spectral-GDA, primal-SVD ridge, nested head selection and bootstrap results all independently verified.

Code commit: 751a9e11c68ae78d0b21a3152495f04ae60ba92a; dirty source snapshots, command/environment/seeds, data/model hashes and full predictions: `experiments/runs/20261019T113028_467488Z_vlm_head_evidence`. Registered configuration: `experiments/configs/vlm_head_evidence.json`; curated numerical results: `experiments/results/vlm_head_evidence_20261019.json`.
