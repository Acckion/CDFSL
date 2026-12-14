# ATHA specificity and independent utility diagnostic 2026-10-18

Stage A completed and independently audited. The preregistered continue gate failed; Stage B was skipped. This stops the fixed support-replication selector, without establishing harmful training or invalidating ATHA.

Four exact domains, 8 development tasks (episodes 0/1 per domain), 600 query assignments. Each 5-way episode uses 4 support images/class for training and 1/class only for independent audit; no 5-shot refit. Joint CoOp+LoRA uses both encoders, SDR off, 100 steps. Match original assignments, prompts, deterministic preprocessing, seeds, initial adapters and logit scale4. This is a controlled TIR port, not a reproduction of published table numbers.

## Query accuracy (%)

| 数据集 | 原始4shot联合 | 完整TIR | 取消增强 | 高复现一半 | 低复现一半 | 统一减弱 | 随机对照均值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CropDiseases | 99.33 | 99.33 | 99.33 | 99.33 | 99.33 | 99.33 | 99.33 |
| EuroSAT RGB | 89.33 | 90.00 | 90.00 | 90.00 | 90.00 | 90.00 | 90.00 |
| ISIC 2018 Task 3 | 59.33 | 61.33 | 64.00 | 63.33 | 62.00 | 62.67 | 64.00 |
| ChestX | 20.00 | 20.67 | 21.33 | 21.33 | 20.67 | 21.33 | 21.33 |
| 四域平均 | 67.00 | 67.83 | 68.67 | 68.50 | 68.00 | 68.33 | 68.67 |

## Matched comparisons

All differences below are high-replication-half minus the named reference, in percentage points. Paired episode bootstrap is within each domain, 4000 draws, equal-domain macro. With only two tasks/domain, these intervals describe this pilot.

| Reference | Mean difference | Paired 95% interval |
|---|---:|---:|
| Full TIR | +0.67 | [+0.33, +1.00] |
| Matched uniform weakening | +0.17 | [-0.33, +0.67] |
| Mean scores of 20 stratified random controls | -0.17 | [-0.33, +0.00] |

The high-replication probe corrected 6 full-TIR errors and introduced 2 errors. Canceling the last Sum1 amplification corrected 7 and introduced 2; random-score mean corrected 6 and introduced 1. Query intervention coverage was100%, so a lack of interventions does not explain the failed gate. Only ISIC 2018 Task 3 (+2.00pp) and ChestX (+0.67pp) improved versus full TIR; CropDiseases and EuroSAT RGB were unchanged.

Independent audit NLL(high)-NLL(full) was−0.001562, paired95%[−0.013854,+0.010730]; audit accuracy was unchanged. The directional NLL criterion passed but is not strong independent transfer evidence. All fitted-training accuracies were unchanged; training NLL(high)-NLL(full) was+0.000642, so do not infer a training/generalization reversal. Full TIR minus joint query accuracy was+0.83pp, paired95%[−0.83,+2.50].

## Gate and interpretation

Failed: required >=1pp gain over full, >=0.5pp over uniform and random with positive paired lower bounds. Passed: at least2 positive domains, no domain below−1pp, audit NLL direction, and query coverage. Do not expand tasks or adjust cutoffs based on these query labels.

Current evidence is compatible with sensitivity to amplification strength. It does not demonstrate that support replication identifies tokens with greater independent classification utility. High versus low replication has a+0.50pp query difference [0,+1.00], but it does not beat the critical random control. The score may carry limited structure without supporting the proposed method.

## Reproducibility and checks

Pinned official TIR commit `188ff2fcb7373fd5882319212bf712a676e90773`. Exact parity with official weighting and zero error in full suffix replay on all 8 tasks. Other token roles/CLS are fixed. Uniform and owner/norm-stratified random controls match high-half additive sum-L2 mass; maximum realized relative error 5.79e-07. Independent CPU reconstruction of replication differed by at most8.6e-07; scores/statistics/gates, source/data/cache hashes and train/audit isolation all passed.

One RTX3090, GPU wall time including two failed support-only smokes 401.952s (6.70min), peak reserved3.061GiB. CPU preparation/summary/independent audit178.354s, 2threads, within600s cap. Four CPU tests passed. Failed smokes are preserved: official float32 token promotion, then matching imported normalization/classification outside autocast. Fixed the arithmetic rather than loosening tolerance; no formal query outcomes preceded either fix.

Code HEAD `751a9e11c68ae78d0b21a3152495f04ae60ba92a` with complete dirty-source SHA256 manifest, image/data/weight hashes, environment and commands in the companion JSON. Imported baseline files unchanged. No query-label tuning, target-unlabeled adaptation, new model/data downloads, or image replacement. Raw features/adapters/scores remain under `experiments/runs/20261018T052831_406772Z_atha_specificity`. Image-level benchmark split; no patient/lesion generalization claim.

Machine-readable record: `experiments/results/atha_specificity_diagnostic_20261018.json`.
