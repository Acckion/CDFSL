# Frozen visual observer replication

The prespecified ridge-fusion candidate passed its replication gate on 72 episodes: native joint CoOp+LoRA improved from **65.87% to 68.02%**, a paired gain of **2.15 percentage points**, with a two-candidate family-adjusted 97.5% interval of **[1.24, 3.07]**. The matched joint-plus-frozen-CLIP ridge control reached 65.80%; the Qwen observer improves over it by 2.22 points [1.22, 3.19]. Independent replay passed.

This establishes a useful additional evidence source under the fixed settings. It is not a novel comparison algorithm: frozen visual features, ridge classification and equal score fusion are established methods, and the observer has additional pretraining and capacity. It does not establish reliable clinical attributes, shared semantic roles, or support-induced reasoning.

## Fixed comparison

Reuse the exact native 5-way 5-shot episodes and 15 queries per class. Episodes 0–1 per dataset were the eight previously studied development tasks; exclude them from the continuation gates. Episodes 2–19 per dataset give 72 replication tasks and 5,400 query assignments. No new baseline training or checkpoint selection.

The imported baseline contains CoOp, LoRA and SDR. Native references here use 100-step joint CoOp+both-encoder LoRA with SDR disabled. Auxiliary evidence is the existing frozen Qwen3-VL-2B visual tower's 49-token merger output, mean pooled in FP32 at the same 224px field of view. The language layers do not run for new features. The full model is loaded in the same NF4 configuration as the pilot, with the visual tower excluded from quantization and retained in BF16.

Keep both old ordinary readouts as co-primary, without choosing the better pilot result: support-centered RMS ridge with lambda 1, and the old regularized shared-covariance GDA with temperature 10. Fusion class-centers and L2-normalizes each score vector, then averages it equally with native logits. As in the pilot, the GDA branch fuses class probabilities. No new coefficient, prompt, temperature, resolution or pooling search.

## Replication results

| Dataset | Native joint | Joint + frozen CLIP ridge | Joint + Qwen visual ridge | Gain vs native |
| --- | ---: | ---: | ---: | ---: |
| CropDiseases | 94.67 | 95.11 | 96.15 | +1.48 |
| EuroSAT RGB | 93.70 | 93.48 | 94.30 | +0.59 |
| ISIC 2018 Task 3 | 50.30 | 50.37 | 54.44 | +4.15 |
| ChestX | 24.81 | 24.22 | 27.19 | +2.37 |
| Four-domain mean | 65.87 | 65.80 | 68.02 | +2.15 |

All numbers are percentages or percentage-point differences. The ridge fusion corrects 284 native errors and breaks 168 native correct predictions, net 116 of 5,400 assignments. Its 770 prediction disagreements also include cases where both classifiers are wrong. Qwen visual ridge alone reaches 65.15%, so the benefit is not explained simply by replacing native predictions with an overall stronger standalone classifier.

The other co-primary, joint-plus-Qwen GDA, reaches 66.35%, only +0.48 points [-0.96, 1.85] at the family-adjusted level, including -3.04 points on EuroSAT RGB. Its gate fails. The pilot's large GDA-fusion gain therefore does not replicate. Readout accuracy and usefulness as fused evidence are different measurements; these results alone do not identify why they differ.

The registered paired bootstrap uses 4,000 draws stratified over four domains with 18 episodes per domain, seed 83486. Both native and matched-control differences must meet the registered gain and family-interval conditions. Ridge passes every condition; GDA does not. Development tasks are descriptive only and their predictions match the archived pilot exactly.

Additional descriptive per-domain 95% intervals for ridge-fusion gains, using the same registered bootstrap draws, are CropDiseases [0.37, 2.67], EuroSAT RGB [-0.22, 1.41], ISIC 2018 Task 3 [2.30, 6.15], and ChestX [0.22, 4.37]. These were added after the primary analysis for scope reporting, not as new gates. Four positive point estimates do not establish four individually significant gains. The calculations and corrected/broken counts are in the run's `descriptive_scope.json`.

## Interpretation and limits

The useful distinction from the failed CLIP-only readout experiments is the additional pretrained visual representation. Reweighting existing joint features and supplying a different evidence source are different interventions. Extra observer pretraining and capacity must be included in any comparison; this is not an architecture-matched improvement to CLIP alone.

These 72 task identities had not evaluated this observer/readout combination, but baseline outcomes and other methods had already been studied. Their 7,200 support/query image assignments contain 6,440 unique images, of which 129 also appeared in the pilot. This is not a completely untouched image test, nor patient/lesion-disjoint generalization. Pretraining overlap is unknown. A fresh confirmatory benchmark and a novel mechanism remain outstanding.

Frozen-only balanced five-fold support validation is reported separately, with four training images per class in every fold. It does not choose readouts, fusion weights or query eligibility. No held-out validation is claimed for joint features already adapted on all 25 support labels.

## Verification and resources

- Config: `experiments/configs/frozen_visual_replication.json`.
- Run: `experiments/runs/20261019T131000_870729Z_frozen_visual_replication`.
- Curated results: `frozen_visual_replication_20261019.json`; all predictions, raw features, batch input hashes and per-episode records remain in the run.
- Git commit: `751a9e11c68ae78d0b21a3152495f04ae60ba92a`; actual dirty diff, source/config/rules snapshots, environment, dataset manifests, model revision and hashes are retained.
- GPU 5, NVIDIA GeForce RTX 3090; 410.12 seconds, peak allocation 2.06 GiB, within the 900-second/5-GiB cap. No model downloads or new neural fits. CPU preparation 88.30 seconds; analysis 4.53 seconds; independent audit 124.88 seconds.
- All four smoke batches and repeated visual outputs are bit-exact with the archived pilot. Model hash before and after: `833e4b784162f76f289f2e1b6ce4734e48f90d6b0d75d90239f6cb42fd4bc552`.
- The independent audit reconstructs all 1,440 new batches through the native full processor, replays all 80 task predictions and balanced support folds using SVD formulations, and verifies bootstrap intervals and gates. Maximum relative score error 1.37e-11. Imported baseline hashes remain unchanged.
