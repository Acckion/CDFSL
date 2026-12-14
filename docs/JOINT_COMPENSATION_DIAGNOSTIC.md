# Joint adaptation compensation diagnostic

Completed 2026-10-15 under the user-authorized direction-two plan. Read docs/EXPERIMENT_RULES.md before analysis. CPU-only reuse of existing corner logits: no new images, feature extraction, optimization, GPU use, model downloads or baseline changes.

## Fixed scope and decision

Use episodes 0-9 from each seed-0 5-shot condition in experiments/runs/20261005T121807_138954Z_interaction_study: CropDiseases, EuroSAT RGB, ISIC 2018 Task 3, ChestX. Forty 5-way episodes, 25 support and 75 query images each, 3,000 query decisions. Each episode contributes ten dependent class-pair diagnostics, not ten independent experiments. All cached corner files, metadata and manifest hashes are archived in lineage.json. Existing settings, model provenance, image-level splits and imported CoOp/LoRA architecture are inherited unchanged; SDR disabled. LoRA affects both encoders.

Pre-result specification: experiments/configs/joint_compensation_diagnostic.json. Four corners retain trained or initial LoRA/CoOp from the same jointly trained model, not independently trained single-module models. For each pair, a and b are the L0-minus-00 and 0C-minus-00 changes of correct-class pair margins on support. Cancellation is 1 - mean(abs(a+b)) / (mean(abs(a))+mean(abs(b))), with zero for a denominator <=1e-8. It measures opposite-direction component changes; it is neither all possible coadaptation nor proof of harm.

Primary outcome is query pair-margin gain LC-minus-00. Explanatory OLS controls initial support binary cross entropy, support binary cross entropy improvement and class-centered support logit RMS displacement. Predictors and outcome standardized within domain; pooled model includes domain intercepts. Confidence intervals use 2,000 episode-cluster bootstrap resamples stratified by domain, seed 1710. Query labels are used for post-hoc outcomes and explanatory statistics, not to fit a deployed predictor, alter the method or choose checkpoints. The analysis is conditional association, not causal identification.

Continue only if the pooled cancellation coefficient has a wholly negative 95% interval, at least two domains have a negative coefficient in >=80% of leave-one-episode-out fits, and at least two domains show support-margin improvement with query-margin harm in >=10% of pairs. These operational thresholds were frozen before cached outcome analysis; not theoretical guarantees. The intervention conditions and four-GPU-hour maximum were also declared, but the gate failed and none ran.

## Results

| Dataset | Mean cancellation percent | Controlled standardized coefficient | Episode bootstrap 95% interval | Support gain and query harm pairs |
| --- | ---: | ---: | --- | ---: |
| CropDiseases | 0.358 | +0.026 | [-0.297, +0.160] | 0/100 |
| EuroSAT RGB | 0.236 | -0.106 | [-0.368, +0.034] | 0/100 |
| ISIC 2018 Task 3 | 0.249 | +0.078 | [-0.096, +0.250] | 0/100 |
| ChestX | 0.455 | +0.299 | [+0.021, +0.445] | 28/100 |

Pooled coefficient +0.0741, 95% interval [-0.0184, +0.1496]. Only EuroSAT RGB has a leave-one-episode-out stable negative coefficient; its bootstrap interval includes zero. ChestX has support-gain/query-harm pairs, but the cancellation association is positive rather than the predicted negative direction. Pair averages do not mean every individual query improved in the other domains.

Joint-minus-additive query accuracy is 0.000/+0.133/0.000/+0.133 percentage points in the table's dataset order. These corner comparisons do not show a useful intervention and do not compare independently trained single-module models. The numerical estimates must not be generalized to all 600 archived episodes, other seeds, shots or mechanisms.

Decision: do not launch the planned GPU intervention. The specified opposite-direction compensation explanation lacks the required signal on this reused development panel. This does not establish that all joint adaptation is harmless or exclude other forms of coadaptation. No metric direction, episode subset or threshold was changed to rescue the hypothesis.

## Verification and provenance

Eight-episode cached-arithmetic smoke precedes the full forty-episode pass. The full pass takes 3.163 seconds; independent replay 12.292 seconds. No neural forward pass was necessary. The independent auditor imports neither the runner nor its statistics: it reconstructs all 400 pairs from original logits, checks input/manifest hashes, corner algebra and baseline accuracies, and independently reproduces pooled/domain coefficients, 2,000-resample intervals, leave-one-episode-out signs and the stop decision. No failures.

Canonical run: experiments/runs/20261015T034336_665696Z_joint_compensation. Curated result: experiments/results/joint_compensation_diagnostic_20261015.json. Complete commands, executed code/config snapshots, Git commit and dirty state, package versions, original weight/index/manifest hashes, every pair/episode, source assignments and independent audit are retained. Raw caches and logs remain outside Git. This is a single-seed, previously used image-level target development diagnostic, not a fresh final generalization test.
