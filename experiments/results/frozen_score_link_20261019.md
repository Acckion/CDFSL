# Fixed-classifier score geometry

The fixed probability interface contributed to the weak GDA fusion result. Keeping features, support, covariance, classifier and standalone decisions unchanged, using centered normalized GDA logits instead of probabilities improves Qwen fusion from **66.35% to 67.61%** on the 72 analysis tasks: **+1.26 percentage points, paired 95% CI [0.37, 2.15]**. Independent SVD and physical zero-padding replay passed.

This is a mechanism and comparison-control repair for our added ensemble interface. The resulting classifier still trails the existing Qwen ridge fusion at 68.02%, so its registered utility gate fails. Preserve the earlier ridge result; stop this fixed GDA candidate without searching temperatures or weights on these query labels.

## Controlled intervention

Use the exact cached CropDiseases, EuroSAT RGB, ISIC 2018 Task 3, and ChestX episodes from the audited observer replication. Fit each frozen classifier to its original 25 support examples. Episodes 2–19 per dataset give 72 tasks and 5,400 query assignments; the old eight tasks are descriptive only. All outcomes on these tasks had already been observed in the source study: this is an exploratory mechanism diagnosis, not a new untouched test.

The source precision is `P = D * inverse(R.T @ R + trace(R.T @ R / 24) * I)`. The original probability interface applies softmax at temperature 10 before class-centering, L2-normalizing and averaging with the identically normalized native joint logits. The intervention supplies the same raw discriminant directly to that fusion. No additional data, features, labels, neural training, or tuned coefficient.

For `N(s) = center(s) / norm(center(s))`, positive scalar rescaling and common class offsets cancel. Therefore `N(logsoftmax(g/T)) = N(g)` for positive `T`. Stable log-softmax computes the identity without clipping underflowed probabilities. This distinguishes a change in geometry from a claim that positive softmax probabilities inherently destroy relative-logit information.

## Results

| Classifier used with native joint logits | CropDiseases | EuroSAT RGB | ISIC 2018 Task 3 | ChestX | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native joint alone | 94.67 | 93.70 | 50.30 | 24.81 | 65.87 |
| Qwen ridge, prior positive control | 96.15 | 94.30 | 54.44 | 27.19 | 68.02 |
| Qwen GDA probability | 95.04 | 90.67 | 51.93 | 27.78 | 66.35 |
| Qwen GDA logit | 95.41 | 94.30 | 54.00 | 26.74 | 67.61 |
| Frozen CLIP GDA probability | 92.15 | 87.26 | 48.52 | 24.52 | 63.11 |
| Frozen CLIP GDA logit | 95.04 | 93.78 | 50.74 | 25.11 | 66.17 |

Qwen logit fusion gains +1.74 points over native, CI [1.06, 2.43], and +1.44 over the matched frozen CLIP logit fusion, CI [0.80, 2.09]. It is -0.41 points relative to the stronger Qwen ridge fusion, CI [-0.83, approximately 0]. The probability-to-logit intervention helps three datasets but reduces ChestX by 1.04 points. Thus it is not a universally beneficial correction.

The single registered mechanism gate passes; the utility gate fails. Statistics use 4,000 paired episode bootstraps stratified over four datasets with 18 episodes each, seed 83496. No variant is selected by query accuracy or silently substituted into the older study.

An additional descriptive comparison, added after the primary analysis without changing gates, puts the existing Qwen ridge fusion 1.85 points above the newly strengthened frozen CLIP logit control, CI [1.09, 2.59]. Its details are retained in `additional_reference.json`. The evidence-source benefit therefore persists against that control; this is not fresh confirmation.

## Geometry and redundant coordinates

For the Qwen GDA branch, 80.22% of query assignments have maximum probability at least 0.99. Probability fusion agrees with a one-hot argmax-only auxiliary control on 97.17% of assignments. Their normalized score directions have mean cosine 0.987; the mean cosine between probability and raw-logit directions is 0.712. These quantify saturation and changed geometry, not probability calibration or correctness guarantees.

Append exactly `D` zero coordinates to every feature. All feature information and standalone decisions remain unchanged. For this particular precision formula and uniform priors, the class-dependent logits double. Probability fusion changes **61/5,400** Qwen decisions and **156/5,400** frozen CLIP decisions; direct normalized logit fusion changes **zero**. The independent audit physically pads and refits every feature bank rather than relying only on a score-rescaling simulation.

This invariance issue belongs to this exact precision-plus-fusion composition. It does not refute all GDA estimators, the unchanged imported baseline, or the published HEC head ensemble. The posterior scale depends on the representation dimension; interpreting fixed-temperature confidence across feature banks requires care.

## Related work and scope

[Softmax is not Enough, ICLR 2026](https://arxiv.org/html/2602.19498v1) studies saturation and energy-weighted conformal scores. Its absolute-energy mechanism differs from our relative-score intervention, and its labeled calibration and coverage guarantees are not imported. [On Joint Regularization and Calibration in Deep Ensembles, TMLR 2025](https://arxiv.org/html/2511.04160v1) already distinguishes member accuracy from ensemble quality and shows that pre-averaging temperatures can change decisions. Neither generic logit pooling nor this broad distinction is a novelty claim.

The diagnostic strengthens the ordinary controls for research on support-driven comparison. Additional visual evidence and the interface used to combine it must be assessed separately. These results do not demonstrate semantic rules or common roles, and do not remove the need for a novel mechanism and fresh confirmation.

## Reproducibility

Config: `experiments/configs/frozen_score_link.json`. Run: `experiments/runs/20261019T133226_991577Z_frozen_score_link`. Curated per-episode results: `frozen_score_link_20261019.json`; raw scores, geometry and full predictions remain in the run. Git commit `751a9e11c68ae78d0b21a3152495f04ae60ba92a`, dirty diff, source/config/rules snapshots, environment, model manifest, source data hashes and commands are retained.

Synthetic binary invariance and multiclass counterexample smoke checks passed; the diagnosis verifies stable log-probability equivalence. The independent audit replays all 80 task predictions, original probability scores, padding fits, geometry, paired intervals and gates. Maximum independent score error 2.61e-11; physical padding identity relative error 2.42e-15. CPU preparation 6.03 seconds, diagnosis 7.79 seconds and audit 10.38 seconds, total 24.20 seconds. GPU use and new neural fits: zero.
