# Other-class residuals in pairwise classification

The hypothesis failed on the registered 80 episodes. Removing within-class variation from the three classes outside an A/B comparison did not improve the joint CoOp+LoRA representation. In frozen CLIP features, borrowing the other classes' covariance improved classification. Stop this fixed candidate; do not search regularization or aggregation using these query outcomes.

## Protocol

Reused the same 20 episodes each from CropDiseases, EuroSAT RGB, ISIC 2018 Task 3, and ChestX: 5-way 5-shot, 15 queries per class, 6,000 query assignments. The imported baseline contains CoOp, LoRA, and SDR; this native joint protocol uses 100 support adaptation steps with SDR disabled. No new neural training, feature extraction, or GPU work.

For every class pair, keep features, support means, uniform priors, and the regularization floor fixed. Global uses all classes' centered within-class residuals; Local removes only the three nonparticipant classes' residuals. Five prespecified signed coordinate permutations of the nonparticipant residuals preserve their Gram matrix, norms, and spectrum; their average accuracy is a control, without best-seed selection or score ensembling. This preserves the spectrum of those residuals, not necessarily the spectrum after adding focal-class residuals.

All 10 pair margins contribute to five-way predictions. True A/B membership is used only to evaluate conditional binary decisions: 24,000 events in total, with episode-level uncertainty rather than treating these overlapping events as independent samples. No query labels enter model fitting or rule selection.

## Results

Five-way accuracy (%):

| Evidence | Native joint reference | Multiclass ridge | Global covariance | Local covariance | Rotated-other mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint visual features | 66.07 | 66.03 | 65.98 | 65.98 | 66.03 |
| Frozen visual features | 66.07 | 58.28 | 61.72 | 60.38 | 60.41 |

The native joint reference is the same archived classifier in both rows; it is not a frozen-feature classifier.

Paired differences (percentage points, 95% CI):

| Comparison | Joint features | Frozen features |
| --- | ---: | ---: |
| Local minus Global, conditional binary | +0.029 [-0.071, +0.133] | -0.321 [-0.592, -0.058] |
| Rotated-other mean minus Global, conditional binary | +0.038 [-0.068, +0.141] | -0.345 [-0.629, -0.072] |
| Local minus Global, five-way | 0.000 [-0.183, +0.183] | -1.333 [-2.300, -0.500] |
| Local minus native joint, five-way | -0.083 [-0.317, +0.150] | -5.683 [-7.150, -4.283] |

Local minus Global five-way accuracy by dataset:

| Dataset | Joint features | Frozen features |
| --- | ---: | ---: |
| CropDiseases | -0.133 | -0.667 |
| EuroSAT RGB | +0.067 | -4.000 |
| ISIC 2018 Task 3 | 0.000 | -0.267 |
| ChestX | +0.067 | -0.400 |

Both the registered mechanism and utility gates failed. CIs use 4,000 paired bootstraps stratified by dataset over 20 episodes per dataset, seed 83476. Rotation seeds are 83471–83475.

## Interpretation and overlap

There is no evidence for systematic harmful interference from other classes' within-class residuals in this joint linear readout. Frozen-feature results instead support useful statistical borrowing, including information in the real residual orientations. They do not identify semantic or causal nuisance roles. Removing positive covariance terms increases the support Mahalanobis mean separation mechanically; that increase is not evidence of better classification on new images.

[Pairwise Covariance Linear Discriminant Analysis, AAAI 2014](https://ojs.aaai.org/index.php/AAAI/article/download/9008/8867) already studies local/global covariance. Balanced pair-centered ridge is also a positive rescaling of regularized local LDA; binary boundaries coincide, while five-way margin aggregation may differ. Neither pairwise covariance nor this equivalence is a novelty claim. The present negative result is limited to the fixed linear intervention, not all class-dependent or nonlinear rules.

## Reproducibility

- Config: `experiments/configs/conditional_covariance_scope.json`.
- Run: `experiments/runs/20261019T124758_329894Z_conditional_covariance_scope`.
- Source run: `experiments/runs/20261018T210624_336457Z_class_scope`.
- Git commit: `751a9e11c68ae78d0b21a3152495f04ae60ba92a`; dirty diff, code/config/rules snapshots, environment, source provenance and hashes are retained in the run.
- Per-episode results and all comparison intervals: `conditional_covariance_scope_20261019.json`; raw predictions and geometry are retained in the run.
- Independent audit passed for all 160 bank-task cases, SVD-based precision reconstruction, rotation invariants, ridge identities, bootstrap intervals, and gate decisions. Maximum relative score error: 5.50e-15; archived ridge identity maximum absolute error: 6.05e-15.
- Total experiment CPU time: 49.55 seconds, including preparation, smoke checks, diagnosis and independent audit. GPU time: 0.

This is an exploratory mechanism diagnosis on reused episodes, not a fresh confirmatory benchmark or four-domain improvement claim.
