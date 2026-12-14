# Support evidence and classification conflicts

This diagnostic asks whether support-only class separation and within-class consistency help distinguish corrections from damage when organization fusion changes a baseline prediction. It does not train a classifier, fit a threshold, or report a newly tuned accuracy.

## Fixed protocol

Reference: `experiments/runs/20261006T063715_557564Z_relations`; 80 completed seed-0 episodes on CropDiseases, EuroSAT RGB, ISIC 2018 Task 3, and ChestX. Analyze all original adapted query scores for both shots. Replay the same 40 **5-shot** episodes, with 100 support adaptation steps and unchanged assignments, prompts, transforms, backbone and optimizers, to collect missing descriptors. One-shot has one instance per class and supplies no between-instance within-class stability estimate.

Physical GPU 4; 6 GiB allocation cap; full replay timeout 3600 seconds, smoke timeout 300 seconds. No existing process is stopped. Three numerical tests verify separable support evidence, support ordering invariance/tied AUC, and rejection of one-shot stability estimates. Real-weight smoke runs two support steps on one fixed episode and is excluded from research results. Full replay checks all 11 methods' scores against the original with fixed rtol=atol=1e-5 and requires identical predictions. Mismatches fail explicitly; they are not silently substituted.

For each query whose native prediction A differs from the organization-fusion prediction B, compute all probes on the same A/B pair without the query label. Then assign outcomes using the query label: corrected (B is true), harmed (A is true), or both wrong. Selection does not use the true class or identify an oracle competitor. Query labels never select metric directions, thresholds, weights, or model settings.

## Measurements

Five fixed representations: B1 attribute statistics and isolated normalized relation blocks from B2 covariance, B3 organization, B4 shuffled organization, and B5 random graph. The latter four remove the common 64-dimensional B1 block so that relation reliability is not attributed to the shared attribute component.

| Probe | Definition |
| --- | --- |
| Separation over dispersion | Squared difference between mean class descriptors divided by their pooled within-class squared dispersion |
| Pair LOO accuracy | Classify each of the ten support descriptors between A and B, excluding it from its own prototype |
| Deletion direction consistency | Mean cosine between the full B-minus-A class direction and the direction after each support deletion |
| Query pair margin | Query cosine to the B prototype minus its cosine to the A prototype |
| Query vote agreement | Fraction of the 25 A/B support-instance similarity comparisons favoring B, with half credit for ties |

Larger values are hypothesized in advance to favor corrections. Score controls are negative standardized native A-minus-B margin (larger means weaker native preference), fused B-minus-A margin, and original B3 B-minus-A margin. No direction is reversed after seeing results.

LOO removes only the descriptor from the prototype. The adapted backbone and pooled support PCA have seen the held-out support image, and the representation is not refitted for each deletion. This is optimistic **conditional consistency**, not an independent held-out validation accuracy. Near-degenerate dispersion is clamped at 1e-8 to keep ratios finite; the ratio is not a calibrated probability.

Report corrected/harmed/both-wrong counts, group means, within-condition pooled rank AUC and mean within-episode AUC where both outcomes exist. Pooled AUC is descriptive and may reflect episode composition. Its comparisons do not treat correlated images as independent significance samples. Within-episode AUC reports its eligible episode count and a descriptive normal interval; episodes without both outcomes are omitted and this selection changes its interpretation. Also show corrected versus all other changed predictions, so that excluding both-wrong cases does not hide the difficulty of predicting successful changes. There is no deployable gate or improvement claim from an AUC alone.

## Records

Config: `experiments/configs/conflict_diagnostic_pilot.json`. Original-score summary: `experiments/results/conflict_score_diagnostic_20261006.json`. Full support summary: `experiments/results/conflict_support_diagnostic_20261006.json` once completed. Raw replay directories retain code/config snapshots, environment, Git commit/dirty state, reference/image/index/manifest hashes, support and query descriptors, per-query probes, per-episode outcomes, replay discrepancies, runtime and memory. Cached descriptors remain ignored by Git.

Medical assignments are image-level; no patient/lesion separation is established. CropDiseases uses the local PlantVillage raw/color pool with unverified historical-pool equivalence. This reuses target episodes already inspected during research and is a mechanism diagnostic, not an untouched final benchmark.

## Results

Completed 2026-10-06: 40/40 support replay episodes; no failures, 31.49 minutes, 3.23 GiB peak allocation. All 11 methods reproduce every reference score exactly (maximum absolute difference 0, no prediction disagreements). The 209 changed predictions were independently checked against the original scores and targets: 50 corrected, 65 harmed, 94 both wrong.

### Original score conflicts

On the 80 original episodes, organization fusion corrects 172 baseline errors, harms 158 correct predictions, and changes 246 predictions while leaving both old and new answers wrong. Of those, 5-shot contributes 50 corrections, 65 harms, and 94 both-wrong changes among 3000 query evaluations. One-shot contributes 122/93/152 among the other 3000. Both-wrong conflicts must not be mistaken for successful corrections.

Even an oracle accepting only the correct changes has a limited ceiling for this exact two-answer choice. Its gain over baseline would be 1.67 pp averaged across the four 5-shot conditions; per-domain upper bounds are CropDiseases 0.53, EuroSAT RGB 0.53, ISIC 2018 Task 3 2.27, and ChestX 3.33 pp. One-shot ceilings are 4.13, 3.60, 4.13, and 4.40 pp respectively. This uses query labels for a diagnostic upper bound, is not deployable, and does not limit a new classifier allowed to generate different predictions.

The predeclared negative native pair margin has corrected-versus-harmed pooled AUC 0.000/0.682/0.640/0.425 in the four 5-shot conditions respectively. CropDiseases has just four corrections and one harm, making its AUC especially unstable. Larger original B3 pair margin yields 1.000/0.432/0.400/0.298; stronger relation preference does not consistently identify helpful changes. These descriptive values do not select a threshold or reverse a metric direction.

### Support probes after replay

The following are corrected-versus-harmed pooled descriptive AUCs, using the predeclared direction. Chance is 0.5; no direction is reversed or threshold selected. Each domain has 10 episodes, but outcome counts vary greatly.

| Dataset | Corrected / harmed / both wrong | Organization separation | Organization LOO | Organization deletion consistency | Organization query margin | Organization vote agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CropDiseases | 4 / 1 / 1 | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 |
| EuroSAT RGB | 4 / 11 / 1 | 0.761 | 0.500 | 0.761 | 0.364 | 0.261 |
| ISIC 2018 Task 3 | 17 / 26 / 23 | 0.420 | 0.471 | 0.422 | 0.421 | 0.399 |
| ChestX | 25 / 27 / 69 | 0.599 | 0.554 | 0.604 | 0.410 | 0.430 |

For the separation probe, mean within-episode AUC is unavailable on CropDiseases (no episode has both a correction and a harm), 0.583 on EuroSAT RGB (2 eligible episodes), 0.436 on ISIC 2018 Task 3 (9 eligible), and 0.483 on ChestX (10 eligible). Thus the pooled ChestX value of 0.599 does not establish within-episode discrimination. The corresponding corrected-versus-all-other pooled values are 0.750/0.760/0.454/0.581; including both-wrong cases does not rescue a consistently useful cue.

### Saturation and controls

Organization descriptor-only LOO is perfect in 119 of 126 distinct episode/class-pair strata selected by the changed predictions: CropDiseases 6/6, EuroSAT RGB 13/13, ISIC 2018 Task 3 41/42, ChestX 59/65. Its corrected/harmed group means are 1.000/1.000, 1.000/1.000, 0.994/1.000, and 0.996/0.985 respectively. This conditional consistency measure is nearly saturated despite poor query discrimination. All support images trained the backbone, and PCA saw all of them; this does not show independent leave-one-out generalization.

| Dataset | Organization separation AUC | Covariance separation AUC | Attribute separation AUC | Shuffled separation AUC | Random graph separation AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| CropDiseases | 1.000 | 0.750 | 0.750 | 0.250 | 0.500 |
| EuroSAT RGB | 0.761 | 0.693 | 0.534 | 0.489 | 0.807 |
| ISIC 2018 Task 3 | 0.420 | 0.479 | 0.449 | 0.431 | 0.506 |
| ChestX | 0.599 | 0.537 | 0.576 | 0.510 | 0.608 |

The organization query-vote probe has AUC 1.000/0.261/0.399/0.430, while the random graph counterpart has 0.375/0.364/0.416/0.602. The small CropDiseases group contains only four corrections and one harm, and several other controls also reach 1.000 there. Neither this result nor the pair-separation results demonstrate a distinctive organization reliability mechanism.

Class separation, LOO accuracy, and deletion consistency are properties of the selected support class pair. They assign the same value to queries comparing the same unordered class pair in one episode. Eleven such strata contain both correction and harm, accounting for 25 of 115 corrected/harmed changes. A scalar pair-quality measure alone cannot distinguish the two outcomes within those strata. Even an oracle choosing whether to accept fusion separately for each episode/unordered pair would gain only 0.53/0.40/1.33/2.80 pp over baseline in the four domains; these are label-based upper bounds, not measured method gains.

### Research conclusion

The fixed support separation, conditional LOO consistency, deletion consistency, and query agreement probes do not consistently identify helpful organization-based changes across the four domains. Stronger support separation or stronger query agreement is not enough to justify accepting a changed prediction. Current findings constrain these fixed descriptors/probes and the current two-answer acceptance problem; they do not falsify all relation representations or independent held-out support validation. No classifier, threshold or model was selected from these target query measurements.

Raw replay: `experiments/runs/20261006T081926_316942Z_conflicts`. Curated source/provenance and full metric tables are in `experiments/results/conflict_support_diagnostic_20261006.json`. Code commit `751a9e11c68ae78d0b21a3152495f04ae60ba92a` includes uncommitted changes; exact source snapshots are retained in the raw directory. Postprocessing uses `scripts/summarize_conflicts.py` and records its command and SHA256 in the curated summary.
