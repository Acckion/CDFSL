# Predictive support difference selection

Frozen CLIP classification diagnostic following the exchange studies. Preserve imported CoOp/LoRA/SDR code. Targets: CropDiseases, EuroSAT RGB, ISIC 2018 Task 3, ChestX. Reuse seed-0 5-way 5-shot manifests, episode IDs 0-9, 15 queries/class. No new backbone training, source domain, query adaptation, or query-label hyperparameter selection.

## Fixed nested support procedure

For outer fold f, hold out support slot f in every class; validation uses slot (f+1)%5, and the remaining three images/class form discovery. Fit the unchanged 12-unit spherical k-means dictionary on the 15 discovery images only. Validation and held/query images only receive assignments to this dictionary; they never fit centers or local prototypes.

Use the previous image-level within-class dispersion / between-class pooled-mean difference rule to rank eligible units for each class pair. A unit is eligible if all three discovery images in each of the two classes contain >=4 patches. Local prototypes average per-image unit features, then normalize. Keep the top three discovered units. Validation1 selects one unit based on the two validation images, requiring that both contain it. Rank by pair correct count, then minimum oriented margin, mean oriented margin, then discovery rank. This is declared episodic support-label model selection, not target query tuning or global hyperparameter selection. It has only two validation observations per class pair and may overfit.

Controls use the same local features/prototypes: Fisher1 uses the first discovery-ranked unit; RandomTop3 chooses a seeded random top-three unit; RandomAll chooses a seeded random eligible unit; Top3Mean averages available top-three unit margins; AllMean averages available eligible unit margins. RandomTop3 isolates validation selection from the discovery shortlist; RandomAll tests the combined discovery-and-selection procedure.

Evaluate all 10 class pairs for every image. Unit evidence is cosine similarity to class-A prototype minus similarity to class-B prototype, using the same dictionary unit for both classes. If the chosen unit is missing or none was selected, use the Global4 pair margin, never treat absence as positive/negative class evidence. For multi-unit controls average available units; if all absent, fall back. Classify by one-v-one votes (positive margin gives A one vote, negative gives B, exact zero gives each half); ties in class vote totals are broken only by Global4 scores. There is no tuned local/global fusion weight.

Global4 builds full-image prototypes using all four nonheld support images/class, including validation. Thus it uses the same number of available labeled support images as Validation1 and does not sacrifice one image for evidence selection. Local prototypes deliberately remain fixed to discovery images so validation does not both select and refit the local readout. These allocation choices limit the inference to this concrete selector, not all possible uses of validation support.

Outer classification rotates all five folds and reports 25 independent-of-fit image predictions per episode. Query evaluation uses a predeclared ensemble of the five support-fold models for every method: average pair-vote totals, break exact ties by averaged Global4 scores. Every query uses identical support-fitted dictionaries/selections; query features or labels never choose units. Also report a Global5 full-support image-prototype query reference, reproduced against the first content-exchange run. The ensemble collectively uses all five support images but each fold model fits/selects from only four; comparisons to Global5 are essential.

## Budget and audit

At most 40 episodes, physical GPU 3, 3 GiB cap, 2700-second full-run timeout. Numerical tests verify disjoint 3/1/1 roles, validation-sensitive selection/missing-unit handling, recovery of global classification from pair votes, and invariance of selections to held/query token perturbations. Real pretrained/image smoke must pass before full run; exclude smoke results. Full source snapshots, command/config, commit/dirty diff, imported Python hashes, environment, data/index/manifest/image hashes, seeds, candidate rankings, selections, validation/outer predictions, query predictions, coverage, failures and timing are recorded under ignored runs.

Primary comparisons are episode-paired Validation1-minus-controls outer and query accuracies. Confidence intervals use 1.96 times population episode std / sqrt(N), with one seed and 10 episodes/domain; folds and repeated pair decisions are not independent trials. Track selected validation accuracy versus unseen outer pair accuracy, available local evidence and global fallback. No adaptive thresholds, checkpoint choices, or hyperparameter sweeps based on query results.

Full command: `CUDA_VISIBLE_DEVICES=3 timeout --signal=TERM 2700 bash scripts/run_python.sh scripts/diagnose_content_exchange.py --predictive --episodes 10 --budget-seconds 2700`, stdout/stderr at `experiments/runs/predictive_units_pilot_20261006.log`.

Successful real-weight smoke: `experiments/runs/20261006T130919_133709Z_predictive_units`, two dataset episodes, one outer fold each, excluded from research results. CropDiseases smoke selected a validation-supported unit for all 10 class pairs. Original official CLIP forward and split forward agreed within the declared tolerance. Four numerical tests passed before the full run.

## Limits

Units are contextual latent clusters, not verified semantic parts. Pooling discards arrangements within units; no relationship representation is added here. This diagnostic isolates a classification-driven selector, not a complete novel architecture. Discovery has only three images/class and validation has one; rigid common-unit eligibility can force frequent fallback. Vote aggregation can create cycles. Fixed-fold ensembles differ from a single all-support classifier. Imported joint baseline adaptation is not evaluated in this run. Patient/lesion generalization and historical CropDiseases pool equivalence remain unverified.

## Completed results

All 40 episodes completed in 237.13 seconds (3.95 minutes), without failures, with 840,953,344 bytes peak allocation (0.78 GiB). Raw run `experiments/runs/20261006T131233_371788Z_predictive_units`; curated results, paired differences, per-episode predictions and corrected/harmed counts: `experiments/results/predictive_units_pilot_20261006.json`. Commit `751a9e11c68ae78d0b21a3152495f04ae60ba92a` plus archived dirty source snapshots. Four numerical tests and real-weight smoke passed.

Postprocessing verified identical episode assignments and image/manifest hashes against the first exchange pilot, exact reproduction of Global5 query predictions, all disjoint discovery/validation/outer role partitions and every selected validation winner. Query labels were used only for reporting the fixed methods' outcomes. Additional reporting of every method's paired difference and corrected/harmed counts versus Global5 is descriptive, not method or hyperparameter selection.

### Query accuracy

All local methods use the predeclared five-fold support-model ensemble; Global5 is the full-support single visual-prototype reference. Values are percent accuracy over the same 750 query predictions/domain, averaged by episode. The imported CoOp+LoRA baseline is not represented by Global5.

| Dataset | Global5 | Validation1 | Top3Mean | AllMean | Validation1 minus Global5, pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| CropDiseases | 89.07 | 92.93 | 93.07 | 93.73 | +3.87 ± 4.35 |
| EuroSAT RGB | 78.67 | 70.53 | 72.67 | 72.67 | -8.13 ± 6.57 |
| ISIC 2018 Task 3 | 46.13 | 49.33 | 50.40 | 51.20 | +3.20 ± 4.62 |
| ChestX | 23.60 | 25.87 | 26.27 | 25.20 | +2.27 ± 3.39 |

Validation1-minus-AllMean query differences were -0.80±2.00, -2.13±1.44, -1.87±2.57 and +0.67±2.94 pp in dataset order. Selection did not consistently outperform candidate aggregation. AllMean-minus-Global5 differences were +4.67±4.84, -6.00±6.13, +5.07±5.38 and +1.60±4.28 pp; every interval includes zero. These intervals are exploratory normal halfwidths over 10 episodes/domain, one seed, and do not establish cross-domain improvement. No method is promoted by choosing the best query result.

Validation1 corrected/harmed Global5 query predictions: CropDiseases 61/32 (net +29), EuroSAT RGB 75/136 (net -61), ISIC 2018 Task 3 122/98 (net +24), ChestX 105/88 (net +17). Overall net +9/3000 query predictions (+0.30 pp), with a substantial domain tradeoff.

### Independent outer support accuracy and selection optimism

| Dataset | Global4 five-way outer accuracy | Validation1 five-way outer accuracy | Selected-unit validation two-way accuracy | Selected-unit outer two-way accuracy, including fallback |
| --- | ---: | ---: | ---: | ---: |
| CropDiseases | 92.0 | 88.4 | 97.2 | 93.1 |
| EuroSAT RGB | 78.0 | 65.2 | 89.2 | 84.6 |
| ISIC 2018 Task 3 | 45.6 | 45.2 | 84.77 | 70.44 |
| ChestX | 23.2 | 27.2 | 72.6 | 57.8 |

Two-way validation and two-way outer metrics use class-pair decisions, not five-way accuracy; never compare them directly to the five-way columns. Validation performance is used for selection, so it is optimistically biased. Its drop on unseen images is consistent with limited transfer of a one-image/class selection decision, but does not independently prove a causal overfitting mechanism.

Validation-supported unit choices were available for 500/500 CropDiseases pairs, 500/500 EuroSAT RGB, 499/500 ISIC 2018 Task 3 and 500/500 ChestX pairs. Local evidence was available for 983/1000, 986/1000, 976/998 and 986/1000 selected outer pair readouts, respectively; failed coverage was not the dominant cause of the weaker selection results. In particular, Validation1 improved ISIC outer accuracy over RandomTop3 by +8.8±4.68 pp but did not beat Global4 or AllMean, so an isolated comparator gain is insufficient to establish overall usefulness.

Conclusion: this concrete single-validation-image hard selector has not shown stable extra classification value over multi-unit aggregation. Multiple local units provide potentially useful query information on some domains under the fixed ensemble, but EuroSAT RGB degradation and broad intervals prevent a four-domain improvement claim. Current results do not establish semantic key differences, an advantage of exchange-based evidence selection, or an improvement over joint CoOp+LoRA adaptation.
