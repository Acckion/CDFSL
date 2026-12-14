# Content exchange diagnostic

Frozen official CLIP ViT-B/16 mechanistic pilot, separate from the preserved imported CoOp/LoRA/SDR baseline. It does not train a new classifier or claim an accuracy improvement. Canonical targets: CropDiseases, EuroSAT RGB, ISIC 2018 Task 3, ChestX.

## Declared protocol

Use the existing 5-shot seed-0 manifests, episode IDs 0-9, 5-way/15 queries per class. Five image-level support folds hold out one image per class. Held images are excluded from the dictionary, evidence selection, replacement donors and classification prototypes. The backbone is frozen and receives no support training. No query features or query labels enter these steps; queries only receive reference frozen visual-prototype classification.

Extract states after visual block 8 and replay blocks 9-12. Fit 12 spherical k-means units on the 20 training support images per fold, using 12 iterations. Units are unlabeled latent groups, not established semantic parts. For each class pair select the top three eligible units by squared between-class pooled-image mean difference divided by within-class pooled-image dispersion. Require at least three training images per class, each with at least four patches of that unit. Each image has equal weight when computing dispersion.

On each held recipient, replace four patches closest to the selected center. Search eligible same-class and other-class training donor images separately; within each donor choose nearest same-unit patch for each recipient patch, allowing many-to-one matching. Choose the donor with the highest mean match cosine. Keep the recipient CLS and all remaining patches unchanged. Compare with one seeded random eligible nonselected unit when available. Missing recipient or donor units are explicitly skipped, never silently replaced. Candidate selection and random controls are fixed before held-image intervention scoring.

The primary effect is the oriented recipient-class-versus-other-class margin drop after cross-class replacement minus the drop after same-class replacement. Positive values match the hypothesis. Report selected-minus-random effects on matched fold/pair/recipient strata, coverage, donor match cosine, displacement, repeated donor slots, and per-episode effects. Uncertainty uses episodes, not correlated patches, folds or interventions. Raw records permit assessing selection-unit recurrence across folds, though cluster IDs across separately fitted dictionaries are not directly comparable.

## Budget and checks

At most 40 episodes, 60 minutes, physical GPU 3, 3 GiB allocator cap; no other GPU job is stopped. Three numerical checks verify identity exchange, unchanged nonselected units, explicit missing-unit handling, and discrimination ranking. Real-weight smoke covers one class pair/fold/episode and compares split execution against the original official TorchScript visual forward; smoke is excluded from research results. The full run uses float32 and checks forward equivalence in the first episode of every dataset (rtol=0.0001, atol=0.00002). Initial smoke failures exposed the imported attention-wrapper assumption and float16 batch-size numerical disagreement; both failed smoke artifacts are retained.

Record commands, source snapshots, commit and dirty diff, imported source hashes, environment, official weight hash, data/index/manifest/image hashes, seeds, assignments, all intervention scores, failures, runtime and memory under ignored run directories. Curated summaries remain small.

Successful real-weight smoke: `experiments/runs/20261006T120245_981687Z_content_exchange`, maximum normalized feature deviation from official reference 2.8312e-7, 809,213,440 bytes peak GPU allocation, seven evaluated same/cross exchange pairs. Earlier smoke failures also exposed fixed half-precision TorchScript constants and an obsolete PyTorch Node accessor in the imported loader. A diagnostic-local repair uses current accessors for the CPU reference; imported files remain untouched. All five smoke logs are preserved. Smoke is excluded from conclusions.

Full command: `CUDA_VISIBLE_DEVICES=3 timeout --signal=TERM 3600 bash scripts/run_python.sh scripts/diagnose_content_exchange.py --device cuda --episodes 10`, with stdout/stderr at `experiments/runs/content_exchange_pilot_20261006.log`.

The initial full run `experiments/runs/20261006T120404_567919Z_content_exchange` was deliberately stopped after two completed episodes because GPU-side variable-size search incurred excessive synchronization overhead (about 90 seconds/episode). It is incomplete and excluded from primary results. Dictionary fitting, selection and donor search now run on CPU; dense CLIP replay remains on GPU. The replacement smoke completed in 2.07 seconds. CPU and CUDA random permutation streams differ, so smoke intervention values are not pooled or treated as backend-equivalent; final center initialization explicitly uses CPU RNG on all devices. The final full run has an external 2700-second timeout, leaving room for the stopped run and smoke within the 60-minute pilot budget.

## Interpretation limits

Feature states include image context and positional information. Replacing contextual patches is not equivalent to changing a single image attribute; the preserved CLS already contains original-image information. Same/cross controls match patch count but not displacement or match quality. A stronger cross-class effect can therefore reflect generic disruption rather than meaningful class differences. Real donor tokens do not guarantee the joint hybrid state is in distribution. Clusters, selected units and effects can vary across folds. A positive result must be assessed against random units and geometric mismatch; it is not proof of causal semantic evidence or useful final query classification.

Only 5-shot is used because 1-shot cannot provide independent same-class donor images. This is image-level benchmark evaluation; patient/lesion generalization is not established. CropDiseases historical benchmark pool equivalence remains unverified.

## Completed pilot results

The final run completed all 40 episodes without failures in 321.69 seconds (5.36 minutes), with 938,282,496 bytes peak GPU allocation (0.87 GiB). Raw run: `experiments/runs/20261006T121014_730056Z_content_exchange`. Full command: `CUDA_VISIBLE_DEVICES=3 timeout --signal=TERM 2700 bash scripts/run_python.sh scripts/diagnose_content_exchange.py --device cuda --episodes 10 --budget-seconds 2700`, redirected to `experiments/runs/content_exchange_pilot_v2_20261006.log`. Commit `751a9e11c68ae78d0b21a3152495f04ae60ba92a` plus recorded dirty source snapshots. Imported files remain unchanged by this diagnostic.

There were 13,029 evaluated same/cross exchange pairs (26,058 hybrid forwards), including 10,165 selected-unit comparisons and 2,864 random-unit comparisons. Postprocessing audits donor exclusion from held-out support, donor classes, replacement counts, and all signed effect calculations. Curated results: `experiments/results/content_exchange_pilot_20261006.json`; postprocessor `scripts/summarize_content_exchange.py` records its command and source hash. Three numerical tests passed. An initial postprocessor relative-path error was corrected before curating results; it did not change experiment records.

All values below are cosine-margin effects, not accuracy percentage points. The selected-minus-random effect is matched by fold/class pair/recipient, then averaged within episodes; it is not the subtraction of the two independently aggregated columns. The ± values are normal 95% interval halfwidths over episode means (population std), exploratory with one seed and 10 episodes per domain.

| Dataset | Selected cross-minus-same effect, ×1e-3 | Paired selected-minus-random effect, ×1e-3 | Episodes with positive paired effect | Random comparisons |
| --- | ---: | ---: | ---: | ---: |
| CropDiseases | 1.915 ± 0.291 | 1.162 ± 0.406 | 10/10 | 791 |
| EuroSAT RGB | 0.685 ± 0.205 | 0.941 ± 0.402 | 9/9 eligible | 155 |
| ISIC 2018 Task 3 | 1.552 ± 0.167 | 1.042 ± 0.151 | 10/10 | 941 |
| ChestX | 0.183 ± 0.036 | 0.065 ± 0.041 | 9/10 | 977 |

Every domain had positive aggregate selected-unit contrast in all 10 episodes. Among 100 class pairs/domain with at least four evaluated folds, the procedure's mean contrast was positive in at least four folds for 97/100 CropDiseases, 53/100 EuroSAT RGB, 96/100 ISIC 2018 Task 3 and 76/100 ChestX pairs. These are procedure-level consistency counts, not proof that the same semantic part recurred across independently fitted dictionaries.

Cross-class donors were less well matched than same-class donors. Selected-unit mean same/cross displacements were 3.342/3.804 (CropDiseases), 3.858/4.744 (EuroSAT RGB), 3.606/3.734 (ISIC 2018 Task 3), and 3.151/3.178 (ChestX). Count matching therefore does not eliminate geometric disruption as an explanation. EuroSAT RGB random controls cover only 155 comparisons and 9 episodes; its paired effect applies to this subset. ChestX has much smaller absolute additional effect.

Frozen full-support visual-prototype query reference accuracy was 89.07%, 78.67%, 46.13%, and 23.60% in dataset order. These are reference accuracies only, not an exchange-based classifier, not the joint CoOp+LoRA baseline, and not evidence of an accuracy gain.

Conclusion: support-selected latent units show early evidence of out-of-fit-image directional model response beyond eligible random units. This does not establish semantic causal differences, a common stable part across instances, or improved final query classification.
