# Cross-view interaction diagnosis

The fixed cross-view interaction failed its continuation gate. On the same 72 analysis episodes, the interaction classifier reaches **66.87%**, versus **66.80%** for a linear additive kernel and **68.02%** for the existing native-joint plus Qwen ridge score fusion. The interaction-minus-additive gain is **+0.074 percentage points, 95% CI [-0.241, 0.389]**. Independent full-Gram and eigensystem replay passed.

This does not support training a new comparison network on the premise that these particular global features need a second-order interaction. Stop this fixed degree/weight; preserve the independently recorded positive evidence-source result. This is not a refutation of all nonlinear or local comparison methods.

## Protocol and controls

Reuse the exact CropDiseases, EuroSAT RGB, ISIC 2018 Task 3, and ChestX assignments and cached features. The imported code contains CoOp, LoRA and SDR. Bank A is native 100-step joint CoOp+both-encoder-LoRA visual F512, SDR disabled; bank V is the same frozen Qwen visual merger mean2048. No new encoder, image, model download, neural training or GPU work.

Unit-normalize each feature vector, then center and RMS-normalize each bank using its 25 support images only. Product kernels are also centered and variance-normalized using support only. The primary is a fixed sum of the two linear kernels and their cross-product kernel, with equal block weights. Fit a ridge classifier with lambda 1 and balanced intercept to the same 25 labels. All 75 queries are predicted independently. Episodes 2–19 per dataset provide 72 analysis tasks and 5,400 assignments; old episodes 0–1 are descriptive only. These task outcomes were previously observed, so this is exploratory rather than fresh confirmation.

The product kernel is the inner product of tensor-product features. It introduces multiplicative combinations across the two banks without materializing their million-dimensional outer products. This is an established bilinear/kernel construction, not a new pooling invention.

| Readout | Accuracy (%) |
| --- | ---: |
| Native joint baseline | 65.87 |
| Joint + Qwen ridge score fusion, prior positive control | 68.02 |
| A-only ridge | 65.81 |
| V-only ridge | 65.15 |
| Linear additive kernel | 66.80 |
| Additive with matched linear-block scaling | 66.65 |
| Additive with identity-kernel regularization control | 66.63 |
| Cross-view interaction, primary | 66.87 |
| A self-quadratic control | 66.22 |
| V self-quadratic control | 66.93 |
| Averaged self-quadratic control | 66.65 |

The identity-kernel control contributes support-only instance features and no query class information. Its query predictions equal an additive kernel with analytically derived regularization `1.5 + 25/48`. Its support fits can differ because instance features memorize training labels. This distinction is checked explicitly, avoiding an invalid equality claim for training predictions.

This additional control and the query-only identity clarification were frozen before scientific execution. Original registrations, changed hashes and amendment records are preserved in `registration_v1`, `registration_v2`, and the run metadata. The primary, data, gates and resource budget did not change.

## Paired results and pairing intervention

| Primary minus reference | Gain (pp) | Paired 95% CI |
| --- | ---: | --- |
| Native joint | +1.000 | [0.463, 1.537] |
| Prior positive score fusion | -1.148 | [-1.722, -0.574] |
| Additive kernel | +0.074 | [-0.241, 0.389] |
| Regularization-only identity control | +0.241 | [-0.037, 0.537] |
| V self-quadratic control | -0.056 | [-0.334, 0.241] |

The apparent improvement over native alone is insufficient evidence for the interaction mechanism: it does not beat simpler uses of the same additional visual evidence.

Five fixed within-class support permutations change the pairing of A and V support representations while preserving labels, each bank's class means, and all query features. Each bank's standalone query predictions remain unchanged. Since pairing can also change the additive joint fit, evaluate the difference of differences `(CROSS - ADD)_real - mean(CROSS - ADD)_shuffled`, rather than attributing every shuffle effect to interactions. This gives **-0.030 pp, CI [-0.137, 0.078]**. The registered instance-pairing diagnostic fails too.

The primary's per-domain accuracies are CropDiseases 95.41%, EuroSAT RGB 94.07%, ISIC 2018 Task 3 52.15%, and ChestX 25.85%. Paired intervals use 4,000 stratified episode bootstraps, 18 episodes per domain, seed 83506. Permutation seeds 83501–83505 are averaged as individual correct counts, without best-seed selection or score ensembling.

## Research implications and literature

The verified Qwen benefit establishes useful complementary evidence; this experiment does not establish an additional benefit from this particular cross-view interaction. Neither an ensemble gain nor the existence of a bilinear term is a certified information-theoretic synergy estimate. Both banks are deterministic representations of the same image, and a finite quadratic control does not exhaust nonlinear single-view explanations.

[SYNPRED, MICCAI 2026](https://papers.miccai.org/miccai-2026/1029-Paper2011.html) motivates separating shared, modality-specific and instance components in MRI/RNA learning. [SynCo, September 2026 preprint](https://arxiv.org/html/2609.32846v1) targets residual information after linear prediction, under explicit information and augmentation assumptions. These support careful component controls, not an assumption that interactions must help our 25-label task. [Multimodal Compact Bilinear Pooling, EMNLP 2016](https://aclanthology.org/D16-1044/) already covers multiplicative feature combinations.

The late-fusion versus additive-fit gap is not yet an isolated joint-fitting failure. Late fusion uses the native trained text classifier, whereas the additive kernel uses a new image-feature ridge head; score normalization differs too. These factors must be controlled before claiming that joint fitting suppresses complementary knowledge.

## Reproducibility

Config `experiments/configs/crossview_interaction.json`; run `experiments/runs/20261019T135112_373802Z_crossview_interaction`; curated per-episode outcomes `crossview_interaction_20261019.json`. Full scores, kernels, permutations, predictions, commands, environment, data/model provenance and code/config/rules snapshots remain in the run. Git commit `751a9e11c68ae78d0b21a3152495f04ae60ba92a`, with the actual dirty diff retained.

Synthetic explicit tensor-product/primal-SVD, duplicated-view, XOR, query independence and regularization-equivalence checks passed. Independent full-Gram centering and eigen-solver replay verifies all 80 task predictions, all within-class permutations, intervals and gates. Maximum kernel or score difference 4.47e-14; imported baseline hashes remain unchanged. Recorded preparation, amendments, diagnosis and audit total 28.11 CPU seconds. No GPU use or new neural fits.
