# Separating joint fitting from score normalization

The registered adaptation-specific readout suppression hypothesis **failed its continuation gate**. After fixing the feature banks and score normalization, separate fits reach **67.50%**, versus **67.37%** for the joint fit with ridge 1: **+0.130 percentage points, paired 95% CI [-0.186, 0.444]**. The existing native CoOp+LoRA plus Qwen ridge score fusion remains **68.02%**. Do not introduce a new competition loss or comparison network on this evidence.

## Fixed protocol

Reuse the same 80 cached 5-way 5-shot tasks, with 25 support and 75 query images each. Episodes 2–19 per dataset provide the 72 analysis episodes and 5,400 query assignments; episodes 0–1 remain descriptive. Exact datasets: CropDiseases, EuroSAT RGB, ISIC 2018 Task 3, and ChestX. Outcomes on these tasks were already observed; this is exploratory diagnosis, not a fresh confirmation set.

A is the native 100-step CoOp plus both-encoder LoRA adapted CLIP F512. F0 is the initial frozen CLIP F512. V is the same independently frozen Qwen visual merger mean2048. The imported baseline contains CoOp, LoRA and SDR; SDR is disabled for the native condition here. All features and native logits are cached; no new encoder fitting or image processing.

Unit-normalize feature rows in float64, center on the 25 support images, and divide each bank by its support RMS. Fit balanced centered labels, with the known uniform class intercept. Query images are evaluated individually without query batch statistics, labels in fitting, or transductive adaptation.

The factorial varies joint versus separate ridge fitting, and raw versus individually class-centered L2-normalized scores. Joint design is `[C/sqrt(2), V/sqrt(2)]`. Joint ridge 1 matches independent block ridge 1 on those scaled features, equivalent to separate original-bank ridge 2. A second joint penalty of 2 is a fixed effective-penalty control: with duplicate views, its predictions exactly equal separate ridge 2. Neither penalty was selected on outcomes. Separate ridge 1 is an additional fixed historical control. Native-head swaps, C=A versus C=F0, and single-component swaps isolate further differences. The primary is separate ridge 2 with normalized scores, fixed before this run.

## Results

| Readout with A and V | Raw scores (%) | Normalized components (%) |
| --- | ---: | ---: |
| Joint fit, ridge 1 | 66.80 | 67.37 |
| Joint fit, ridge 2 | 66.65 | 67.11 |
| Separate fits, ridge 2, primary | 67.24 | 67.50 |
| Separate fits, ridge 1, historical control | — | 67.91 |
| Native trained head plus V ridge 1 | — | 68.02 |

Native alone reaches 65.87%. The primary gains **+1.630 pp [0.889, 2.407]** over native, but loses **-0.519 pp [-0.870, -0.185]** to the existing native-plus-V fusion and **-0.407 pp [-0.741, -0.093]** to the same heads with ridge 1. Its utility gate therefore fails despite improvement over native alone.

| Prespecified contrast | Difference (pp) | Paired 95% CI |
| --- | ---: | --- |
| Separate minus joint ridge 1, both normalized | +0.130 | [-0.186, 0.444] |
| Separate minus joint ridge 2, both normalized | +0.389 | [0.055, 0.722] |
| Adapted-minus-frozen difference in the second contrast | -0.278 | [-0.815, 0.259] |
| Replace only joint-ridge-2 V with independently fitted V | +0.370 | [0.019, 0.704] |
| Replace only joint-ridge-2 C with independently fitted C | +0.000 | [-0.259, 0.241] |
| Normalize joint-ridge-1 components | +0.574 | [-0.111, 1.259] |
| Normalize separate-ridge-2 components | +0.259 | [-0.296, 0.796] |

The separate-minus-joint-ridge-2 difference is actually larger with frozen CLIP: +0.667 pp, versus +0.389 pp with adapted CLIP. The registered hypothesis required a positive adaptation-specific difference of at least 0.25 pp and separate fits beating both joint controls by at least 0.5 pp with positive interval lower bounds. These conditions fail. A positive V-component swap alone is insufficient to establish the full mechanism.

For the primary versus native, per-domain gains are CropDiseases +1.111 pp, EuroSAT RGB +0.296 pp, ISIC 2018 Task 3 +3.481 pp, and ChestX +1.630 pp. All intervals use 4,000 paired, stratified episode bootstrap draws, 18 episodes per domain, seed 83516. Detailed accuracies, contrasts and per-episode counts are in the accompanying JSON.

## What the geometry does and does not show

Adapted CLIP has support kernel-label alignment 0.9968, versus 0.4762 for frozen CLIP and 0.4736 for V. In the joint-ridge-2 readout, V contributes a smaller fraction of query component norms with A (0.2674) than with F0 (0.5389). However, its mean query score direction remains close to its independent fit: cosine 0.9831 with A, versus 0.9803 with F0. These are training geometry and component-magnitude diagnostics, not held-out validation or calibrated confidence. A smaller component norm does not itself establish that useful evidence was causally damaged.

The original 1.222 pp native-fusion-minus-additive gap telescopes along the fixed path into native head choice (+0.111), regularization (+0.407), component normalization (+0.259), and fitting mode (+0.444). This is an order-dependent arithmetic decomposition, not independent causal effects or Shapley attribution. It prevents attributing the entire earlier gap to joint fitting.

[TCMax, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4ab56e2e7ea64ff654d28bc0fcaee108-Abstract-Conference.html) motivates examining neglected modalities during learned multimodal training. Its encoder optimization mechanism does not automatically apply to these frozen features and exact convex ridge solutions. Generic joint-training difficulties also predate this work, including [What Makes Training Multi-Modal Classification Networks Hard?, CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_What_Makes_Training_Multi-Modal_Classification_Networks_Hard_CVPR_2020_paper.html). Reading scope and transfer limits are recorded in the literature ledger. This experiment supports neither a new gradient-competition claim nor a novel learning objective.

Stop this fixed readout-suppression route. Preserve the separately audited complementary-observer gain without treating a standard late-fusion improvement as a new comparison mechanism. The result does not rule out all joint readouts, feature interactions, or local comparison methods.

## Reproducibility

Config: `experiments/configs/readout_factorial.json`. Run: `experiments/runs/20261019T141558_046873Z_readout_factorial`. Curated per-episode results: `experiments/results/readout_factorial_20261019.json`. Git commit `751a9e11c68ae78d0b21a3152495f04ae60ba92a`, with actual dirty diff, code/config/rules snapshots, environment, commands, parent hashes, data/manifests and model provenance retained in the run.

Synthetic duplicate-view, scaled-block regularization and query-independence checks passed. Independent explicit primal SVD replay verified all 80 tasks' scores, components and predictions, archived controls, geometry, the telescoping identity, bootstrap intervals and gates. Maximum numerical error 1.92e-14. Imported baseline hashes remain unchanged. Preparation 6.1258 s, diagnosis 8.6722 s and audit 13.4691 s: **28.2671 CPU wall seconds**, within the fixed 300-second cap. GPU use, new neural fits and model downloads: zero.
