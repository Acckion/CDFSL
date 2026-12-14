# Official CrossTransformers pairing diagnostic

Frozen official CTX checkpoint (ResNet-34 + trained shared key/query and shared value heads), evaluated on the first 10 fixed seed-0 episodes per dataset/shot: 80 episodes and 6,000 query evaluations. No target training, adaptation, checkpoint selection, or hyperparameter tuning.

Official TensorFlow implementation, RGB bilinear resize to 224×224 with align_corners=True, rescaling to [-1,1], source EMA batch normalization. Source checkpoint global_step is 76,000; the official release is retrained, not the exact paper checkpoint.

| Dataset | Shot | CTX accuracy % | Uniform accuracy % | Broken correspondence % | Paired Δ pp with 95% t interval | Episode win/tie/loss |
|---|---:|---:|---:|---:|---:|---|
| CropDiseases | 1 | 74.53 | 64.27 | 22.00 | +10.27 ± 4.02 | 9/1/0 |
| CropDiseases | 5 | 89.47 | 84.80 | 28.93 | +4.67 ± 3.98 | 8/0/2 |
| EuroSAT RGB | 1 | 65.20 | 58.93 | 33.64 | +6.27 ± 5.03 | 8/0/2 |
| EuroSAT RGB | 5 | 81.20 | 77.60 | 46.27 | +3.60 ± 2.74 | 6/3/1 |
| ISIC 2018 Task 3 | 1 | 33.07 | 30.67 | 22.36 | +2.40 ± 3.17 | 6/2/2 |
| ISIC 2018 Task 3 | 5 | 49.73 | 42.53 | 27.20 | +7.20 ± 2.51 | 10/0/0 |
| ChestX | 1 | 24.27 | 23.07 | 19.51 | +1.20 ± 3.13 | 5/1/4 |
| ChestX | 5 | 27.87 | 23.33 | 20.49 | +4.53 ± 4.80 | 6/1/3 |

The controls keep the same frozen backbone and learned value projection. Uniform replaces correspondence weights by equal weights. Broken correspondence keeps attention and each support-image mass but cyclically shifts support value positions by fixed offsets 37, 73, and 109; its reported accuracy averages three controls, without counting them as extra independent episodes.

Across eight equally sized conditions, CTX accuracy is 55.67%, uniform 50.65%, and broken correspondence 27.55%. This supports useful information in learned alignment. ISIC 2018 Task 3 1-shot and both ChestX conditions have paired-t intervals containing zero; ChestX remains near chance. The normal-approximation intervals and paired-t sensitivity are both retained in the curated JSON. No multiplicity-adjusted significance claim.

Known geometry was evaluated on episode-0 support images, averaged within each of eight conditions: identity top-1 72.16%, horizontal-flip top-1 22.99%, and flip top-5 51.22% (uniform references 0.51% and 2.55%). These checks concern same-instance geometry. All eight fixed cross-instance figures were reviewed: some coarse subject correspondences, but several positions map to image borders, especially in ChestX. No semantic keypoint annotations or claim of precise cross-instance correspondence accuracy. Red boxes mark feature-grid positions, not isolated receptive fields.

This is an image-level target benchmark, with disjoint support/query image IDs. Patient/lesion-level independence is not established. It is a within-CTX mechanism comparison, not a controlled accuracy comparison against CLIP. Backbone, training history and preprocessing differ from the earlier CLIP pilot.

All 187 model tensors were loaded from the checkpoint and remained unchanged through inference. All 80 episodes passed score agreement against the official learner; maximum absolute error 4.5776367e-05. CPU inference completed in 1115.28 seconds; peak resident memory 1.10 GiB. Real 1-shot and 5-shot smoke checks passed before the 80-episode run.

Reproducibility records:

- Config: `experiments/configs/official_ctx_reference_pilot.json`
- Curated results and intervals: `experiments/results/official_ctx_reference_20261006.json`
- Full records, episode scores/assignments/data hashes, images, environment, source provenance and code snapshot: `experiments/runs/20261006T034705_558001Z_official_ctx`
- Entry point: `scripts/diagnose_official_ctx.py`; isolated dependencies: `requirements-ctx-reference.txt`
- Imported baseline and raw data were preserved. Weights, vendor source and generated outputs are ignored by Git.

Official source: [implementation and releases](https://github.com/google-research/meta-dataset#crosstransformers-spatially-aware-few-shot-transfer). Runtime source archive commit: `167609505780a3dc604f50206253d65839093be9`; local workspace commit and dirty-state hashes are recorded in the result JSON.
