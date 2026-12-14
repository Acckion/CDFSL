# Support conditioned relation diagnostic

This pilot tests whether fixed relation statistics add classification information to the imported CLIP + LoRA + CoOp baseline (SDR disabled). It does not claim a novel method, semantic attribute discovery, or a trained relational evidence classifier.

## Protocol

CropDiseases, EuroSAT RGB, ISIC 2018 Task 3, and ChestX; 5-way, 1/5-shot, 15 queries per class. Existing seed-0 manifests, episode IDs 0–9 for each dataset/shot: 80 episodes total. All methods share support/query assignments and the same adapted backbone. Initial and adapted stages are reported separately. Adaptation uses 100 joint support steps with the existing harness settings and a fresh model/optimizer per episode. There is no source checkpoint or target unlabeled adaptation.

Official ViT-B/16 weight SHA256: `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`. Feature extraction hooks the last visual block, excludes CLS, applies the final layer normalization, and omits the visual projection. Baseline logits must exactly match the original evaluation path during smoke and episode 0 of each condition.

PCA is fit solely on pooled support patches, ignoring class labels, with 32 dimensions and pooled support standardization. Query features use this fixed transform. Class descriptors are the normalized average of support image descriptors; query classification uses cosine similarity. No query labels enter PCA, descriptors, prototypes, adaptation, or rule selection.

| Method | Descriptor |
| --- | --- |
| B0 | Native baseline scores |
| B1 | Normalized image mean and variance of PCA coordinates |
| B2 | B1 plus normalized off-diagonal covariance |
| B3 | B1 plus normalized near-minus-far centered edge moments |
| B4 | B3 after independent per-image feature position permutations |
| B5 | B3 with a fixed random neighbor graph |

B3 uses all undirected horizontal/vertical immediate neighbors (364 edges for a 14×14 grid). Its far graph samples the same number of pairs with Chebyshev distance at least 7. B5 has the same edge count and the same far reference. Graph seed is 1729. Each B1–B5 is evaluated alone and in equal fusion with B0 after independently standardizing each five-class score vector. No fusion weights or graph choices are fitted on queries.

These PCA coordinates are latent feature channels, not named semantic attributes. B4 preserves the extracted token content, mean and covariance but changes feature organization; it does not reproduce a real-image spatial intervention. B5 controls fixed edge count but does not preserve near-graph topology. B2/B3 improve a descriptor only if their paired gains beat B1 and the appropriate controls; a gain over B0 alone cannot establish relation-specific information.

## Verification and records

Four numerical tests cover permutation invariance of B1/B2, organization sensitivity with identical token content, support PCA standardization, and prototype order invariance/degenerate finiteness. CPU random smoke and real-weight GPU smoke are excluded from pilot results. Real smoke uses two support steps and one query per class; peak GPU allocation is 3.18 GiB. An initial smoke failed because an extra outer autocast changed native scores by up to 0.000488; removing it restored exact baseline equality. Both the failed and successful smoke artifacts remain under ignored run directories.

The full run has GPU 4, a 6 GiB allocator limit, and an external 3600-second timeout. Commands, configuration, source snapshots, imported Python hashes, Git commit/dirty state, environment, prompts, optimizer options, weight/data/index/manifest hashes, image hashes, seeds, per-episode scores/predictions, runtime and memory are recorded under `experiments/runs/`. Only curated result summaries belong in Git.

Report paired episode differences with the declared descriptive normal interval `1.96 × population episode std / sqrt(N)`. Episodes are the comparison units; images are not substituted as independent episodes. Ten episodes per condition and one manifest seed are exploratory evidence. Image-level ISIC/ChestX assignments do not establish patient/lesion separation. CropDiseases uses the local PlantVillage raw/color pool with unverified equivalence to the historical benchmark pool.

## Results

Completed 2026-10-06: 80/80 episodes, no failures; 54.53 minutes wall time, 3.22 GiB peak allocated memory. There are 6000 query evaluations in each stage, using the same images across stages. All 1760 episode-stage-method records were independently checked against their predictions and corrected/harmed counts.

Curated results: [relation_diagnostic_pilot_20261006.json](../experiments/results/relation_diagnostic_pilot_20261006.json). Raw run: `experiments/runs/20261006T063715_557564Z_relations`. Exact command: `CUDA_VISIBLE_DEVICES=4 timeout --signal=TERM 3600 bash scripts/run_python.sh scripts/diagnose_relations.py --device cuda --episodes 10 --steps 100`; stdout/stderr saved to `experiments/runs/20261006_relation_pilot_gpu4.log`.

### Initial descriptors

Accuracy %, ten episodes per condition. These are fixed descriptors evaluated separately; no checkpoint/stage selection is performed.

| Dataset | Shot | B0 | B1 | B2 | B3 | B4 | B5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CropDiseases | 1 | 34.27 | 79.60 | 80.67 | 80.80 | 64.80 | 71.87 |
| CropDiseases | 5 | 36.93 | 92.53 | 93.20 | 93.73 | 86.93 | 91.33 |
| EuroSAT RGB | 1 | 55.47 | 68.13 | 69.47 | 70.00 | 59.47 | 64.67 |
| EuroSAT RGB | 5 | 48.53 | 86.80 | 88.53 | 87.60 | 80.93 | 83.20 |
| ISIC 2018 Task 3 | 1 | 28.53 | 33.60 | 35.33 | 37.20 | 31.07 | 31.60 |
| ISIC 2018 Task 3 | 5 | 25.73 | 48.00 | 50.53 | 52.00 | 42.67 | 45.33 |
| ChestX | 1 | 23.47 | 24.40 | 24.53 | 23.07 | 23.07 | 22.67 |
| ChestX | 5 | 20.27 | 25.60 | 26.27 | 25.20 | 22.67 | 23.87 |

### After joint support adaptation

Accuracy %, ten episodes per condition. These are fixed descriptors evaluated separately; no checkpoint/stage selection is performed.

| Dataset | Shot | B0 | B1 | B2 | B3 | B4 | B5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CropDiseases | 1 | 83.33 | 78.80 | 84.67 | 84.40 | 69.47 | 78.67 |
| CropDiseases | 5 | 95.73 | 95.20 | 96.13 | 95.73 | 93.73 | 94.93 |
| EuroSAT RGB | 1 | 77.33 | 77.60 | 77.73 | 76.53 | 70.53 | 76.13 |
| EuroSAT RGB | 5 | 93.33 | 91.87 | 90.80 | 90.93 | 90.27 | 91.07 |
| ISIC 2018 Task 3 | 1 | 34.27 | 32.00 | 33.87 | 34.13 | 28.40 | 30.93 |
| ISIC 2018 Task 3 | 5 | 56.13 | 51.87 | 52.53 | 52.80 | 50.80 | 51.87 |
| ChestX | 1 | 22.27 | 22.67 | 22.80 | 23.47 | 21.07 | 23.73 |
| ChestX | 5 | 24.27 | 24.27 | 23.47 | 24.13 | 21.60 | 25.07 |

### Fixed fusion after adaptation

The paired interval is the declared descriptive normal 95% half-width; n=10 episodes per row.

| Dataset | Shot | Baseline | Attribute fusion | Covariance fusion | Organization fusion | Shuffled fusion | Random graph fusion | Organization gain pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CropDiseases | 1 | 83.33 | 84.13 | 85.60 | 85.73 | 82.27 | 84.53 | +2.40 ± 2.12 |
| CropDiseases | 5 | 95.73 | 95.73 | 96.00 | 96.13 | 96.27 | 95.60 | +0.40 ± 0.53 |
| EuroSAT RGB | 1 | 77.33 | 78.53 | 78.27 | 78.93 | 77.07 | 78.53 | +1.60 ± 2.24 |
| EuroSAT RGB | 5 | 93.33 | 92.67 | 92.80 | 92.40 | 92.40 | 92.80 | -0.93 ± 1.11 |
| ISIC 2018 Task 3 | 1 | 34.27 | 32.93 | 33.73 | 34.53 | 31.60 | 33.60 | +0.27 ± 2.05 |
| ISIC 2018 Task 3 | 5 | 56.13 | 55.20 | 55.20 | 54.93 | 56.13 | 56.00 | -1.20 ± 1.63 |
| ChestX | 1 | 22.27 | 22.40 | 22.27 | 21.87 | 22.67 | 22.53 | -0.40 ± 2.09 |
| ChestX | 5 | 24.27 | 22.00 | 22.67 | 24.00 | 22.27 | 24.93 | -0.27 ± 1.42 |

### Interpretation

Organization is detectable: after adaptation B3 exceeds spatially shuffled B4 in all eight condition means, by 4.53 pp in the descriptive eight-condition macro average. In CropDiseases 1-shot the paired difference is +14.93 ± 2.45 pp, versus +5.73 ± 2.59 pp against the random graph. That does not imply all relations are discriminative or causally meaningful.

Evidence beyond simple statistics is much weaker. Adapted standalone B1/B2/B3 averages are 59.28/60.25/60.27%; organization has essentially the same macro accuracy as covariance. B3 beats B1 in five of eight condition means but is below it in EuroSAT RGB 1/5-shot and ChestX 5-shot. Initial B1/B2/B3 averages are 57.33/58.57/58.70%; the large gains over the unadapted native readout (34.15%) are mostly already available from B1.

Final fusion does not produce the intended substantial cross-domain gains. Adapted baseline is 60.83%; organization fusion 61.07%, attribute fusion 60.45%, covariance fusion 60.82%, shuffled fusion 60.08%, and random-graph fusion 61.07%. Organization fusion corrects 172 baseline errors but harms 158 correct predictions: only 14 net corrections among 6000 queries. Its gain over baseline is positive in four conditions and negative in four; only CropDiseases 1-shot has a descriptive paired normal interval entirely above zero. Multiple conditions/methods are reported without a multiple-comparison significance claim.

The strongest supported conclusion is that internal relation statistics can contain label information, while this fixed prototype-and-fusion rule does not show a reliable increment over the adapted baseline or over simpler second-order statistics. The proposed cross-class evidence-consistency classifier has not been implemented or validated by this pilot. Neither this descriptor nor these results establish novelty or a four-domain paper result.
