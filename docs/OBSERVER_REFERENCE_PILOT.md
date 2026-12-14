# DINOv3 and SAM 2.1 reference observation pilot

Authorized 2026-10-14. Read docs/EXPERIMENT_RULES.md. This experiment freezes the observation policy before inference. It preserves the imported CoOp/LoRA/SDR code, target indices and manifests. It measures observation feasibility, not classification accuracy or learned rules. No query image is loaded and no model is trained.

## Fixed sample and resource budget

Use episode 0 of the existing seed-0 five-shot manifest for CropDiseases, EuroSAT RGB, ISIC 2018 Task 3 and ChestX. Take support positions 0 and 1 of each of its five classes: 10 images per dataset, 40 total. Smoke takes only the first image per dataset, four total. Full observations use the original and horizontally flipped image plus one exact repeated image per dataset. This geometric probe checks measurement repeatability; it is not a classification feature based on augmentation responses. These inspected development images must be excluded from subsequent confirmatory evaluation if they inform design changes.

Bound execution to one GPU, two CPU threads, 300 seconds for smoke and 1800 seconds for the full panel. Stop above 8 GiB allocated GPU memory. Weight downloads are bounded to 800 MB total; setup is separate from inference time. The configuration records all numerical settings. No hyperparameter sweep or target-wide unlabeled adaptation.

## Model provenance and image access

DINOv3-B/16 is the timm-published LVD-1689M distilled model, pinned by repository revision and published safetensors SHA256. Mirror transport may be used for the same public file; hash validation is mandatory. This is not a substitution with DINOv2. The timm model card documents zero QKV bias removal and RoPE buffer differences; round RoPE periods through bfloat16 as documented, and declare that independent parity with the inaccessible original Meta artifact has not been verified.

SAM 2.1 uses the official Hiera-B+ checkpoint and pinned official source. A separate environment inherits the installed PyTorch but overrides small packages locally. The original environment is not upgraded. Record the actual dependency list. Disable optional connected-component CUDA extension, hole/sprinkle correction and mask cleanup to avoid unavailable extension behavior; declare those settings. Neural weights stay frozen, model evaluation mode, float32 inference, no autocast or video memory.

Both observers see the full image. DINO uses a 224 by 224 stretch, RGB and ImageNet normalization; this is an explicitly declared dense descriptor diagnostic, not original-model preprocessing parity. SAM uses its documented 1024 resize internally. Property measurements use an aspect-preserving resize capped at 256 on the long side. Record native sizes and grayscale-to-RGB conversion. High-resolution SAM access and dense extra features prevent comparison to baseline accuracy in this pilot. Upsampling EuroSAT RGB does not create finer real details.

## Candidate references and measurements

SAM automatic proposals use an 8 by 8 point grid, no crop pyramid, predicted-IoU 0.8, stability 0.9 and box NMS 0.7. Retain areas in [0.03, 0.9] of the image, sort by predicted-IoU times stability and keep at most 12. An image with no proposal remains a failure; do not relax thresholds or use an oracle box. The fixed low-cost proposal policy is not optimized or calibrated for the target domains.

Represent a mask by the normalized average of DINO patch descriptors covered by it. A candidate with no covered patch receives no descriptor. Within each dataset find a shared medoid: each candidate's score is its average best cosine match in the other images. Each image has equal weight, so class balance follows the fixed panel. Freeze that reference and select one candidate per original/flip/repeat observation by maximum descriptor similarity. This is an explicit appearance-based provisional correspondence baseline, not a claim that structure and attribute have already been separated. A repeating background can win; retaining and inspecting that failure is part of the experiment.

Properties are mean normalized luminance inside minus the adjacent outside ring, mean image edge energy inside minus that ring, and region area divided by image area. The ring is a five-pixel dilation at the measurement resolution. Insufficient ring or empty regions yield missing measurements, not substituted zero values. These are image measurements, not physical density, healthy tissue or clinical attributes. Also compute values under one-step erosion/dilation to quantify localization sensitivity.

## Verification and interpretation

Validate indices/manifests, exact support assignments, file and decoded-image hashes, image decoding and distinctness before model forwards. Verify checkpoint loading without missing/unexpected keys, finite patch tokens/masks/attributes, frozen weights and eval mode. Record all exceptions and failures. Smoke must finish successfully before the panel starts.

For horizontal flips map masks back and report selected-mask IoU, per-attribute absolute drift and relative-to-observed-cross-image-spread drift where the denominator is nonzero. Independently use the original mask flipped without relocalization to check geometric invariance of the arithmetic. Best-overlap candidate IoU is only an oracle geometric proposal diagnostic; it must not choose the primary match. Exact repeats report descriptor/selection/measurement agreement. Morphology probes report measurement ranges. Do not fit acceptance thresholds from target outcomes.

Save every original/flip/repeat selection, medoid scores, patch features, retained masks, measurements and absent observations. Record metadata for all proposals returned by the fixed SAM generator and counts at area filtering and descriptor pooling. Point-grid/quality rejection inside SAM is not replayed from raw network logits. Display all selected references in image panels and inspect whether the role is actually common: leaf, lesion, meaningful scene region or chest structure. Qualitative review can reject obviously wrong roles but cannot certify localization accuracy without independent annotations. Report numerical repeatability separately from semantic correctness; high cosine/IoU alone cannot establish a useful class-pair rule.

Archive code/config/protocol, Git commit and dirty diff, model/source/data/manifest hashes, commands, seeds, environment, GPU selection, runtime, memory and all per-image outputs. Independent arithmetic replay verifies selection, image measurements and reported metrics from saved observations without importing the runner. Curate small summaries only; no raw images, weights, vendor code, caches or generated logs enter Git. A successful panel supplies evidence to investigate rule construction, not evidence of classification improvement.

## Preparation provenance

The exact DINOv3 safetensors file is the [timm release](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m), revision c6a5fb7d12bbd3cf3b0079253141c3332aaed7da, 342579728 bytes, SHA256 1f9ed8a2378d65e24bb710ba522ac9fa7be4e036d7aefb4384ce022833926332. Transport used the public hf-mirror endpoint for the pinned revision after origin/proxy connection failures. Direct, resumed download completed and matched the release SHA256. No gated account registration, contact sharing or model substitution occurred. The original Meta-format artifact was not available for an independent forward comparison.

SAM 2.1 Hiera-B+ was downloaded from https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt, 323606802 bytes, recorded SHA256 a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5. This digest is locally recorded, not a claim of a separately publisher-signed digest. Official SAM source is pinned to 2b90b9f5ceec907a1c18123530e92e794ad901a4. The two final checkpoints total 666186530 bytes, within the 800 MB weight budget.

The .venv-observer environment was created with the cdfsl Python's venv --system-site-packages. requirements-observer.txt records the six local overlays; pip installation left timm 1.0.15 in the baseline environment unchanged. SAM was installed editable from the pinned source with SAM2_BUILD_CUDA=0, --no-deps and --no-build-isolation. Actual package inventories are archived in the executed runs.

Read-only preparation decoded and hashed all 40 fixed support images, verified support/query disjointness and checked independent morphology/measurement arithmetic on five deterministic generated arrays. This is a data/arithmetic check, distinct from pretrained model inference. An additional SAM-only setup check on the four smoke images completed in 5.01 seconds with peak allocated memory 0.927 GiB; it is not the combined observation result. The combined smoke uses self-reference within each dataset because it has only one image per dataset; it cannot establish cross-image common roles.

## Completed observation results

The combined four-image smoke completed in 15.71 seconds with 12 original/flip/repeat observations and passed independent arithmetic replay. The initial 40-image panel completed in 50.00 seconds. An instrumentation-only rerun added proposal-filter counts and enlarged low-resolution visual panels; it completed in 49.91 seconds. Both panels used physical GPU 6 (RTX 3090), peaked at 1.3113 GiB allocated, loaded zero query images and performed no training. All 84 saved array caches, selected regions, attributes and summary values were exactly identical across the two panel runs. No selection thresholds or model policies were changed after viewing outcomes.

Independent replay passed for all 84 cache records and the 56 retained original/flip/repeat selections with usable descriptors. The four tested exact repeats had selected-mask IoU 1 and zero attribute drift. Fixed-mask flip arithmetic passed. These checks establish procedural repeatability, not correct semantic localization.

| Identifier | Original images with retained candidate | Images with original and flip candidate | Median selected-mask flip IoU |
| --- | ---: | ---: | ---: |
| CropDiseases | 10 / 10 | 10 | 0.9922 |
| EuroSAT RGB | 5 / 10 | 4 | 0.4893 |
| ISIC 2018 Task 3 | 3 / 10 | 3 | 0.9579 |
| ChestX | 7 / 10 | 7 | 0.9696 |

IoU is computed against the mapped-back selection from the same horizontally flipped image, not an independent anatomical/lesion annotation. Medians are conditional on retained pairs and conceal failures: ISIC row 26 has IoU 0.00408, and ChestX row 30 has IoU 0. The 15 missing original observations all had one or more SAM-returned proposals but none passed the frozen area filter. Thus this is failure of the specified sparse-grid/quality/area/descriptor pipeline, not proof of no possible SAM mask. No threshold relaxation was evaluated.

Median absolute attribute drift, in order luminance contrast, edge contrast, area fraction:

| Identifier | Luminance | Edge energy | Area fraction |
| --- | ---: | ---: | ---: |
| CropDiseases | 0.002755 | 0.001107 | 0.000465 |
| EuroSAT RGB | 0.009353 | 0.002675 | 0.028687 |
| ISIC 2018 Task 3 | 0.055663 | 0.003248 | 0.002014 |
| ChestX | 0.004484 | 0.001252 | 0.000275 |

Relative to observed cross-image standard deviation, these medians are [0.0151, 0.0299, 0.0036], [0.1520, 0.1811, 0.0986], [1.5351, 0.6799, 0.0370], and [0.0644, 0.0841, 0.0738], respectively. Spread mixes classes and has only 3-10 retained original images; these ratios are descriptive, not independent reliability estimates or selected acceptance thresholds. Morphology erosion-to-dilation median luminance ranges are 0.06456, 0.01250, 0.05122 and 0.06390 respectively. Adjacent-ring measurements can therefore remain localization-sensitive even where flip drift is small.

Qualitative inspection covered all 40 panel images. CropDiseases has six plausible coarse full-leaf carriers, three partial leaf selections and one wrong backdrop selection. These are informal visual categories, not a localization-accuracy measurement. The wrong backdrop in row 2 is itself flip-stable (IoU 0.9963), illustrating that reproducibility does not identify the right object. EuroSAT RGB mixes field strips and edge regions without established common roles. Three ISIC original masks overlap visually apparent lesions, but one flip switches to surrounding skin/background. All seven selected ChestX regions are frame/corner background rather than the intended lungs or heart; no reliable anatomical reference is established.

ISIC row 26 switches luminance contrast from -0.24328 to +0.28307 after the selected object changes. Row 20 keeps high overlap (0.95795) yet its luminance contrast changes by 0.05566; its eroded/dilated measurements range from -0.23787 to -0.33747. This separates catastrophic role switching from sensitivity of a thin reference ring. These are image-level observations, not clinical judgments.

The current unanchored common-medoid pipeline does not establish reliable shared references across the four targets. Leaf observations supply limited coarse feasibility evidence; medical and scene references need explicit role validation. Small drift on wrong backgrounds must not be promoted into a class-pair rule. No classifier, query accuracy or causal explanation of earlier rule failures was tested. This result constrains this particular observer policy and reference construction, not all possible uses of DINOv3 or SAM 2.1.

Curated results: experiments/results/observer_reference_pilot_20261014.json. Initial run: experiments/runs/20261014T025122_704407Z_observer_reference. Instrumented run: experiments/runs/20261014T025432_364402Z_observer_reference. Per-image visual notes are in visual_review.json and all original/flip/repeat arrays and candidate metadata remain archived. Base Git commit 751a9e11c68ae78d0b21a3152495f04ae60ba92a, with dirty snapshots. Executed runner SHA256 cdaa36cac8371de2f20b3b5069762e11cab2a8049c800c62fce41b4eaee6f01e; independent auditor 39f475573549431c5b06e277ad97524944e0047692388aba32d74343d7fd1d1c; config 1511055272b87522124c03dab8d00803b0050b88cfa66a13ca47fa999781696e. Actual interpreter, driver, dependency inventory, checkpoints and data/manifest hashes are in metadata.json and the curated ledger.

Commands used for combined smoke, full panels and independent replay:

```bash
env -u LD_LIBRARY_PATH -u CUDA_HOME -u CUDA_PATH CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 300 .venv-observer/bin/python scripts/run_observer_reference_pilot.py --smoke
env -u LD_LIBRARY_PATH -u CUDA_HOME -u CUDA_PATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 180 .venv-observer/bin/python scripts/audit_observer_reference_pilot.py experiments/runs/20261014T025008_700311Z_observer_reference_smoke
env -u LD_LIBRARY_PATH -u CUDA_HOME -u CUDA_PATH CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 1800 .venv-observer/bin/python scripts/run_observer_reference_pilot.py
env -u LD_LIBRARY_PATH -u CUDA_HOME -u CUDA_PATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 180 .venv-observer/bin/python scripts/audit_observer_reference_pilot.py experiments/runs/20261014T025122_704407Z_observer_reference
# Same inference command after instrumentation-only change, with a new run directory.
env -u LD_LIBRARY_PATH -u CUDA_HOME -u CUDA_PATH CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 1800 .venv-observer/bin/python scripts/run_observer_reference_pilot.py
env -u LD_LIBRARY_PATH -u CUDA_HOME -u CUDA_PATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 180 .venv-observer/bin/python scripts/audit_observer_reference_pilot.py experiments/runs/20261014T025432_364402Z_observer_reference
```
