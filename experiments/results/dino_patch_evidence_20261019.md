# Local DINO reconstruction beyond global evidence

The fixed local reconstruction pilot **fails its continuation gate**. On eight existing development tasks, native plus global DINO reaches **71.00%**; adding local reconstruction with fixed weights reaches **70.83%**, a difference of **-0.167 percentage points, paired 95% CI [-1.000, 0.667]**. The matched mean-collapsed reconstruction control reaches 70.67%; the primary exceeds it by only **+0.167 pp [0.000, 0.333]**. Stop this fixed local readout without a layer, rank, penalty or fusion sweep.

This does not establish that DINO local descriptors lack all useful information. It shows that this particular untrained reconstruction readout has no established incremental classification benefit over the already useful global fusion. The previously audited 72-task DINO and Qwen gains remain unchanged.

## Protocol and controls

Reuse episodes 0–1 of CropDiseases, EuroSAT RGB, ISIC 2018 Task 3, and ChestX: eight development tasks, each 5-way 5-shot with 25 support and 75 queries. These tasks have been repeatedly observed and are not independent confirmation. No new native training or query-label selection.

The native baseline is the archived 100-step joint CoOp plus both-encoder LoRA model, SDR disabled. The imported code also contains SDR. Frozen DINOv3-B uses the same existing weights, timm 1.0.22, float32 evaluation, rounded RoPE periods and 224px view as its positive global control. Preprocessing remains square bilinear resize 257, center crop 224 and ImageNet normalization. No augmentations, new input pixels, layer choices, segmentation masks or object annotations are added.

Extract final normalized patch tokens after excluding CLS and four registers. A fixed nonoverlapping 2-by-2 average reduces the 14-by-14 grid to 49 descriptors of dimension 768. Retain the native global mean and CLS outputs for exact archive checks. Each descriptor is unit-normalized in float64 before readout.

For each class, collect its five support images' local descriptors into S and use a fixed FRN-style ridge reconstruction. Set rho = 1 and lambda = `||S||_F^2 / d`, which equals n/d on unit rows and preserves support-duplication invariance. Class scores are negative average patch reconstruction errors. The class basis depends only on support; queries are independently projected through that fixed basis. No backbone, regularizer, reconstruction scale or temperature is learned.

The primary score is `0.5 N(native) + 0.25 N(global DINO ridge) + 0.25 N(local reconstruction)`, where N centers and L2-normalizes a five-class score vector per image. Its principal controls keep those weights fixed and replace local reconstruction with:

- Reconstruction after replacing all unit local descriptors by their per-image mean, deleting within-image variation while preserving the exact mean in the readout's input space.
- Ordinary ridge on that mean of unit local descriptors.
- Reconstruction using the original global image feature vectors only.

The collapsed reconstruction can be evaluated as one vector per image: repeating it 49 times yields the same result under the duplication-invariant regularizer. This is a statistical feature control, not a physical image intervention. Patch-set reconstruction is invariant to token ordering, so no spatial-role correspondence is claimed.

## Outcomes

| Readout | CropDiseases | EuroSAT RGB | ISIC 2018 Task 3 | ChestX | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native joint | 98.00 | 92.67 | 60.67 | 20.00 | 67.83 |
| Native + global DINO | 98.67 | 94.67 | 67.33 | 23.33 | 71.00 |
| Native + Qwen, archived | 98.67 | 95.33 | 65.33 | 26.00 | 71.33 |
| Primary, adding local reconstruction | 98.67 | 94.67 | 64.67 | 25.33 | 70.83 |
| Matched mean-collapsed reconstruction | 98.67 | 94.67 | 64.00 | 25.33 | 70.67 |
| Matched mean-of-unit-patches ridge | 98.67 | 94.67 | 67.33 | 23.33 | 71.00 |
| Matched original-global reconstruction | 98.67 | 94.67 | 64.00 | 25.33 | 70.67 |

Accuracies are percentages. The primary-minus-global-fusion domain differences are 0.000, 0.000, -2.667 and +2.000 pp. Only one domain improves, and the ISIC 2018 Task 3 loss exceeds the prespecified -1 pp floor. The primary also trails Qwen fusion by **-0.500 pp [-1.167, 0.167]**.

Local reconstruction alone has a higher development point estimate than global ridge, 67.50% versus 65.67%. Native-plus-local without the global DINO branch reaches 68.83%. These descriptive alternatives are not promoted after seeing queries. A stronger standalone score does not necessarily provide additional useful corrections to an existing fusion.

The primary improves over native by +3.000 pp [2.333, 3.667], but this is insufficient: it does not beat the existing global DINO or Qwen controls, and fails the required local-versus-mean controls. Intervals use 4,000 paired stratified bootstrap draws, two episodes per domain, seed 83556. Such small development intervals can be narrow or degenerate; they do not justify a four-domain paper claim.

## Literature and interpretation

[SubspaceAD, CVPR 2026](https://arxiv.org/html/2602.23013v1) motivates modeling normal patch variation but uses a substantially different one-class setting, larger DINOv2 model, middle layers, high resolution and rotations. Its limitations include background variability and structural anomalies. [FastRef, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_FastRef_Fast_Prototype_Refinement_for_Few-shot_Industrial_Anomaly_Detection_CVPR_2026_paper.pdf) warns that query-based reconstruction can preserve anomalous content and adds transport regularization. Neither result supplies a five-way classification or semantic-role guarantee here.

[FRN, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Wertheimer_Few-Shot_Classification_With_Feature_Map_Reconstruction_Networks_CVPR_2021_paper.pdf) is the direct historical antecedent for class feature-map reconstruction. It trains the feature extractor and reconstruction parameters; this fixed frozen-DINO diagnostic is not a reproduction of trained FRN. Reading scope, primary PDF hashes and transfer limits are in `docs/literature/dino_patch_evidence_20261019.json`.

The result does not support the assumption that replacing whole-image comparison with this local-set reconstruction automatically adds useful discrimination. It does not refute all local information, intermediate layers or source-trained comparison models. Preserve the stronger global-evidence controls rather than attributing the native-baseline improvement to a new local mechanism.

## Verification and resources

Config `experiments/configs/dino_patch_evidence.json`; run `experiments/runs/20261019T150358_980830Z_dino_patch_evidence`; curated per-episode results `dino_patch_evidence_20261019.json`. Commit `751a9e11c68ae78d0b21a3152495f04ae60ba92a`, actual dirty diff, complete commands, CPU/GPU environments, model/data hashes and source snapshots retained. Raw data and imported baseline files remain unchanged.

Global mean and CLS outputs for all 800 assignments reproduce the archive bit-exactly. Four domain smoke forwards are repeatable, and independent NumPy pooling agrees with all extracted 2-by-2 descriptor pools, maximum error zero. Synthetic tests cover primal/dual reconstruction, support duplication, collapsed-mean repetition, patch permutation, query independence and equal-mean/different-distribution discrimination.

Independent CPU dual reconstruction verifies all eight tasks' local and mean-only scores, predictions, intervals and gates, maximum score error **3.33e-12**. It reconstructs all **108 input batches** and checks raw image/crop hashes. GPU 5, RTX 3090: **35.5089 s**, peak reserved **484,442,112 bytes (0.451 GiB)**, below the 180-second/5-GiB cap. Model hash before and after `4d901008669ae8ae80173c5a05257790b4cf6ef3e81ac2877845f3f6ad773b31`. CPU preparation 3.3520 s, analysis 7.8445 s and audit 18.5474 s, total **29.7439 s**, within 360 s. No new neural fits or model downloads.
