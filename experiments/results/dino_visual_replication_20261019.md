# DINO visual evidence replication with matched score fusion

The fixed DINOv3 default-mean fusion passes its continuation gate on 72 analysis episodes: native joint CoOp+LoRA rises from **65.87% to 67.41%**, a gain of **1.537 percentage points, paired 95% CI [0.833, 2.222]**. The matched frozen-CLIP fusion is 65.80%; DINO improves over it by **1.611 pp [0.833, 2.389]**. Independent input and readout replay passed.

This establishes complementary evidence from another frozen visual encoder. The earlier DINO concatenation failure remains valid for its original setting, but cannot justify discarding DINO as an evidence source. The result does not demonstrate a new comparison algorithm or isolate a language-reasoning advantage in Qwen.

## Fixed comparison

Reuse the exact 5-way 5-shot assignments and native 100-step CoOp plus both-encoder LoRA fits, with SDR disabled. The imported baseline also contains SDR; no imported code or model behavior was changed. Each task has 25 support and 75 query images. Episodes 2–19 per dataset give 72 analysis tasks and 5,400 query assignments; old episodes 0–1 remain descriptive and do not enter gates. These assignments were previously evaluated with the baseline and other methods: this is a new observer/readout combination on existing tasks, not an untouched-image or patient-disjoint confirmation set.

DINOv3-B uses the existing distilled LVD1689M weights with pinned revision and SHA256, timm 1.0.22 and frozen float32 inference. Match the old 224px RGB view exactly: bilinear resize to 257 square, center crop 224, then ImageNet normalization. The default patch-average head excludes CLS and four register tokens; it fixes the primary. CLS is retained only as a descriptive control, without outcome-based promotion. These settings differ from the model's default 256px preprocessing. The second encoder and its pretraining are additional resources.

Use the same readout as the successful frozen-Qwen control: float64 feature unit normalization, support-only centering/RMS, balanced ridge lambda 1, then equal averaging of individually class-centered L2-normalized scores with native logits. No new neural fitting, model download, query batch statistics, query-label selection or transductive adaptation.

## Results

| Dataset | Native joint (%) | + frozen CLIP (%) | + DINO mean (%) | DINO gain (pp) | + Qwen visual mean (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CropDiseases | 94.67 | 95.11 | 96.52 | +1.85 | 96.15 |
| EuroSAT RGB | 93.70 | 93.48 | 94.59 | +0.89 | 94.30 |
| ISIC 2018 Task 3 | 50.30 | 50.37 | 52.30 | +2.00 | 54.44 |
| ChestX | 24.81 | 24.22 | 26.22 | +1.41 | 27.19 |
| Equal-domain mean | 65.87 | 65.80 | 67.41 | +1.54 | 68.02 |

All registered conditions pass: at least +1 pp over native and +0.5 pp over matched frozen CLIP, both paired interval lower bounds positive, at least three positive domains and no domain below -1 pp. There is one fixed primary; no pooling, head or coefficient was selected on outcomes. Bootstrap uses 4,000 paired draws stratified over 18 episodes per domain, seed 83536.

All four domain point estimates are positive, but this is **not four individually significant gains**. Additional descriptive domain intervals using those same bootstrap draws are CropDiseases [0.815, 2.963], EuroSAT RGB [0.000, 1.778], ISIC 2018 Task 3 [0.296, 3.631], and ChestX [-0.222, 2.963] pp. These were recorded after primary analysis in the run's `descriptive_scope.json`; they neither alter gates nor constitute a new confirmation.

DINO-minus-Qwen fusion is **-0.611 pp [-1.537, 0.278]**. The interval does not establish either equality or Qwen superiority. Their architecture, capacity, precision and pretraining differ. Language layers do not run in either frozen visual-feature extraction, so these results cannot identify a language reasoning mechanism.

| Additional fixed control | Accuracy (%) |
| --- | ---: |
| DINO mean ridge alone | 65.41 |
| DINO CLS ridge alone | 65.76 |
| Native + DINO CLS, descriptive | 67.74 |
| Adapted CLIP + DINO mean, joint feature-kernel ridge | 66.72 |
| Separate image-ridge heads, normalized late scores | 67.48 |

The primary improves over the matched joint feature-kernel readout by +0.685 pp [0.074, 1.296], and differs from separate image-ridge heads by -0.074 pp [-0.278, 0.111]. These do not reopen the rejected adaptation-specific suppression hypothesis; joint-fit penalties and component normalization require their own controls. They show why the earlier concatenation alone was an insufficient observer test.

## Complementarity and research implications

DINO fusion corrects 246 native errors while breaking 163 correct predictions, net 83 of 5,400 assignments. Qwen corrects 284 and breaks 168. The two fusions both correct 129 native errors; 117 are corrected only by DINO and 155 only by Qwen. These are descriptive outcome sets, not a deployable oracle or a support-only method for deciding which observer to trust.

The useful revised finding is that independent pretrained visual evidence can improve the adapted baseline even when the observer alone is weaker. This effect appears with both the DINO and Qwen visual towers; it does not require a new source-trained comparison network. Any future comparison method must beat these matched ordinary readouts before attributing gains to support-derived rules or local semantic correspondence. Generic frozen-feature ridge and late fusion remain established techniques, not the paper contribution.

New focused readings are recorded in `docs/literature/observer_identity_20261019.json`: [Your Dissimilarities Define You, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Katsikas_Your_Dissimilarities_Define_You_Complementary_Learning_Exploiting_Class_Diversities_CVPR_2026_paper.pdf) already shapes wrong-class relationships through complementary supervision. [Seeing Clearly, Reasoning Confidently, CVPR 2026](https://arxiv.org/html/2602.19615v1) learns rare-object visual enhancement using object crops and QA supervision. Those findings motivate distinguishing available evidence from a reliable measurement or integration mechanism; their additional supervision is not supplied by our 25 support labels.

## Verification and resources

Config `experiments/configs/dino_visual_replication.json`; run `experiments/runs/20261019T142946_605948Z_dino_visual_replication`; curated per-episode results `dino_visual_replication_20261019.json`. Git commit `751a9e11c68ae78d0b21a3152495f04ae60ba92a`, actual dirty diff, complete commands, CPU/GPU environments, model/data/manifests and all source snapshots/hashes retained.

Four domain smoke batches reproduce archived CLS and mean outputs bit-exactly, including repeated forwards and native pool identity. Eight old feature files are copied unchanged; 72 new task feature banks are computed without adaptation. Independent PIL/NumPy reconstruction verifies all 940 input batches and raw image/crop hashes. Independent primal SVD verifies all 80 score banks, predictions, correction counts, paired intervals and gates, maximum error **1.75e-14**. Native/Qwen/frozen-CLIP controls reproduce the archive exactly; imported baseline hashes remain unchanged.

GPU 5, RTX 3090: **151.7374 s**, peak reserved **484,442,112 bytes (0.451 GiB)**, within the fixed 300-second/5-GiB cap. Model hash before and after: `4d901008669ae8ae80173c5a05257790b4cf6ef3e81ac2877845f3f6ad773b31`. CPU preparation 11.3222 s, analysis 3.1434 s and independent audit 99.6457 s, total **114.1112 s**, plus the separately recorded subsecond descriptive interval calculation, within 300 s. No new neural fits or model downloads. DINO inference uses the archived observer environment; CPU calculations use the existing cdfsl environment.
