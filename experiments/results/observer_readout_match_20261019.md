# Matched observer readout on eight development tasks

The earlier DINO feature-concatenation failure does not establish absence of complementary DINO evidence. With the same readout as the successful Qwen control, native plus frozen DINOv3 default patch-mean scores reaches **71.00%**, versus native **67.83%** and native plus Qwen **71.33%**. This is a fixed diagnostic on eight previously observed development tasks, not a fresh confirmation or a new fusion method.

| Dataset | Native joint (%) | + frozen CLIP (%) | + DINO mean (%) | + Qwen visual mean (%) |
| --- | ---: | ---: | ---: | ---: |
| CropDiseases | 98.00 | 98.67 | 98.67 | 98.67 |
| EuroSAT RGB | 92.67 | 93.33 | 94.67 | 95.33 |
| ISIC 2018 Task 3 | 60.67 | 62.67 | 67.33 | 65.33 |
| ChestX | 20.00 | 23.33 | 23.33 | 26.00 |
| Equal-domain mean | 67.83 | 69.50 | 71.00 | 71.33 |

All auxiliary readouts use the same float64 unit feature rows, 25-support centering/RMS, balanced ridge lambda 1, per-image centered L2 score normalization and equal fusion with archived native logits. The native model uses 100-step CoOp plus both-encoder LoRA, SDR disabled; the imported code includes SDR too. Raw data, native model fits and assignments remain unchanged. No query batch adaptation or labels in fitting.

DINOv3-B patch mean is the fixed primary because it is the archived model's default head. CLS is a descriptive historical pooling control, not an outcome-selected substitute. DINO uses the original matched 224px image field of view, ImageNet normalization, and archived float32 features; Qwen uses its archived BF16 visual features and 2048-dimensional merger mean. Observer differences still confound architecture, capacity, pretraining and precision.

The primary-minus-native difference is **+3.167 pp, paired 95% CI [2.333, 4.000]**. The difference versus the frozen-CLIP fusion is **+1.500 pp [0.667, 2.333]**. All registered generic-observer continuation conditions pass. Qwen-minus-DINO is only **+0.333 pp [-1.167, 1.833]**, failing the fixed observer-specificity threshold. This does not establish equivalence of the observers, nor isolate the effect of language training.

With the same DINO mean and adapted CLIP banks, an early joint kernel reaches 68.83%; separate image-ridge heads with normalized late scores reach 71.17%. Native-head fusion reaches 71.00%. These are controls rather than a new adaptation-specific suppression claim. The old CLS concatenation result, 68.17%, remains valid for its original preprocessing/readout and was reproduced from the archive.

On 600 query assignments, DINO fusion corrects 30 native errors and breaks 11 correct predictions; Qwen corrects 27 and breaks 6. Fourteen native errors are corrected by both, 16 only by DINO and 13 only by Qwen. These label-based descriptive counts motivate investigation; they are not a deployable support-only selector or grounds for target-query weight tuning.

Statistics use 4,000 paired episode bootstrap draws, two episodes per domain, seed 83526. Such a small development set can give narrow or degenerate intervals and does not support a four-domain paper claim. A larger fixed replication is separately registered in `experiments/configs/dino_visual_replication.json`, with episodes 0–1 excluded from its gates.

Focused reading of [Your Dissimilarities Define You, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Katsikas_Your_Dissimilarities_Define_You_Complementary_Learning_Exploiting_Class_Diversities_CVPR_2026_paper.pdf) shows that explicit wrong-class supervision and class geometry shaping already exist. [Seeing Clearly, Reasoning Confidently, CVPR 2026](https://arxiv.org/html/2602.19615v1) learns class-aware visual enhancement using object crops and QA supervision; frozen VLM weights do not make that procedure training-free. Neither supplies a ready five-shot clinical attribute detector. Reading scope, source hashes and transfer boundaries are in `docs/literature/observer_identity_20261019.json`.

Config `experiments/configs/observer_readout_match.json`; run `experiments/runs/20261019T142457_697241Z_observer_readout_match`; per-episode counts in `observer_readout_match_20261019.json`. Git commit `751a9e11c68ae78d0b21a3152495f04ae60ba92a`, actual dirty diff, environment, commands and parent/data/model/code hashes retained. Independent SVD verifies all eight score banks, predictions, correction counts, bootstrap intervals and gates; maximum error 7.22e-15. CPU preparation 1.5798 s, diagnosis 0.9112 s, audit 1.7044 s: **4.1954 s**, GPU 0, no new neural fits or model downloads. Imported baseline hashes remain unchanged.
