# Adaptation effects on training and genuinely untrained images

Registered 2026-11-05 before this study's outcomes. User authorized detailed
step-by-step observation, no compute upper limit, and use of any GPU.

## Question and claim boundaries

Observe how the imported joint CoOp + LoRA model changes actual images during
adaptation, including whether the changes help unseen images of the same class.
This is a baseline observation study, not a new method or a test of margin/TIR.
The imported architecture and its training-only attention scaling are preserved;
SDR is disabled. It is not vanilla CLIP or a reproduction of a published table.

The fixed config is `experiments/configs/adaptation_image_trajectories.json`.
Eight development tasks are selected by manifest indices 40/41, before outcomes,
two per domain: CropDiseases, EuroSAT RGB, ISIC 2018 Task 3, ChestX. Neither new
episode numbers nor image-level separation establish historical exposure or
patient/lesion independence. These are development diagnostics.

## Fixed comparison

For each task retain its original five classes, 5-shot support A and 15 queries
per class. Draw support B, five other images/class, excluding all A/query images.
Reject duplicate file content and decoded RGB content within each task. Each
fit trains on exactly one support set; the opposite set and query never enter
adaptation, preprocessing selection, optimizers, checkpoint selection or losses.
They are evaluation-only. The extra labels are for diagnosis, not extra training.

Cross two support sets, three training seeds 0/1/2, and three independent fits:
joint (CoOp + both-encoder LoRA), visual LoRA only, and text-side CoOp + LoRA
only. Restore initialization and create fresh optimizers every fit. A/B and
methods share initialization and optimizer seeds for each task/seed. Total:
8 tasks x 2 supports x 3 seeds x 3 modes = 144 fits, 100 updates each.

Retain official CLIP ViT-B/16 weights with recorded SHA256, the existing imported
class phrases, deterministic resize/crop/normalization, original mixed parameter
dtypes/fp16 autocast and full-support batches. CoOp: SGD 0.002, momentum 0.9,
weight decay 0.0005. LoRA: AdamW 0.0002, default weight decay 0.01, rank16,
alpha8/sqrt(rank), dropout0.25, q/k/v all12 layers. Native evaluation scale4.

## Observe every step 0..100

All125 images: native classification logits and raw final image/text embeddings.
The first listed image/class in A, B and Q (15 images, outcome-independent):
CLS embeddings after each of12 visual blocks, at every step. Intermediate
features are used for within-layer movement, not classified with an unrelated
final text projection. No attention image is treated as evidence of causality.

Store training CE before the update separately from post-update evaluation CE.
Record support permutations, gradient norms and parameter-update norms by
visual LoRA, text LoRA and CoOp. Save resumable parameter/optimizer/RNG states
every10 steps, plus the complete observation arrays and actual source hashes.

Native `.eval()` merges LoRA into frozen half-precision weights. Therefore the
observer saves those frozen weights, evaluates using native merged inference,
unmerges and restores exact original values, flags, aux state and random streams.
Before formal fits, verify on real CLIP that observed and unobserved training
have bit-identical losses and full state, and that a resumed update is identical.

## Prespecified descriptive analysis

Report accuracy, CE, true-class probability, confidence/entropy, per-image
predictions and flips for training support, opposite support and fixed query at
all101 states. Trace corrections and harms against step0 and the preceding step;
report both counts and rates conditional on initial correct/incorrect status.
Step100 remains the fixed final endpoint. Never choose a peak-query checkpoint.

Track image/text displacement, class-center/text alignment, class-center gap
between fitted and untrained images, within-class dispersion, and similarity
of class-mean adaptation changes across image roles. An alignment or stability
metric alone does not establish harmful memorization. Compare task/seed/support
heterogeneity and native/image-prototype/fixed-feature-pairing readouts.
Image/text feature-pairing decompositions are conditional algebraic diagnostics,
not independent causal interventions or equivalent to one-side training.

Report all three independent training conditions. A visual-only control freezes
the entire text side; a text-only control freezes the visual side. These are
different from historical LoRA-only (both encoders) and CoOp-only controls.

Only two original task identities/domain are observed. Seeds, support refits,
images and trajectory points are not extra independent tasks. No broad rejection,
equivalence claim, or definitive patient-level generalization follows. Illustrative
query cases are deterministically selected after completion by fixed categories
(corrected, harmed, oscillating, persistent error); they are not fresh evidence.

Preparation, smoke, resume checks, failures and partial outputs remain separate
from scientific results. Do not interpret incomplete arrays. No automatic new
method, loss, sweep or extension follows this study.
