# Support changes versus training-seed changes in the joint baseline

Authorized2026-10-15. Read docs/EXPERIMENT_RULES.md. Preserve imported baseline (CoOp, LoRA, SDR), original data/indices/manifests and previous runs. Active baseline is joint CoOp+LoRA, SDR disabled, LoRA in both encoders; official CLIP ViT-B/16 initialization, no source-domain checkpoint. All training settings match scripts/compare_adaptation.py: rank16, alpha8, q/k/v all layers, dropout0.25; CoOp SGD lr0.002/momentum0.9/weight_decay0.0005 and LoRA AdamW lr0.0002; full25 support batch,100steps, deterministic257-square resize/224crop preprocessing. The imported training-only first-visual-block entropy scaling remains active.

Freeze experiments/configs/support_seed_diagnostic.json before any new optimization. For each of CropDiseases, EuroSAT RGB, ISIC 2018 Task 3 and ChestX, retain classes, support A and all75query images from manifest seed0/episodes0and1. Sample two additional same-class supports B/C, five images/class, seed1850, excluding A/query and one another. Every task has150distinct images:75support plus75query. These are reused image-level development tasks, not new untouched or patient-disjoint target tests. Other support groups are privileged labeled diagnostic evaluation sets, never additional training labels for a condition.

Eight tasks and five conditions/task: A/seed0, B/seed0, C/seed0, A/seed1, A/seed2. Initialization seed=1000000*training_seed+episode_id; optimizer RNG seed adds100000000. Support contrast keeps initialization, dropout and order RNG fixed; seed contrast combines their changes at fixed support. Rebuild model and optimizers for every condition. This anchored design shares A/seed0 and does not estimate support-by-seed interactions. Query assignment, prompt class order and evaluation order are identical. Verify initial functions agree across conditions; LoRA random factors may differ while zero-initialized effective updates leave the initial function unchanged.

For each fresh model, save initial and final logits on A/B/C/query (labels never passed at evaluation), training metadata and initial/trained parameter hashes. Snapshot LoRA only in unmerged train mode. Verify frozen parameters remain exact before final eval merges. No checkpoint/query-based selection, data augmentation, unlabeled target fitting, query-conditioned remedy, mask or new comparison module.

Primary diagnostics: class-center each final-minus-initial logit vector; compare unbiased across-condition variance averaged over fixed query images/classes for the three supports versus three seeds. Also compare mean pairwise prediction disagreement (three pairs each). These represent sensitivity, not evidence of wrong decisions. Reporting-only transfer outcomes: accuracy, CE and correct-minus-initial-strongest-wrong margin gains on own support, the other two support groups and query; corrected/harmed query counts relative to initialization. The initial wrong rival remains fixed when measuring a margin change. Do not interpret a rotating rival or training-mode logits as independent predictive evidence.

Task-level summaries and every individual condition remain available. Report4000-bootstrap95% intervals, stratified by dataset with tasks as clusters, seed1860, plus descriptive task-normal paired intervals. With two tasks/domain these intervals are weak development evidence. No deployed uncertainty/rule predictor is fitted from query outcomes.

Predeclared continue gate: support variance exceeds seed variance in at least6/8tasks and pooled stratified-bootstrap lower95% endpoint of support-minus-seed variance is positive; at least two domains each contain at least one condition with positive own-support margin change, negative held-support margin change and negative query margin change. This operational gate is not a theorem. If unmet, do not launch a stability loss or another comparison module. A positive result would still require evidence that harmful updates are identifiable from allowed support/source information.

Budget: one shared GPU, at most5GiB allocation, choose an already free device with>=6GiB free. Forty formal100-step fits total,2700seconds maximum; real-image3-step smoke240seconds, CPU independent audit180seconds. No other process stopped, no automatic hyperparameter/OOM retry or model download. First validate every selected image and data/index audit hash, class order, all within-task disjointness and sampling replay. Smoke uses the actual full-size imported model on real CropDiseases images, verifies finite trainable gradients, both encoder LoRA groups and CoOp participation, exact frozen-state preservation, label-free evaluation and LoRA merge/unmerge restoration. Smoke is implementation evidence only, excluded from the40fits and final accuracy.

Store actual commands, full options/prompts, source/config snapshots, Git commit/dirty state, environment/GPU versions, raw image/index/manifest/weight hashes, assignments, per-condition logits/training losses, per-task metrics, failures, runtime and peak memory. Large artifacts and logs remain ignored; curated result and brief CrossTransformers entry follow completed independent numerical reconstruction.

## Completed results 2026-10-15

All40fits and independent arithmetic audit passed; no failures, substitutions or parameter retries. Every task verifies150disjoint assigned images;1182unique images across the8tasks. All initial functions agree across conditions; same-seed adapter initializations match, and seed changes alter adapter initializations. Every condition has100steps and both encoder LoRA/CoOp updates; frozen state checks pass.

Prediction disagreement is the average fraction of the same75queries receiving different labels across the three pairs of fitted models. It is not an error rate.

| Dataset | Change support disagreement (%) | Change seed disagreement (%) | Task-average score-harm conditions /10 | Classwise score-harm cells /50 |
| --- | ---: | ---: | ---: | ---: |
| CropDiseases | 4.000 | 0.889 | 0 | 0 |
| EuroSAT RGB | 7.111 | 3.333 | 0 | 0 |
| ISIC 2018 Task 3 | 50.000 | 10.889 | 0 | 1 |
| ChestX | 78.444 | 37.556 | 2 | 15 |

Support-induced centered-update variance exceeds seed-induced variance in8/8tasks. Pooled difference0.549917, stratified task-bootstrap95%interval[0.456288,0.643546]; paired task-normal halfwidth0.351966. Pooled prediction disagreement difference21.722pp, bootstrap95%interval[19.167,24.278]pp. All intervals are descriptive, conditional on these reused tasks and three fixed seeds/support draws.

| Dataset | A seed0 query accuracy (%) | B seed0 | C seed0 | A seed1 | A seed2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CropDiseases | 98.000 | 94.000 | 96.667 | 98.667 | 98.000 |
| EuroSAT RGB | 92.667 | 97.333 | 91.333 | 91.333 | 92.000 |
| ISIC 2018 Task 3 | 60.667 | 53.333 | 55.333 | 59.333 | 61.333 |
| ChestX | 20.000 | 28.000 | 20.667 | 20.000 | 24.667 |

These columns are equal-status means across two tasks; none is selected as a better seed or support strategy.

The predeclared task-average margin-harm pattern occurs in only2/40conditions, both ChestX/C/seed0. On episode0, own/held/query margin changes are+4.32270/-0.49762/-0.19534 and query accuracy21.333→20.000. On episode1 the corresponding changes are+4.48019/-0.72839/-0.26441, while query accuracy20.000→21.333. Thus margin harm must not be described as uniform accuracy harm; the second flagged condition improves top1accuracy. The fixed rival is the initial strongest wrong class, not the final strongest wrong class. Query correct/harm counts, CE and all per-condition metrics remain available.

Class-specific reporting identifies1/50cells in ISIC 2018 Task 3 and15/50in ChestX with the score-harm pattern; CropDiseases/EuroSAT RGB have0/50. Cells are dependent and were added as a reporting-only breakdown during training, before any outcome analysis, with a timestamped reporting_addendum.json. They do not replace the task-average primary gate. This avoids concluding that a positive task average excludes localized harm.

Continue gate failed because harmful task-average score transfer appears in one domain, below the required two, despite the clear support sensitivity. Current decision: no stability-loss intervention or new comparator training. The result establishes sensitivity on this panel, not that support variation is intrinsically wrong, that disagreement should be suppressed, or that no useful class-specific transfer issue exists. An acceptable future remedy would still need to identify harmful changes from allowed support/source information.

Smoke13.49s; formal fits1272.93s (21.22minutes); numerical audit3.64s. One RTX3090, visible device6, peak allocation3.248GiB, below5GiB cap. No downloads or changes to imported code. The independent audit reconstructs all three support sets, verifies1182raw image hashes and40condition records, and recomputes classification/CE/margins, sensitivity,4000bootstrap resamples and the failed gate without importing the training or statistics runner. It does not retrain4000optimizer steps.

Canonical run experiments/runs/20261015T114211_297438Z_support_seed_diagnostic. Curated record experiments/results/support_seed_diagnostic_20261015.json. Raw logits, per-class/per-condition results, exact prompts, optimizer defaults, prepared-data audits, source snapshots, all hashes, commands and environment are retained in the ignored run.
