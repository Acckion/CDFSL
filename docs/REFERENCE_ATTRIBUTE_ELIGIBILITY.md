# Reference attribute eligibility diagnostic

2026-10-15. This document preserves the assistant-reference eligibility branch. That branch stopped before classification because provisional reference coverage was insufficient under its fixed complete-support policy. A subsequently discovered author-reference panel now supplies complete ISIC 2018 Task 3 references and an actual classification result; see the reconciliation below. The assistant eligibility counts are not the current overall reference coverage.

## Reconciliation with author references

The shared workspace contains a separately prepared panel at experiments/runs/20261015T052429_401729Z_reference_attribute_panel. Its eight selected class pairs and all 240 assignments match this branch exactly. All 119 distinct ISIC 2018 Task 3 images match HAM10000 author-released lesion masks initialized by a segmentation network and individually approved, corrected or redrawn by a dermatologist. These are privileged diagnostic annotations, not deployed few-shot supervision. The archive SHA256 is d202bafd346e4ce16477575e871bc574528a8d044a0fbf654910ed49224bec7b. Source: https://github.com/ptschandl/HAM10000_dataset and https://www.kaggle.com/datasets/tschandl/ham10000-lesion-segmentations.

An additional cross-check imports no measurement runner, verifies all 239 original image hashes and author-archive mask bytes, reconstructs the 119 measurements including grayscale decoding of six palette masks, independently fits augmented least squares, and reproduces all frozen CLIP predictions using this branch's separately computed feature cache. It also checks support-only selection from the full five-class support cache. The audit passed; report author_reference_crosscheck.json is retained in the canonical run.

| ISIC 2018 Task 3 pair task | Fixed three attributes, ridge (%) | Frozen CLIP support prototypes (%) |
| --- | ---: | ---: |
| Episode 0 | 40 | 60 |
| Episode 1 | 60 | 65 |
| Episode 2 | 35 | 65 |
| Episode 3 | 65 | 60 |
| Mean | 50.0 | 62.5 |

These are four binary 5-shot tasks with 20 query decisions each. Descriptive task-level normal 95% halfwidths are 14.43 and 2.83 percentage points respectively; four tasks cannot support a broad generalization claim. The three attributes remain luminance core-minus-boundary, gradient-magnitude core-minus-boundary, and carrier area fraction. Five-pixel erosion defines coarse geometric roles, not verified clinical roles. Ridge lambda=1, support-only population standardization with floor 1e-6, and an unpenalized intercept were fixed. Target query labels were used for scoring, not choosing masks, attributes or parameters.

Current decision: this fixed attribute/readout implementation has not established predictive value even with author-reviewed references. Do not launch observer interventions. This does not disprove richer semantic rules, nor establish a reference-versus-automatic repair benefit, which remains unmeasured. CropDiseases has 120 published algorithmic segmentation candidates but no independently human-verified reference masks in this panel; its reference attribute accuracy remains unreported. EuroSAT RGB and ChestX were not evaluated. This is a reused image-level development probe, not final 5-way performance or a joint CoOp+LoRA baseline comparison.

The former assistant-only coverage finding below is historical and conditional. It demonstrates uncertainty in that reference-construction procedure, not unavailability of expert references or absence of a lesion boundary. Curated classification record: experiments/results/reference_attribute_decision_20261015.json; reconciliation and command are also attached to experiments/results/reference_attribute_eligibility_20261015.json.

## Fixed panel and provenance

CropDiseases and ISIC 2018 Task 3, manifest episodes 0-3, seed 0, 5-way 5-shot. In each episode choose the closest unordered class pair by frozen official CLIP support-prototype cosine over all five classes. Pair selection reads no query features. Keep all five support images per selected class and the first ten query images per class. Eight pair tasks, 240 image assignments, 239 distinct images, 160 query assignments. No replacements or query-label parameter selection.

Configuration was written before panel review: experiments/configs/reference_attribute_value_pilot.json. The proposed measurements were fixed to carrier area, core-minus-boundary luminance and core-minus-boundary edge energy, with five-pixel operational core/boundary roles. These are not clinical semantic attributes. A missing support reference was declared to make that task unavailable; missing query references remain unavailable. This complete-support requirement itself amplifies missingness and is not an intrinsic requirement of every few-shot classifier.

At the initial assistant-review stage, no independent human or clinical masks had been incorporated into this branch. Every original image was inspected in shuffled contact sheets showing only an opaque ID and dimensions. Class labels and support/query identity were hidden, and no classifier result was computed in that branch. Assistant-drawn boxes were provisional reference eligibility judgements, not ground truth. Existing frozen SAM 2.1 generated candidates for the 160 provisionally boxable assignments, with the repeated image sharing its prompt and candidates. Initial candidate review sheets reveal foreground/background and incomplete-object errors; the remaining mask acceptance review was not completed because the earlier eligibility ceiling already failed. No SAM candidate was promoted to a validated correct reference.

## Eligibility result

| Dataset | Provisionally boxable assignments | Tasks with all ten support references provisionally available | Maximum query coverage under this policy |
| --- | ---: | ---: | ---: |
| CropDiseases | 82/120 | 2/4 | 37/80 |
| ISIC 2018 Task 3 | 78/120 | 0/4 | 0/80 |
| Total | 160/240 | 2/8 | 37/160 = 23.125% |

This ceiling is conditional on this assistant review and the complete-support rule. It is not a bound on what a human expert, another observation definition or a missingness-aware classifier could achieve. Even if every provisional SAM candidate passed subsequent review, it could not reach the predeclared 80% query coverage requirement. Computing accuracy only on the remaining easy subset would not answer the original whole-panel question.

Unresolved cases include cropped leaf surfaces without a visible whole-leaf outline, multiple possible leaves and diffuse/full-frame skin appearances without a confidently identifiable closed boundary. An unresolved reference means the assistant cannot establish this comparison contract; it does not establish biological absence or that an expert could not annotate the image. The examples figure is in the raw run as reference_eligibility_examples.png.

Assistant-branch decision at that stage: stop before fitting an attribute classifier, computing its accuracy, comparing reference-versus-automatic accuracy, or tuning masks/roles/prompts. There is still no estimate of the proposed five-percentage-point reference-replacement benefit. That branch's bottleneck was establishing reference eligibility at the chosen comparison level, compounded by requiring every support reference to be available. Its coverage finding does not establish attribute uselessness or the wrong-observation-to-counterevidence hypothesis. The author-reference classification finding above supersedes the earlier statement that attribute value had not been tested anywhere.

## Checks and records

Read AGENTS.md and docs/EXPERIMENT_RULES.md before work. Four-image CLIP smoke and two-image SAM smoke passed before their respective panels. The official CLIP forward comparison passed at rtol 1e-4 and atol 2e-5. CLIP peak allocation 0.590 GiB; SAM 0.788 GiB and full candidate generation 34.125 seconds. Frozen models only, one RTX 3090, no downloads or optimization. Imported baseline, indices, raw images, prompts and episode assignments remain unchanged.

The first preparation omitted the complete all-five-class support cache needed to independently audit pair selection. A second frozen preparation saved those 200 support features; tasks, blinded mappings and every selected feature are exactly identical to the first pass. It is instrumentation replay, not another experiment or selected result. Canonical run experiments/runs/20261015T052235_782383Z_reference_attributes; replay experiments/runs/20261015T053041_416881Z_reference_attributes. The first auditor reached report formatting and failed on a relative-path conversion; that source is preserved and the corrected replay passed. A figure-generation attempt under system Python lacked Pillow; it was rerun in the documented project environment. These reporting issues did not change samples, prompts or results.

The assistant-eligibility auditor imports no preparation or measurement runner. It reconstructs all eight pair selections from all 200 support features, verifies all 239 distinct source files, index/manifest hashes and all 240 assignments, and recomputes reference eligibility and the 37-query ceiling. It does not validate the semantic correctness of the assistant's judgements. No assistant-mask classifier was fitted; author-reference classification caches exist in the separate panel described above.

Curated result: experiments/results/reference_attribute_eligibility_20261015.json. Raw records retain executed code/config snapshots, model hashes, environment, Git commit and dirty state, image hashes, all support/query assignments, blinded image panels, provisional boxes, SAM candidates, replay lineage and independent audit. Images, masks, checkpoints and caches remain ignored by Git. Single-seed reused image-level development panel, not a fresh clinical or patient-level generalization evaluation.
