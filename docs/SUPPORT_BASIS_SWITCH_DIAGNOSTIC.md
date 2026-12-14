# Support-conditioned comparison basis diagnosis

Authorized 2026-10-16 after the user approved the preceding minimal plan. Read `docs/EXPERIMENT_RULES.md`. Preserve imported CoOp/LoRA/SDR code and raw data. This is a miniImageNet source-validation development diagnosis, not a four-domain accuracy result or a published baseline reproduction.

## Frozen design

Twenty paired blocks, four randomly chosen original miniImageNet validation classes A/B/C/D each. Use the same ten support images in both tasks: counts3/2/2/3. T1 groups A+B versus C+D; T2 groups A+C versus B+D. Both are2-way5-shot. The same thirty independent query images have counts8/7/7/8, hence fifteen per task class. Across blocks all800 images/pixel hashes are distinct. Exclude the original256-image comparison validation cache and both previous rule-audit feature selections, including smoke images. Validation classes have been used in development; new images do not create an untouched-class final benchmark. Native84-pixel images use established257-resize/224-crop preprocessing.

Manifest seed2010, no task selection by outcomes. Alias class names `class one` / `class two` are identical for both tasks. Initialize each condition from official OpenAI CLIP ViT-B/16, no source checkpoint; use initialization seed2020+block_id and optimizer seed100000000+initialization_seed. Same support image order and RNG stream across T1/T2. Exactly forty fresh joint CoOp+LoRA100-step adaptations, SDR off. LoRA rank16/alpha8, imported alpha/sqrt(rank) scaling, q/k/v of all twelve layers in both encoders, dropout0.25; CoOp SGD0.002/momentum0.9/wd0.0005, LoRA AdamW0.0002/defaultwd0.01, imported logit scale4. Imported training-time attention behavior is retained. All model/optimizer states reset.

Capture L2-normalized final projected512-D visual CLS via a forward hook during the native evaluation forward. No query labels enter neural optimization or feature extraction. Frozen features must agree across both initializations. Save both final encoders' support/query features and native logits; save initial/trained adaptive state hashes, complete source snapshots, environment, prompts, commands, data hashes and per-task predictions.

## Functional and classification checks

Use all query-only triples consisting of an anchor fine class, its T1-only same-class companion and its T2-only same-class companion (fine index xor1 and xor2). Score the cosine ranking required by each task, with1e-6 ties half correct. Average within each anchor class, across four fine classes, across two task contexts, then equally across twenty paired blocks. A fixed metric has exactly50% average paired task ranking. This checks transferred, task-dependent visual geometry, not named attributes, attention validity or causal concept identity.

For each requested task fit the same binary ridge classifier on that task's ten support labels, using F=frozen visual features, M=matching-task adapted features, X=other-task adapted features. Refit the readout separately in every feature coordinate system: center features and0/1 labels on support, unpenalized intercept, lambda1, threshold0.5. No query fitting/normalization. Each adapted encoder appears once in M and once in X. Also report unchanged native joint classifier results separately. No swapping text and image branches to infer a mechanism. Classification corrected/harmed counts compare M with F and X; paired query switching accuracy is descriptive only.

Predeclared continue gate: ranking>=60% and bootstrap95% lower>50%; M-X and M-F both>=2pp with bootstrap lower>0. Percentile4000 paired-block resamples, seed2030; all triplets and two labels per query stay inside the block. Also report descriptive normal intervals. Class reuse and one optimizer seed limit population claims. F>=98% flags ceiling-limited feasibility; no outcome-based task replacement or automatic expansion. Failing the gate stops this implementation, without asserting that all support-conditioned comparison is impossible.

## Budget and verification

Single GPU,5GiB allocator cap, minimum6GiB free at launch, forty formal fits. Real-model smoke: both tasks on first block, three steps each, excluded from formal outcomes. GPU total cap45minutes (smoke240s, formal2460s); CPU audit180s, two threads. No download, source comparator training or target-domain run. Smoke checks repeated prediction/feature capture, exact initial-function agreement, frozen parameter preservation, changed CoOp and both LoRA branches, and evaluation merge/unmerge restoration. Formula checks verify a fixed geometry's50% paired ranking, correct switch100%, and ridge agreement with an independent augmented-design solution.

Files: `experiments/configs/support_basis_switch.json`, `scripts/prepare_support_basis_switch.py`, `scripts/run_support_basis_switch.py`, `scripts/summarize_support_basis_switch.py`, `scripts/audit_support_basis_switch.py`. The run archives the original design before any outcomes; the completion report below was appended after the independent audit.

## Completed results 2026-10-16

Run `experiments/runs/20261016T052322_737678Z_support_basis_switch` completed all20 paired blocks /40 formal100-step adaptations. Actual exclusions768 prior images,800 distinct new images including600 query images evaluated under two labelings (1200 assignments). Real smoke24.86s; formal1260.70s (21.01minutes), GPU6, peak1.591GiB against5GiB cap, no failures. No target-domain images, source comparator training, checkpoint selection or downloads.

| Quantity | Mean | Paired-block bootstrap95% interval |
| --- | ---: | --- |
| Task-correct cosine ranking, adapted |93.070%|91.562–94.743%|
| Task-correct cosine ranking, fixed |50.000%|50.000–50.000%|
| F fixed CLIP + ridge accuracy |95.667%|94.083–97.250%|
| M matching-task adaptation + ridge |94.833%|93.500–96.250%|
| X other-task adaptation + refitted ridge |72.167%|69.833–74.583%|
| Native joint CoOp+LoRA accuracy |94.833%|93.500–96.250%|
| M-X accuracy difference |+22.667pp|+19.667 to+25.750pp|
| M-F accuracy difference |−0.833pp|−2.333 to+0.833pp|

The rank and M-X gates pass; M-F fails. F is below the predeclared98% ceiling flag. M corrects29 F errors and harms39 F-correct assignments; M versus X corrects302 and harms30. All20 blocks favor M over X, while only7/20 favor M over F. M and native joint predictions coincide on all1200 assignments. The original fixed-feature ridge still conditions its decision boundary on support labels: its fixed image-image cosine ranking is not a claim that its classifier is task-independent.

Reporting-only fit checks: mean/min support accuracy100% for F, M and native joint; X mean77.5%, minimum60%. Native final training CE mean0.0020995. These checks do not change the fixed gates. On the280 unique query images whose labels differ across tasks, the fraction correct under both tasks is F88.571%, M/native88.929%, X11.429%; this is not the ranking metric. Whole-task top1 gains cannot be inferred from a large geometry change.

Independent audit completed7.18s on CPU with two threads: independently reconstruct sampling and exclusions, check800 pixel hashes and40 initial/trained adapter archives, compare both initial functions exactly, re-solve120 ridge classifiers in a513-dimensional uncentered primal formulation (3600 predictions), reconstruct all held-query rankings using squared Euclidean distances of unit vectors, and reproduce4000 bootstrap draws and the failed gate. This does not retrain the40 optimizations. Three known-geometry/readout checks passed before launch. Imported baseline Git diff remains empty.

Interpretation: this joint baseline already changes visual comparison relationships in response to support grouping and transfers that change to independent images. Correct task conditioning substantially beats using a representation shaped by the other task. However it provides no demonstrated incremental classification value beyond fixed CLIP features with an ordinary support-trained ridge readout. Do not continue on the premise that the baseline lacks task-dependent comparison, and do not add a comparison head or launch target runs from this gate. The result is conditional on arbitrary source-class unions and this adaptation/readout budget; it neither verifies named semantic attributes nor disproves all cross-domain comparison methods.

Curated result `experiments/results/support_basis_switch_20261016.json`; raw `per_block_results.json`, features/native scores, adapters, manifest, environment, source snapshots and `independent_audit.json` remain under the ignored run. The archived protocol is the pre-outcome version; the working document adds this report after audit.
