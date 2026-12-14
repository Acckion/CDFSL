# Frozen comparison-slot information and support reliability

Started2026-10-08 after user requested continuing optimization. Read `docs/EXPERIMENT_RULES.md` before experiment changes. This round diagnoses the frozen class-group comparator before more training. Preserve imported CLIP baseline (CoOp,LoRA,SDR), prior source checkpoints, raw data and all target manifests. No target images/features/labels enter this study.

## Question and prior work

Class grouping changes question vectors but changes only3/1000 source query predictions in the prior test. Distinguish two hypotheses: useful diverse slot answers exist but are suppressed by equal averaging; or differing attention/questions mostly yield equivalent/unhelpful classifiers. Then check whether a rule based only on labeled support can identify useful slots.

[FewTURE §2.3–2.4](https://arxiv.org/html/2206.07267) learns task-specific token importance by classifying support images from other images, masking same-image token matches when shot>1. Its original classifier is a dense-token similarity classifier with optimized token logits. Here, no token or model optimization is performed: assess already-learned12 comparison slots via full-image leave-one-out losses. This is a mechanism diagnostic, not a novelty claim or reproduction of FewTURE.

## Fixed methods and protocol

Freeze `experiments/runs/20261008T091424_407779Z_grouped_questions/grouped/head_final.pt`. Reuse the exact40 source validation episodes and source CLIPblock8 caches.5-way5-shot,5 queries/class, source train/validation classes disjoint. Twelve slots, previous probability/rejection outputs unchanged. Cache, index, checkpoint and source provenance hashes checked; checkpoint state checked unchanged after all evaluations.

1. `uniform`: original equal average of slot probabilities; must reproduce the prior grouped87.2% source correct counts.
2. `stability`: normalize existing support between-class/(between+within) stability scores across slots.
3. `loo_soft` (predeclared primary): remove one support image entirely, regenerate questions from the remaining class images (4/5-shot), predict that image, and collect each slot's A/B conditional negative log probability. Repeat separately for all ten images; average losses and use softmax(−5*loss) as slot weights. No image predicts itself. This is image-order invariant and A/B symmetric. All weighting is computed before seeing actual query images.
4. `loo_top1`: use the slot with lowest support LOO loss for each class pair, an additional fixed diagnostic. No temperature/weight search.

LOO only evaluates A/B discrimination, not rejection of other-class images. The original three-way probabilities, including rejection, are retained for final weighted classification, so this reliability estimate is not guaranteed to calibrate the full decision. No1-shot claim (no second same-class image exists). Equal averaging otherwise changes only to the declared weights.

For all four rules, compare true vs mixed grouping in question generation while keeping original answering classes and **true-group-derived weights fixed**, isolating generation. Collect support LOO vs independent member-query slot loss correlation, weight entropy and per-slot decision disagreement.

Two SOURCE-label hindsight references are clearly separated: choose the best single globally indexed slot per episode using source query labels; report the fraction of queries correctly classified by at least one slot. They illustrate opportunity among those particular slot classifiers, not deployable methods or a general upper bound on weighted mixtures. No model/checkpoint is selected by these labels; no target labels are available. All actual method weights depend solely on support. Source validation is reused for development, not an untouched final benchmark.

## Budget and checks

Forward-only CPU,2 threads,300seconds full external bound and280seconds internal bound; one-episode120second smoke. No GPU training, new model fitting or sweep. Three numerical tests passed: normalized reliability weights, A/B swap and support-order invariance, and explicit exclusion of each held-out image from reference support. Real-cache smoke completed one episode and original forward-count parity; excluded from research results.

Config `experiments/configs/slot_information_pilot.json`; helpers `scripts/slot_reliability.py`; runner `scripts/diagnose_slot_information.py`. Raw unique runs under ignored `experiments/runs/*_slot_information/` archive sources, config, provenance hashes, environment, per-episode predictions/scores and pair-level losses/weights. Completed results follow.

## Full-task LOO extension declared after the first diagnostic

The first frozen diagnostic found a source hindsight best global slot reference of91.0% versus87.2% uniform, but binary support LOO soft weighting remained87.2%. Binary LOO evaluates only A/B membership while final predictions aggregate ten three-way outputs into five-way scores. This objective mismatch motivates a separate fixed diagnostic; first-round config/results remain unchanged.

For every support image, evaluate each slot's **full five-way classification** using only other images. For pairs containing that image's class, remove it before generating questions and matching. For other class pairs it is already absent; those queries can be batched. Normalize accumulated five-way scores and average correct-class NLL over25 held-out support images per slot. Share the resulting slot weights across all ten class pairs in the episode. Evaluate fixed softmax(−5*NLL) and lowest-NLL single-slot rules. No actual query or query label enters these weights. The old rejection outputs now affect reliability through the actual final task. LOO generator conditions on4/5-shot references while actual queries use5/5, a possible reliability-transfer limitation; no claim that full-task LOO guarantees calibration.

Config `experiments/configs/full_task_loo_pilot.json`; runner `scripts/diagnose_full_task_loo.py`. Same frozen head, source validation episodes and caches. Four numerical tests now include full-task self-exclusion and support-order invariance. Single-episode real smoke passed forward/count checks; its accuracy is excluded from findings. Additional forward-only CPU budget300seconds,2 threads, no fitting or sweep. Completed results follow.


## Completed results 2026-10-08

First diagnostic `experiments/runs/20261008T093738_856085Z_slot_information` completed40 episodes/1000 source queries in44.29seconds. Full-task extension `experiments/runs/20261008T094333_475426Z_full_task_loo` completed the same40 episodes in45.08seconds. No failures; CPU only, frozen-head tensors unchanged, no target data or new fitting. Base commit751a9e11c68ae78d0b21a3152495f04ae60ba92a with exact source/config snapshots and dirty state archived. Commands: `timeout --signal=TERM 300 bash scripts/run_python.sh scripts/diagnose_slot_information.py` and `timeout --signal=TERM 300 bash scripts/run_python.sh scripts/diagnose_full_task_loo.py`; each preceded by its one-episode `--real-smoke`.

| Feasible support-only rule | Source accuracy % | Paired delta vs uniform pp |
| --- | ---: | ---: |
| Uniform frozen grouped | 87.20 | 0.00 |
| Between/within stability | 87.00 | −0.20 |
| Binary pair LOO soft | 87.20 | 0.00 |
| Binary pair LOO top1 | 85.90 | −1.30 |
| Full five-way LOO soft | 87.40 | +0.20 |
| Full five-way LOO top1 | 85.90 | −1.30 |

Source-label hindsight best globally indexed slot per episode averages91.0%; at least one slot is correct on96.5% of query images. These references use the same query labels they are evaluated on and are optimistically biased; they do **not** demonstrate achievable classifier performance, learned selection, semantic differences, or improvements on target domains. Best-single-slot is not a general bound on all mixtures. Original comparator88.6% and global visual prototype94.5% remain historical source references on identical validation assignments, not target CoOp+LoRA baselines.

Slot five-way decisions agree with uniform on88.87% of slot-query cases. Within each pair, A/B slot predictions disagree with their averaged member prediction on4.59% of cases. Binary support LOO and independent source member-query NLL have mean within-pair correlation0.402; full-task support/query NLL have mean within-episode correlation0.475. These averages over correlated cases are descriptive, not significance tests or proof of stable rankings. Soft-weight normalized entropy remains0.981(binary) /0.965(full task), close to uniform. Lower average loss agreement need not select the best discrete classifier: hard selection performs worse here.

Full-task soft gain+0.20pp has exploratory paired95% interval ±0.62pp, so there is no clear improvement evidence. Its87.4% misses the predeclared88.6% feasibility threshold. Both source gates fail, and no target run was launched. No temperature, checkpoint or extra training was selected using target labels.

Four numerical mechanism tests and both real-cache smokes passed. Audit `scripts/summarize_slot_information.py` checked source checkpoint/cache/manifest hashes, identical40 support/query assignments, all correct counts/hindsight references, support-derived weights, and full-task losses and weighted scores reconstructed from saved per-slot scores. Curated results `experiments/results/slot_information_pilot_20261008.json` contain configurations and per-episode accuracies; raw full-slot scores remain ignored. Compilation and diff checks passed.

Interpretation: partial slot complementarity exists in this source pilot, but the measured support-only reliability rules do not turn it into a meaningful classification gain. The fixed mean-readout hypothesis is insufficient on its own; simply making support weights sharper is not supported. Unreliable ranking from five support images, LOO4/5-shot versus actual5/5-shot conditioning, and mismatch between loss calibration and classification accuracy remain possible explanations, not isolated causes. Useful transferable comparison questions remain unresolved.
