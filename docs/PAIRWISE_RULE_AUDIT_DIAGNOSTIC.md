# Minimal support-rule counterexample audit

Authorized2026-10-10 after the user reviewed the minimal plan. Read `docs/EXPERIMENT_RULES.md` before preparing data or launching runs. This is a source-only mechanism diagnostic, not a new trained method or a result for the imported CoOp/LoRA/SDR baseline. Imported code, prior comparators, raw images and target manifests remain unchanged. Canonical targets remain CropDiseases, EuroSAT RGB, ISIC 2018 Task 3 and ChestX; none are used here.

## Fixed protocol

Use official frozen CLIP ViT-B/16 final normalized global visual features with the identical prior preprocessing. PCA32 is fitted only on existing2048 images from64 miniImageNet training classes; no whitening or label-conditioned PCA. Canonicalize PCA signs. Prepare32 images from each of16 validation classes (512 total), excluding all256 previously cached validation array IDs and their pixel hashes, selection seed1410. Verify raw array/index/weight hashes and actual selected image pixels. Validation classes have participated in earlier development; fresh images do not create an untouched final benchmark. CLIP pretraining image overlap is not audited.

Exactly80 new fixed5-way5-shot15-query/class episodes (seed1420),100 different image IDs/hashes per episode. Of each class's five support images, the first three generate rules and the last two audit them. Save the complete manifest before comparisons. Images repeat across episodes within the512-image pool; intervals are exploratory. No source-test or target images used. Smoke episodes are excluded from research results.

For each of10 unordered class pairs, fit one decision stump per PCA coordinate on the six generation images. Enumerate all adjacent unique-value midpoints and choose minimum generation NLL. Each leaf uses Beta(1,1) smoothing: probability(A)=(A count+1)/(leaf count+2). A constant coordinate yields a constant smoothed rule. Retain the eight lowest-loss coordinates, with losses rounded to12 decimals only for deterministic tie ranking; use the unrounded losses for all weights. This deliberately limited continuous-coordinate hypothesis family is a probe of auditing, not semantic or causal rule discovery.

Five methods fixed before the run:

- `generation`: softmax(-6*generation mean NLL), without using audit labels.
- `audit` (primary): softmax(-6*generation mean NLL-4*audit mean NLL).
- `shuffled_audit`: permute the same eight audit losses among rule identities (seed1430), retaining correct generation losses. All8 candidates and their query predictions are identical to the first two methods. This permutation need not preserve final weight entropy; report that diagnostic rather than claiming matched entropy.
- `full_support`: regenerate eight stumps using all ten labeled pair support images; softmax(-10*support mean NLL), same measurement library and capacity.
- `cosine`: all-five-support class-mean prototype cosine in the original full visual feature space.

No neural training, optimizers, checkpoint selection, temperature tuning, rule refinement or query-driven selection. Weights and executable rules are created before query execution. For the four rule methods, sum log pair-conditional probabilities for each of the five candidate classes, then argmax. Cosine uses ordinary five-way prototype scores. Pair metrics evaluate only queries truly belonging to A/B; other queries still enter the fixed five-way aggregation. These new episode assignments differ from the old40-episode runs; do not compare absolute accuracies as matched historical gains.

## Outcomes and boundaries

Primary endpoint: five-way accuracy with paired audit-minus-generation/shuffled/full-support/cosine differences. Also pair accuracy, pair NLL, corrected/harmed counts and weight entropy. Save every episode's scores/predictions and each pair's rule definitions, generation/audit losses, audit permutation, final weights, candidate query loss/accuracy. Query labels are used only for final evaluation and post-hoc diagnostics. Worst-query-loss quartile mass, below-chance candidate mass and candidate best-query accuracy are hindsight diagnostics; they NEVER feed back into weights. Tied worst-quartile loss rankings use stable candidate order.

Report whether audit losses predict query losses, whether the worst two of eight candidates lose weight versus generation and shuffled-audit, and whether classification improves. The predeclared mean-level engineering gate requires primary five-way accuracy>generation and shuffled, >=full-support, and worst-quartile mass lower than generation and shuffled. This gate is not a statistical significance threshold; report uncertainty even if means pass. A gain only over generation does not establish superiority to using all five support labels in ordinary fitting. Candidate degeneracy or lack of predictive candidates limits negative conclusions about auditing more broadly.

Intervals use1.96*sample episode SD/sqrt(80). This is one seed and a reused small image pool, not evidence of image-population independence or cross-domain efficacy. Do not silently select favorable episodes or replace corrupt images.

## Budget and verification

One512-image feature extraction, GPU5 preferred,4GiB PyTorch allocation cap,600seconds external/internal bound. CPU2 threads,900seconds for80-episode evaluation; no sweep. Four-real-image extraction smoke and two-real-episode CPU smoke have120second bounds each and are not research observations. Mechanism checks independently verify a toy counterexample, stump leaf counts, within-partition image-order invariance, class-swap probability complement and immutable rule state under different queries. Toy success is software verification, not empirical evidence for the research hypothesis.

Preparation and method are separate scripts: `scripts/prepare_rule_audit_features.py`, `scripts/pairwise_rules.py`, `scripts/run_rule_audit_pilot.py`; fixed config `experiments/configs/pairwise_rule_audit_pilot.json`. Raw runs archive sources/config, Git commit/status/diff, dependency versions, environment, exact executable command, hashes, seeds and per-episode results under ignored `experiments/runs/`. No images, caches, logs or checkpoints are committed.

## Completed results 2026-10-10

Four-real-image extraction smoke passed official-forward parity and data hashes. Full preparation `experiments/runs/20261010T032021_404431Z_rule_audit_features` produced512 verified image/pixel-disjoint validation features in12.55seconds on GPU5 (RTX3090), peak PyTorch allocation697201152bytes (0.649GiB). Raw selected IDs/hashes, index/array/weight hashes and preprocessing are archived. Two-real-episode evaluation smoke and independent arithmetic audit passed before the full run; their accuracies are excluded.

Full run `experiments/runs/20261010T032330_654428Z_pairwise_rule_audit` completed80 episodes/6000 query decisions/800 class-pair cases in50.16seconds, CPU2threads. No extraction or evaluation failures, no neural training, no target data. Base Git commit751a9e11c68ae78d0b21a3152495f04ae60ba92a plus archived exact new source files and dirty status/diff. The approved configuration was not tuned after seeing query results.

| Method | Five-way accuracy % | Exploratory95% half-width pp | Pair accuracy % |
| --- | ---: | ---: | ---: |
| Generation-only |85.7167|1.2977|92.7292|
| True audit |86.7333|1.4678|93.5708|
| Shuffled audit |81.0167|1.7600|88.8750|
| All-five-support fitting |87.3667|1.3923|94.2792|
| Full-feature cosine prototype |96.2500|0.5522|98.6917|

Primary-minus-generation five-way difference+1.0167pp±1.0081pp; primary-minus-shuffled+5.7167pp±1.3682pp; primary-minus-full-support−0.6333pp±0.8419pp; primary-minus-cosine−9.5167pp±1.3607pp. Audit corrects349 and harms288 of6000 original generation-only decisions (61net). These intervals are conditional development estimates from a reused image pool, not independent population inference.

Mechanism: candidate audit/query loss correlation averaged per episode is0.5051±0.0256. The two worst-query-loss candidates' combined mean weight decreases from24.6581% to13.4961%; shuffled audit gives24.7859%. Below-chance candidates' mean weight decreases from3.7293% to1.2134%, versus3.8627% shuffled. Pair NLL decreases by0.04249±0.00383 versus generation. Only4.0938% of candidate instances are below chance; the worst quartile is a relative performance diagnostic, not proof those rules are semantically false. Candidate mean prediction agreement0.67281; best single-rule query accuracy95.4833% is hindsight and not a usable selected method. Real/shuffled weight entropy fractions0.82314/0.83071 are similar but not exactly matched.

Conclusion: held-out support auditing predicts some rule transfer quality and shifts weight away from poor candidates. It yields a small five-way gain over3/class generation-only, but has not shown superiority to simply fitting the same-capacity rules on all5/class, and remains far below the richer cosine prototype reference. The predeclared mean-level gate fails. The observed result supports this limited audit mechanism, not a stronger classifier or semantic/causal rule discovery; no target run was launched.

Independent audit `scripts/audit_rule_audit_run.py` passed all80 episodes/800 pair cases in23.14seconds: source/cache/result/manifest hashes, PCA train-only mean/eigenvectors/orthogonality, exact seed sampling and image/hash disjointness, independent vectorized threshold/leaf/rule selection, likelihood-product weights and permutation, query diagnostic losses/masses, stored-score exact argmax and summary intervals. Two initial strict replay attempts rejected threshold/argmax equality because equivalent softmax versus likelihood arithmetic changes sub-ULP ties. The final audit records2 five-way and187 binary-pair replay disagreements, each within1e-12 of a tie; verifies original executed predictions against their exact saved scores/weights; and retains all original outputs. A diagnostic lowest-class-within1e-12 tie rule leaves all five mean accuracies and the+1.0167pp gain unchanged. The audit was repaired, not the experiment or reported predictions. Raw `audit_report.json` enumerates every case.

Exact full commands:

```bash
CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 600 bash scripts/run_python.sh scripts/prepare_rule_audit_features.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 900 bash scripts/run_python.sh scripts/run_rule_audit_pilot.py --cache-run experiments/runs/20261010T032021_404431Z_rule_audit_features
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 120 bash scripts/run_python.sh scripts/audit_rule_audit_run.py experiments/runs/20261010T032330_654428Z_pairwise_rule_audit
```

Curated table/provenance: `experiments/results/pairwise_rule_audit_pilot_20261010.json`. Full manifests, individual rules/weights, per-query scores and predictions remain in ignored raw runs. No checkpoint, cache or generated log added to Git.
