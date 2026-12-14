# Local content measurements and incremental support auditing

Authorized 2026-10-12 after literature/design review. Read docs/EXPERIMENT_RULES.md. Preserve imported CoOp/LoRA/SDR baseline, prior experiments, immutable raw data and all target manifests. No target data or new learned comparison head in this bounded diagnostic. GPU driver is unavailable; use two CPU threads.

## Fixed design before execution

Reuse the exact80 miniImageNet 5-way5-shot15-query manifests from the independently audited coordinate-rule experiment. Each class has3 generation and2 audit images. Reuse its512-image validation pool and frozen global CLIP features for all baseline predictions; this development pool has already informed method design. The source dictionary uses only the old2048 training-class images. Source and validation classes are disjoint.

Separate preparation extracts block8 CLIP tokens for the exact512 existing images using the same preprocessing, pools14x14 to7x7, and stores a new immutable cache. Verify raw image/index/weight/cache hashes, official forward equality, and agreement with the existing normalized global cache within a predeclared maximum absolute2e-4 tolerance (half-precision cache quantization and CPU/GPU numeric differences). Do not replace the existing baseline features with re-extracted features. No silent substitution. Exclude preparation smoke images/results from evaluation.

Fit a source-only dictionary: sample4096 training tokens with seed1560, normalize768D tokens, center using the sample mean, SVD to32 dimensions, unit-normalize projections, spherical k-means12 atoms for12 iterations. Assignment is softmax(10*cosine). Dictionary atoms are latent content references, not medically valid parts, calibrated presence/absence detectors, or semantic ground truth. Every token receives an assignment; low scores are not evidence of absence.

Four measurable operators on7x7 soft-assignment maps: prevalence(mean), peak(max), concentration(sum of squared mass / squared total mass), and association(symmetric near-minus-far pair products for unordered atom pairs including diagonals). Near edges are all horizontal/vertical neighbors; far edges have Chebyshev distance>=3. Source2048-image operator means/stds standardize every dimension, std floor1e-4. These are computational measurements. Controlled known-assignment maps verify invariance and organization sensitivity; this does not certify the semantics or medical perception of the CLIP dictionary.

Structured bank: for each class pair choose the top2 dimensions in each operator family by squared generation mean difference/(1+sum of generation population variances). This yields8 actual measurement questions. Content-only control uses the top4 dimensions each from prevalence and peak, equal bank size. Position-shuffled control permutes each image's49 token assignments independently before applying the same structured bank; preserves marginal content, peak and concentration, changes organization. Fit source scales on original maps and hold them fixed in all controls. This is a feature-organization control, not a physical-image intervention or causal proof. All candidate selection excludes audit/query images and labels.

Each question's correction is clip((mean_A-mean_B)*(z-midpoint)/(1+pooled generation variance),-3,3). No claim this is a calibrated likelihood ratio. Fit one shared baseline cosine temperature on40 fixed training-class episodes (3 prototype images plus8 independent images/class); minimize binary NLL using deterministic bounded scalar optimization in[.01,1]. Validation labels never calibrate temperature. Null candidate supplies zero correction. For all candidate/null rules, predict sigmoid(baseline pair logit+correction).

Generation weights softmax(-6*generationNLL), across the null plus8 candidates. Soft audit uses softmax(-6*generationNLL-4*auditNLL). Primary incremental audit uses the same weights but permits nonnull rules only when their separate audit NLL is strictly lower than null NLL (tolerance1e-12); null is always eligible. Shuffled audit permutes the8 nonnull audit losses with seed1580, retaining null loss and the same generation evidence. No rule rewriting or threshold tuning from audit outcomes. Evaluate all candidates before query labels are accessed.

Baseline used for generation/audit probabilities is fitted on generation support only. Query classifications sum log pair probabilities for all10 class pairs. Compare primary with generation, soft audit, shuffled audit, content-only and position-shuffled primary controls. Also report cosine3 and cosine5 scores in their native argmax form and identical pair-log-probability aggregation; cosine5 uses all support and is an essential comparator. Controls separate observation bank, audit selection and baseline aggregation. No full5 refitting of candidate rules this round: its audit independence would require a new protocol.

Primary accuracy: structured/incremental_audit. Report all predeclared methods without selecting a best bank, temperature or checkpoint on validation queries. Paired episode95% intervals use1.96*sample SD/sqrt(80), conditional on a reused pool and one manifest seed. Report corrections/harms versus generation and cosine5, pair candidate functional agreement, candidate audit gains and post-hoc query gains, eligible counts, null mass and selected family mass. Query-label mechanism diagnostics are hindsight only. Diversity can be meaningless noise; candidate agreement alone does not settle potential confidence gains.

One configuration, no sweep or new GPU job. CPU budgets:180seconds preparation smoke,1500 preparation;120seconds evaluation smoke,600 evaluation;180seconds independent numerical replay. Record actual commands, UTC run IDs, client date2026-10-12, Git base+dirty state, exact source/config/protocol snapshots and hashes, environment/dependency versions, data/cache/weight hashes, source calibration episodes, unchanged validation manifest, per-episode scores/predictions/pair decisions, measurements and failures. Large caches/raw logs remain ignored; curate small summaries only. Small data/forward and functional checks precede full runs.

Literature basis and coverage: docs/literature/verified_comparison_measurements_20261010.json. Relational Visual Similarity inspires new observational bases; SIEVE motivates checking a measurement separately from classification utility. Our controlled operator check falls short of SIEVE's semantic stimulus verification. Previous relation descriptors used pooled PCA moments/neighbor graphs and fixed cosine fusion; previous question modules already used within/between-class statistics and source query supervision. This run studies explicitly different operators and null-relative independent audit, not a novelty claim or a semantic-rule learning reproduction.

Independent replay tolerances declared before evaluation: dictionary/directions1e-10, measurements1e-9, losses/weights/probabilities1e-7 and accumulated scores1e-6, with NumPy's default relative tolerance. Stable-exp logistic versus tanh logistic can amplify last-bit differences near probability clipping. Stored-score argmax remains authoritative; any replay prediction disagreement must be within1e-12 of a tie and listed, otherwise replay fails. No output predictions are rewritten.

Actual results will be appended after execution and independent replay. Frozen miniImageNet results do not establish joint CoOp+LoRA gains on CropDiseases, EuroSAT RGB, ISIC 2018 Task 3 or ChestX.

## Completed results 2026-10-12

Preparation smoke passed2 verified images and official CPU forward parity in12.23seconds. Full preparation extracted the exact512 existing images in188.17seconds, no failures; maximum absolute difference from the preserved existing global cache0.000186086, below the predeclared2e-4 tolerance. Cache: experiments/runs/20261012T023850_632863Z_content_rule_tokens. Baseline continues to use its original cache. No raw images, indices, preprocessing or manifests changed.

Two-real-episode evaluation smoke passed the controlled-map operator oracle, class swap/support order invariance, generation/audit separation and independent numerical replay before full evaluation. Run: experiments/runs/20261012T024336_829745Z_content_rule_audit. Smoke12.0seconds; independent replay9.29seconds. Smoke accuracies did not select a bank, scale or temperature.

Full run: experiments/runs/20261012T024614_477872Z_content_rule_audit. Completed80/80 episodes,6000 queries,800 class pairs in18.04seconds, two CPU threads, no failures or neural training. Source-only fitted baseline temperature0.020171995386019128. Git base751a9e11c68ae78d0b21a3152495f04ae60ba92a plus exact source/config/protocol snapshots and dirty state. Independent full replay passed in26.11seconds, validating all2400 pair-bank cases and the source-only dictionary, assignment maps, operators/scales, calibration assignments/stationarity, rules, all weights/probabilities/scores, predictions, diagnostics and intervals. Zero near-tie prediction disagreements.

| Method | Accuracy percent | Episode95% half-width pp |
| --- | ---: | ---: |
| Cosine3 support |95.4500|0.7137|
| Cosine5 support |96.2500|0.5522|
| Structured generation |95.2667|0.7334|
| Structured soft audit |95.3500|0.7142|
| Structured incremental audit PRIMARY |95.4667|0.7044|
| Structured shuffled audit |95.1500|0.7413|
| Content-only generation |95.3333|0.7066|
| Content-only incremental audit |95.4500|0.7122|
| Position-shuffled generation |95.3333|0.7066|
| Position-shuffled incremental audit |95.3833|0.7141|

Baseline pair-log-probability aggregation reproduces both native cosine3 and cosine5 predictions exactly. Primary paired differences: versus generation+0.2000±0.2032pp, soft audit+0.1167±0.1751pp, shuffled audit+0.3167±0.2241pp, content-only+0.0167±0.1944pp, position-shuffled+0.0833±0.1343pp, cosine3+0.0167±0.2482pp, cosine5−0.7833±0.4711pp. Only the shuffled-audit contrast is descriptively positive across its interval; these reused-pool comparisons are exploratory and not multiple-comparison-confirmed significance claims.

Primary versus generation corrects28 and harms16 predictions, net12/6000. Versus cosine5 corrects41 and harms88, net−47. Versus cosine3 the mean gain is one net correct query. Different support-image counts and additional source dictionary knowledge remain explicit.

Structured candidate final binary prediction agreement98.7729%; mean absolute source-probe correction-response correlation0.2647±0.0063. The observations respond differently, while baseline-conditioned final class decisions remain mostly shared; high decision agreement alone does not prove the observations are identical. Mean eligible candidates4.755/8 per pair; only1.75% pairs reject every nonnull rule. Null weight rises11.09%→20.25% under primary audit. Audit/query gain correlation0.2359±0.0440; this is hindsight evidence and cannot select rules.

Reporting-only query-label diagnostics: of6400 nonnull rule cases,3804 pass the audit gate;44.77% of those have worse query NLL than the null baseline. Among discarded cases35.36% would improve finite-sample query NLL. Worse-query-NLL candidate mass falls46.98%→36.31% (shuffled41.09%). Mean pair query NLL generation0.047286→incremental audit0.044884, shuffled0.047014. These show useful filtering of some statistical harm, not reliable identification of semantic truths. All four families have negative mean individual query NLL gains relative to null; association is most negative(−0.01362), but selecting or deleting it using these results would require a new predeclared experiment, not a reinterpretation of this one.

Conclusion within this protocol: candidate responses are more varied than a single measurement direction, but these fixed latent-content/organization questions do not show additional classification evidence over cosine3, content-only, or all5-support cosine. Independent support selection reduces some damage caused by weak corrections. This is not successful semantic-rule discovery or proof that relation reasoning cannot help CDFSL. Source supervision of actual attribute/relationship meanings and target transfer remain untested.

Curated audited table: experiments/results/content_rule_audit_pilot_20261012.json. Raw run also stores separately labeled posthoc_diagnostics.json; those metrics never update a rule or prediction. Imported baseline is unchanged; no images/caches/checkpoints/raw logs have been staged or committed.

Actual commands:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 180 bash scripts/run_python.sh scripts/prepare_content_rule_tokens.py --smoke
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 1500 bash scripts/run_python.sh scripts/prepare_content_rule_tokens.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 120 bash scripts/run_python.sh scripts/run_content_rule_audit.py experiments/runs/20261012T023850_632863Z_content_rule_tokens --smoke
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 180 bash scripts/run_python.sh scripts/audit_content_rule_run.py experiments/runs/20261012T024336_829745Z_content_rule_audit
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 600 bash scripts/run_python.sh scripts/run_content_rule_audit.py experiments/runs/20261012T023850_632863Z_content_rule_tokens
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 180 bash scripts/run_python.sh scripts/audit_content_rule_run.py experiments/runs/20261012T024614_477872Z_content_rule_audit
bash scripts/run_python.sh scripts/summarize_content_rule_audit.py experiments/runs/20261012T024614_477872Z_content_rule_audit --smoke-run experiments/runs/20261012T024336_829745Z_content_rule_audit
```
