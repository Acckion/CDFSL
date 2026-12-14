# Rule complementarity, support stability and rotating audit

Authorized 2026-10-12. Read docs/EXPERIMENT_RULES.md. This bounded CPU diagnostic preserves the imported CoOp/LoRA/SDR baseline and all existing experiments. Frozen official CLIP miniImageNet mechanism study only, not joint CoOp+LoRA or evidence on CropDiseases, EuroSAT RGB, ISIC 2018 Task 3 or ChestX.

## Design fixed before analysis

Run analysis first, then rotation. Freeze this protocol and experiments/configs/rotating_rule_audit_pilot.json before either stage. Analysis query labels explain old errors only; they never select rules, thresholds, families, weights or checkpoints for rotation. Both stages reuse the independently replayed local-content run experiments/runs/20261012T024614_477872Z_content_rule_audit and its exact80 episode manifests,512 validation images,2048 source images, dictionary, source scales, original global features and source-only temperature0.020171995386019128. The pool has informed earlier development; this is not a fresh generalization test. No feature extraction, neural training, new semantic annotations or unlabeled query adaptation.

Bank unchanged means the same four computational measurement families(prevalence, peak, concentration, association), top2 generation-selected dimensions per family, same eight corrections plus null, variance prior1, clipping3, generation/audit weights6/4, null-relative strict audit gate1e-12. Use identical old content-only and position-shuffled controls. Rule dimensions and parameters may change with the generation subset under that unchanged algorithm; keeping rules fitted with held-out labels would invalidate auditing. Pin the old measurement module's hash and do not modify it. Keep the old three-support source temperature in all folds, declaring the calibration mismatch instead of tuning on validation labels.

## Stage A reporting-only analysis

Reproduce old cosine5 and structured incremental-audit predictions and count corrected/harmed images. Group these by the unordered true-versus-wrong class pair; for corrected cases the wrong class is the old cosine5 answer, for harmed cases it is the rule answer. Report per-pair frequencies, distinct image counts, top-three concentration, episode counts and query margins. Reusing images across episodes is explicit. The perfect per-query chooser between the two existing complete predictions is a hindsight capacity diagnostic, not a deployable result or an upper bound on all possible rules.

Compute support-only stability for all10 common-position3-of5 subsets per episode/class pair. Regenerate eight rules each time. Match rules by(family, dimension), not slot position. For each original rule report frequency of selection, slope-sign agreement across all refits of that dimension(including unselected refits), and signed source-probe response correlation when selected. Probe only the first256 old source measurements, no validation query features. Report pairwise selected-identity Jaccard across subsets. Original-rule retention includes the original subset itself and measures local robustness, not independent replication. Slope-sign agreement against the original sign is not semantic correctness.

Only after support statistics are fixed, relate them to old pair query NLL improvements and correction/harm events. Fixed stability bins[0.25,0.5,0.75] describe retention; no gate is trained or selected from them. Event comparisons are descriptive, not causal attribution: an all-pairs classifier can change because of several pairs. Report whether removing one support changes candidate identity/direction; do not infer semantic detector validity.

## Stage B rotating audit

Five fixed folds. In fold k, every class holds out its support at position k and uses the other four for prototypes and rule generation. Audit uses exactly one held-out image per class(two per class pair), never the generation bank or baseline fitting. Query assignments remain exactly unchanged. Every image is held out once and participates in generation four times; folds are correlated and do not add independent data. No full5 refit after selection and no stability/query-conditioned gate.

Each fold uses the unchanged candidate scoring and four weight variants. Generate exactly one8-candidate shuffle per episode/fold/pair with seed1600, shared across the three banks, keeping null fixed. Freeze rules, audit losses and weights before querying. Arithmetic-average the five pair probabilities, then sum log probabilities over the10 pairs. This order is fixed; do not average labels or choose an aggregation from results.

Controls: identical fold aggregation of null-only baseline probabilities; native cosine5 using every support; all unchanged generation, soft audit, incremental audit and shuffled-audit variants for structured, content-only and position-shuffled banks; the previous fixed3+2 structured primary as a historical protocol comparator. The comparison to generation separates audit from ensembling; the null ensemble separates rules from fold aggregation; cosine5 charges the full support budget. Moving from3+2 to4+1 also changes generation and audit sample counts, so the old-versus-new comparison is not a pure rotation effect. Report individual-fold metrics for support-position sensitivity without selecting the best fold.

Primary structured/incremental_audit. All variants and paired differences reported. Descriptive95% half-width1.96*sample episode SD/sqrt(80), conditional on one manifest seed/reused pool, no multiple-comparison certification. Query-label accuracy/NLL/correction diagnostics are reporting-only. No hyperparameter sweep, source calibration refit or selection based on Stage A.

## Validation and provenance

Reuse previous validated data/forward caches and verify lineage hashes, raw arrays, index class mappings, exact100 distinct image/hash assignments per episode and support/query disjointness. Smoke two real episodes before80. Functional smoke verifies fold disjointness and4/1 coverage, null normalization, swap/sign behavior from the existing measurement checks, and held-out-row perturbation cannot change that fold's rule bank or prototype. Assert native cosine5 scores/predictions reproduce the old run. Bound CPU to two threads; analysis180seconds, smoke120seconds, rotation600seconds and independent replay180seconds. No GPU or large sweep.

Snapshot executed code/config/protocol, Git commit+dirty status/diff, command, environment/pip versions, input cache/index/raw array/weight hashes, seed1600, fold assignments, per-fold candidate rules/losses/weights/probabilities, per-episode final scores/predictions/metrics and all failures. Raw caches/logs/results remain ignored. Curate small audited summaries in experiments/results.

Independent arithmetic replay must not import the method or runner. Verify both stages' input/output hashes, source probe and support subset definitions, stability/correction tables, all fold candidate ranks/parameters, losses/weights/gates/permutations, mixed/null probabilities, aggregation and predictions. Inherited prevalidated measurements are reused with their passed old audit and exact hash; do not claim re-extraction. Tolerances: rules1e-10, losses/weights/probabilities1e-7, aggregate scores1e-6, NumPy default relative tolerance. Stored-score argmax authoritative; alternative logistic arithmetic disagreements require top gap<=1e-12 and explicit report, otherwise fail. Report correct/harm counts, all paired intervals and stage runtimes.

## Completed results 2026-10-12

Analysis smoke2 episodes completed in6.75seconds and independently replayed in5.53seconds. Full analysis80 episodes completed in28.09seconds, replayed all8,000 support-subset/class-pair reconstructions in34.29seconds. Runs: experiments/runs/20261012T042350_542012Z_rotating_rule_analysis and experiments/runs/20261012T042420_228098Z_rotating_rule_analysis. No failures or near-tie disagreements.

Old primary corrects41/hurts88 episode-query decisions versus cosine5, representing28/71 distinct images respectively. Top-three class pairs account for26.83% of corrections and26.14% of harms: neither is concentrated in just those three pairs. Largest changed-answer pair(n03075370,n03584254) corrects2/hurts10 in3 episodes; this is descriptive confusion grouping, not identification of the causal rule. Hindsight perfect chooser between the two old complete predictions96.9333%, versus cosine5 96.2500%; not deployable classification or a bound on richer rules.

Support-only stability over the10 three-support subsets: original-rule selection frequency52.00%±1.05pp; sign agreement96.06%±0.45pp; pairwise selected-identity Jaccard32.87%±0.89pp(episode95% half-widths). Original subset included. Thus selected dimensions are sensitive to the sampled images, although the signs of given dimensions mostly persist. Matching stable identities is not identifying useful semantic evidence.

Reporting-only retention-versus-old-pair-query-NLL-gain Pearson correlation−0.00660. Corrected/harmed event groups have retention48.41%/45.09% and weighted audit gains0.02401/0.06029. The larger average support audit gain in harmed cases is not a causal effect; different class pairs and baseline margins are involved. Nevertheless these observations do not support treating a stronger audit gain or higher retention as a reliable query correction certificate. No thresholds or stability gates were fitted from this analysis.

Rotation smoke2 episodes completed in6.72seconds and independently replayed all300 pair-bank cases in8.86seconds. Full80 episodes/6,000 queries completed in30.22seconds; independent reconstruction of all12,000 fold/class-pair/bank cases passed in173.60seconds, within the180second bound. Zero near-tie prediction disagreements or failures. Runs: experiments/runs/20261012T042637_752137Z_rotating_rule_rotation and experiments/runs/20261012T042736_504026Z_rotating_rule_rotation.

| Method | Accuracy percent | Episode95% half-width pp |
| --- | ---: | ---: |
| Native cosine5 |96.2500|0.5522|
| Null-only identical rotating ensemble |96.3167|0.5545|
| Structured generation |96.2500|0.5638|
| Structured soft audit |96.2500|0.5561|
| Structured incremental audit PRIMARY |96.2833|0.5669|
| Structured shuffled audit |96.2500|0.5561|
| Content-only generation |96.2500|0.5522|
| Content-only soft audit |96.2667|0.5449|
| Content-only incremental audit |96.3500|0.5336|
| Content-only shuffled audit |96.3000|0.5598|
| Position-shuffled generation |96.2667|0.5606|
| Position-shuffled soft audit |96.2500|0.5677|
| Position-shuffled incremental audit |96.2333|0.5516|
| Position-shuffled shuffled audit |96.3500|0.5476|
| Historical fixed3+2 primary |95.4667|0.7044|

Primary paired differences: versus generation+0.0333±0.1228pp, soft audit+0.0333±0.1228pp, shuffled audit+0.0333±0.1136pp, content-only−0.0667±0.1670pp, position-shuffled+0.0500±0.1351pp, null ensemble−0.0333±0.1915pp, cosine5+0.0333±0.1915pp, previous fixed3+2+0.8167±0.4637pp. All inferential comparisons are conditional descriptive intervals on the reused pool; no best-bank selection or target gains. Only the comparison with the old protocol is clearly positive across its interval, and that comparison changes fitting and audit counts as well as aggregation.

Primary corrects20/hurts18 versus cosine5; corrects19/hurts21 versus null ensemble; corrects7/hurts5 versus identical generation ensemble. Relative to the old protocol it corrects88/hurts39. Null ensemble itself corrects11/hurts7 versus cosine5. The rule method's recovery from the old3+2 drop is therefore not evidence of an independent rule-audit benefit. A pure rotation effect has not been isolated from3-versus4 generation count or fold aggregation.

Structured primary mean eligible candidates5.3593/8 per fold/pair; null mass17.7791% versus generation11.0915%. The five individual primary folds have accuracies95.9667/96.0667/95.7167/96.0667/95.9833%; fold positions were not selected. Content-only's slightly higher mean and shuffled controls' results are reported, not promoted into a query-selected method.

Conclusion within this fixed bank: rotating4+1 usage avoids most of the loss under fixed3+2, but independent auditing still yields no reliable classification increment over the null ensemble, generation ensemble or full5 cosine. Stability of a measured difference is distinct from its incremental predictive value. The computational latent measurements have not demonstrated the desired reliable class-pair rules. This does not rule out semantic or relational measurements with different supervision; those are untested here.

Curated result: experiments/results/rotating_rule_audit_pilot_20261012.json. Git base751a9e11c68ae78d0b21a3152495f04ae60ba92a with dirty snapshots; runner SHA256 ae4db5e4eeefc590a5a9f76dba5e2b0d8e5fb6be3ab4938f8c75f317df8680dd; independent auditor246f282d05857924beca5f8fc6b1a8a921be73d4d6cc2b7bd1407f6a0b45215a; unchanged measurement module717ef0f8f2076e5de6accc7dbb4d23e5853aaaba00eb018f76b619961b2d795b. Both stages archive the same pre-result protocol and configuration. Curated JSON records complete input/code/data hashes, environment, seed1600, actual commands, all methods, transitions and passed audits. No imported baseline/raw data changed; no large artifacts staged or committed.

Actual commands, in order:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 120 bash scripts/run_python.sh scripts/run_rotating_rule_audit.py --stage analysis --smoke
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 180 bash scripts/run_python.sh scripts/audit_rotating_rule_run.py experiments/runs/20261012T042350_542012Z_rotating_rule_analysis
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 180 bash scripts/run_python.sh scripts/run_rotating_rule_audit.py --stage analysis
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 180 bash scripts/run_python.sh scripts/audit_rotating_rule_run.py experiments/runs/20261012T042420_228098Z_rotating_rule_analysis
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 120 bash scripts/run_python.sh scripts/run_rotating_rule_audit.py --stage rotation --analysis-run experiments/runs/20261012T042420_228098Z_rotating_rule_analysis --smoke
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 180 bash scripts/run_python.sh scripts/audit_rotating_rule_run.py experiments/runs/20261012T042637_752137Z_rotating_rule_rotation
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 600 bash scripts/run_python.sh scripts/run_rotating_rule_audit.py --stage rotation --analysis-run experiments/runs/20261012T042420_228098Z_rotating_rule_analysis
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout --signal=TERM 180 bash scripts/run_python.sh scripts/audit_rotating_rule_run.py experiments/runs/20261012T042736_504026Z_rotating_rule_rotation
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 bash scripts/run_python.sh scripts/summarize_rotating_rule_audit.py experiments/runs/20261012T042420_228098Z_rotating_rule_analysis experiments/runs/20261012T042736_504026Z_rotating_rule_rotation --smoke experiments/runs/20261012T042637_752137Z_rotating_rule_rotation
```
