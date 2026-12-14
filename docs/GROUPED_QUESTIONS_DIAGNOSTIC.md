# Class-group-conditioned comparison questions

Started2026-10-08 after user authorized the proposed source-only class-relation experiment. Read `docs/EXPERIMENT_RULES.md` before edits/runs. Preserve imported CLIP baseline (CoOp,LoRA,SDR), original comparator, prior diversity module, raw source data and target manifests.

## Hypothesis and implementation

The original `ComparisonQuestions.questions` operates on the concatenated support key set. Its attention is invariant to a permutation of that set and receives no class-group information. Later answering and classification do use class membership, so the **entire classifier** is not label-agnostic; the identified omission specifically concerns question generation. Inferred visual clusters could indirectly correlate with classes, but explicit within/between-group evidence cannot enter that original generator.

`GroupedQuestions` starts with the prior diverse module's preliminary12 questions. For each preliminary slot, pool normalized support keys separately in each image; derive channel-wise between-class squared mean differences and summed within-class population variances. Normalize both by their sum plus1e-5, concatenate union mean content, and transform with a shared384→128→128 GELU network. A normalized relation-context residual of norm0.5 updates each question. These statistics are symmetric under A/B swap and invariant to image order within classes. No fixed class-ID embeddings, positional embeddings or query conditioning are added.5-shot variance estimation is noisy; this experiment makes no1-shot claim.

Two fixed variants have equal trainable parameter counts and identical initialization:

- `union`: the relation network sees union mean, zero between-class component and union variation, without label grouping.
- `grouped` (predeclared primary): the same network additionally receives actual class-group between/within statistics.

Final support pooling, query pooling, support-instance similarities, reject head, equally averaged slot probabilities, ten pair aggregation and source task losses remain the previous equations. Previous support-map overlap0.1 and coverage0.01 penalties remain fixed. A fixed-question test with nontrivial normalization weights verifies readout parity with the prior diverse module. This controlled repair is not a novelty claim or a reproduction of FEAT/TPMN.

Literature context: [FEAT §4.1–4.3](https://arxiv.org/html/1812.03664) uses class prototypes for task-adapted embeddings and a class-consistency objective. Its exact method differs from the present pair-conditioned question generator. [TPMN](https://openaccess.thecvf.com/content/ICCV2021/html/Wu_Task-Aware_Part_Mining_Network_for_Few-Shot_Learning_ICCV_2021_paper.html) provides related task-conditioned local-part filters; its official abstract and indexed method text were consulted this round, not the full PDF (fetch failed). Task-aware feature generation is existing work; grouping sensitivity alone is not innovation.

## Protocol and diagnostics

Reuse verified frozen CLIPblock8 source caches:2048 train images/64 classes,256 validation images/16 disjoint classes;7×7 tokens,width768. No source feature extraction change or additional target data. Runtime checks all source cache/index hashes. Exact600 saved source episodes(seed710), fresh model seed510, AdamW lr0.001/weight_decay0.0001/gradient_clip5; fixed final-step checkpoints, no checkpoint selection.40 source validation episodes(seed920), each5-way5-shot5-query/class, with identical support/query assignments. Training and validation queries never generate questions; source query labels supervise source task learning as before. They are different images from support, not an extra target protocol or an added support leave-one-out objective.

Two tests specifically isolate grouping:

1. Across400 validation class-pair cases, reorder the exact same ten support images into two fixed mixed groups and measure the L2 change of questions. Original and union should be invariant up to numerical error. Sensitivity is necessary, not sufficient.
2. Evaluate the same source queries with questions generated from the fixed mixed groups, **retaining original correct groups for all answering, prototypes and scoring**. Compare true-generation vs mixed-generation source accuracy. Do not shuffle labels in final scoring. Re-grouping need not lower accuracy unless the original grouping was useful.

Also measure actual support attention-map overlap, question-vector cosine, slot A/B answer standard deviation and distinct attention peak fraction using the previous400-case diagnostic. All forty validation assignments match the original source reference; no target images or labels are used for optimization, selection or gates.

Predeclared source gate: grouped accuracy≥original88.6%, grouped accuracy>equal-capacity union, grouped true-generation accuracy>mixed-generation accuracy, mean regrouping question L2>0.001. These observed-mean criteria are engineering feasibility checks, not statistical significance thresholds. This round has no target run. Source validation is reused for method development and should not be presented as an untouched final benchmark.

## Budget and verification

Exactly two source training variants,600 updates each, GPU3 preferred,3GiB process allocation cap,1800seconds total external/internal bound. No sweep or existing job stopped. Four numerical tests passed: partition sensitivity/control invariance, class swap/image order/query invariance, parity with old classifier for identical questions, finite gradients/equal parameter count. Real-cache smoke completed both variants with2 updates each in6.25seconds, no failures; smoke excluded from research results.

Module `scripts/grouped_questions.py`; runner `scripts/train_grouped_questions.py`; config `experiments/configs/grouped_questions_pilot.json`; postprocessor `scripts/summarize_grouped_questions.py`. Raw run archives exact source files, source metadata, environment, command, hashes, train manifests, training losses, per-episode validation and diagnostic cases under ignored `experiments/runs/*_grouped_questions/`. Actual full results follow.


## Completed results 2026-10-08

Both variants completed600 updates and40 fixed source validation episodes with no failures. Run `experiments/runs/20261008T091424_407779Z_grouped_questions`;616.47seconds (10.27minutes), peak PyTorch allocated memory0.103GiB. Command: `CUDA_VISIBLE_DEVICES=3 timeout --signal=TERM 1800 bash scripts/run_python.sh scripts/train_grouped_questions.py`. Base commit751a9e11c68ae78d0b21a3152495f04ae60ba92a with exact changed source files and dirty diff archived. Training/cache/checkpoint/source metadata hashes and all600 training/40 validation assignments audited.

| Module | Source accuracy % | Mixed-generation accuracy % | Mean question regrouping L2 | Actual map cosine |
| --- | ---: | ---: | ---: | ---: |
| Original | 88.60 | Not re-evaluated | 0.00000010 | 0.99985 |
| Prior diverse | 86.90 | Not re-evaluated | Not measured | 0.33956 |
| Union control | 87.30 | 87.30 | 0.00000008 | 0.36242 |
| Grouped primary | 87.20 | 87.20 | 0.11155 | 0.35044 |

Grouped minus union is−0.10pp with an exploratory paired95% interval ±1.13pp. Grouped true minus mixed is0.00pp ±0.28pp. Grouped minus original is−1.40pp ±1.40pp. CI uses1.96*population episode standard deviation/sqrt(40); correlated episodes reuse a small validation pool and are insufficient for a strong population-level claim. Predeclared source gate fails; no target test launched.

A bounded CPU forward-only audit recomputed both true/mixed predictions for all40 episodes and exactly reproduced recorded correct counts. On1000 queries, union changes0 predictions; grouped changes3 predictions (0.3%), including1 true-grouping correct/mixed wrong,1 true wrong/mixed correct, and1 wrong under both. Mean absolute five-way accumulated score change is0.00512 (union2.37e-8). Saved questions' mean regrouping L2 increases to0.11155, while final decisions are largely invariant. This is evidence that this particular generator/readout combination is weakly affected by grouping, not proof that all group-conditioned comparison models fail or that averaging alone causes the failure. No representation semantics or causal category evidence has been established.

All four numerical checks, true-cache smoke, compilation and diff checks passed. Curated results: `experiments/results/grouped_questions_pilot_20261008.json`. Raw per-query scores/predictions remain in ignored `source_response_audit.json`. Query accuracies were canonicalized to exact25-query integer counts after checking deviations<1e-4pp, preventing GPU/CPU rounding from creating artificial positive gains; raw metadata is preserved, and its failed gate agrees with the audited gate. After completion, runner accuracy reporting was changed to integer counts for future runs; training and checkpoint behavior are unchanged, and this run's original runner remains archived.

Conclusion: the missing class-group input is verified and repaired in a controlled module. The new questions respond to grouping, but the measured classification benefit is absent. Useful episode-specific comparison evidence remains unresolved.
