# Repairing comparison slot redundancy

Started 2026-10-08, user authorized optimization of the source-learned comparison module. Read `docs/EXPERIMENT_RULES.md` before changes. Preserve the old module, old final checkpoint, imported baseline, raw data and target protocol. This round uses source training/validation only; no target images or labels enter optimization or selection.

## Hypothesis and changes

Original source-validation slot directions were highly redundant (mean pairwise cosine0.99856). Code inspection identifies two possible contributors: small initial seed vectors receive a common support-context residual, and every slot independently normalizes attention over all patches, allowing identical evidence selection. These are hypotheses about the failure mechanism, not experimentally established causes.

Three predeclared progressive repairs share parameter counts, seeds, optimizer, source data,600 episode assignments and fixed final-step checkpoints:

1. `residual`: normalize each learned slot seed, subtract the common component across slot context vectors, and bound each centered context vector to norm0.1 before the residual. No raw-vector orthogonality penalty.
2. `competitive`: additionally normalize patch-to-slot responsibilities across slots, then normalize patch pooling separately within each slot. This borrows the competition principle of [Slot Attention](https://proceedings.nips.cc/paper_files/paper/2020/file/8511df98c02ab60aea1b2356c013bc0f-Paper.pdf), not its full iterative architecture.
3. `diverse`: additionally penalize **actual support attention-map cosine overlap** with coefficient0.1 and slot-coverage KL with coefficient0.01. The regularizer is fitted from support only; changing source query images cannot change it. Task losses remain unchanged, so coverage/difference is not the sole training objective.

Identical normalization/symmetry rules apply to both sides of a class pair. Query input cannot alter generated questions. No positional embeddings are introduced; differing fixed locations cannot trivially satisfy diversity. Non-overlapping maps still do not establish semantic roles, useful category differences, or causal evidence.

## Protocol and checks

Reuse original verified frozen CLIP source caches from `experiments/runs/20261008T011553_610159Z_comparison_questions_source/`:2048 training images from64 classes,256 validation images from16 disjoint classes. Array/index/cache hashes checked. Existing CLIP split-forward parity checks remain applicable because extraction and caches are unchanged. Each fresh head uses seed510; each600-step source training sequence uses seed710 and is asserted identical to every original support/query assignment. AdamW lr1e-3,weight_decay1e-4,gradient clipping5. Source-validation40 episodes use unchanged seed920. No checkpoint choice among steps.

Metrics on400 saved source-validation class-pair cases: slot direction cosine, actual support attention-map cosine, per-query A-minus-B slot-answer standard deviation, and fraction of distinct top1 evidence patches among slots. Also report source-validation classifier accuracy, original head88.6% and visual global prototype94.5%. The correlated cases are not independent trials. Direction diversity alone is insufficient; attend to map and answer differences plus classification.

Primary variant `diverse` is fixed in advance. Predeclared source feasibility gate for a later target test: source-validation accuracy at least88.6% **and** mean attention-map cosine at most0.8. This is a source-only decision rule, not a statistical significance threshold. Source validation may be used for method development; target query labels may not. No target test launched in this source-only round.

Budget: exactly three fixed source ablations, at most600 updates each, GPU3 preferred,3GiB allocation cap,2400-second external/internal total bound. Two-step real-cache smoke precedes the full run. No sweep or existing process stopped. Four numerical checks passed: competition/pooling normalization, support-only map regularization, swap/query invariance, and finite source gradients. Real-cache smoke completed3/3 variants in7.78seconds, no failures, excluded from research results.

Module: `scripts/diverse_questions.py`; runner: `scripts/train_diverse_questions.py`; config: `experiments/configs/diverse_questions_pilot.json`. Raw runs archive exact sources, environment, command, dirty diff, source hashes, training losses, per-episode source validation,400-case diagnostics and checkpoints under ignored `experiments/runs/*_diverse_questions/`.

## Completed results 2026-10-08

All three variants completed600 updates and40 identical source validation episodes, without failures. Run: `experiments/runs/20261008T030431_719290Z_diverse_questions`; elapsed929.76seconds (15.50minutes), peak PyTorch allocated memory0.098GiB. Command: `CUDA_VISIBLE_DEVICES=3 timeout --signal=TERM 2400 bash scripts/run_python.sh scripts/train_diverse_questions.py`. Base code commit751a9e11c68ae78d0b21a3152495f04ae60ba92a with archived dirty diff and exact untracked method sources. Full environment, source cache hashes and checkpoint receipts remain in the raw run. No target data used.

| Variant | Source accuracy % | Question cosine | Support map cosine | A/B answer std across slots | Mean distinct peak patches out of12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 88.60 | 0.99856 | 0.99985 | 0.00109 | 1.07 |
| Residual | 88.00 | 0.46094 | 0.96717 | 0.01571 | 2.84 |
| Competitive | 86.70 | 0.12064 | 0.81527 | 0.05347 | 4.53 |
| Diverse primary | 86.90 | 0.04509 | 0.33956 | 0.10438 | 9.21 |

The primary's paired accuracy difference is−1.70pp with an exploratory normal95% interval ±1.84pp. These40 episodes reuse a small256-image validation pool; this interval is not strong evidence of a population-level degradation. Nevertheless, its observed mean misses the predeclared88.6% gate, so no target experiment was launched. Global visual prototype remains94.5% on the exact same validation assignments.

Limiting common context separates question vectors but leaves evidence maps similar. Slot competition and support-map penalties additionally separate actual evidence and signed predictions. This supports a repair of measured redundancy; it does **not** demonstrate useful semantic comparison questions. Forcefully splitting evidence, equally averaging useful and unhelpful slots, or weakened episode-specific conditioning are possible explanations for the accuracy tradeoff, not established causes. No checkpoint or coefficient was selected from target query labels.

Audit script `scripts/summarize_diverse_questions.py` verified source cache/checkpoint hashes, identical validation classes/support/query assignments, disjoint roles, finite600-step training losses, and recomputed all400-case diagnostic means. Curated per-episode results and provenance: `experiments/results/diverse_questions_pilot_20261008.json`. Four module tests, real-cache smoke, compilation and diff checks passed. Research conclusion: substantial slot redundancy is reduced, but useful discriminative specialization remains unresolved.
