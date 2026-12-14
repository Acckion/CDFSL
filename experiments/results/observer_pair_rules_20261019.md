# Support-audited rules from two frozen observers

The fixed class-pair selector **fails both mechanism and utility gates**. On 72 analysis tasks it reaches **68.00%**, identical to fixed equal auxiliary fusion, versus **68.02%** for the existing native-plus-Qwen fusion and 67.74% for one observer choice per episode. Its difference from equal fusion is **0.000 percentage points, paired 95% CI [-0.370, 0.370]**. No new router or soft-weight search is justified by this result.

## Question and fixed design

The preceding positive controls established useful complementary frozen DINOv3 and Qwen visual evidence. This tests a distinct question: can held-out support determine which observer provides the more reliable boundary for a particular class pair? It uses two stronger independent frozen priors than the earlier failed CLIP-only rule and gating tests. It does not measure named attributes or identify common object roles.

Exact datasets are CropDiseases, EuroSAT RGB, ISIC 2018 Task 3, and ChestX. Reuse the same 5-way 5-shot tasks with 25 support and 75 queries. Episodes 2–19 per domain give 72 analysis episodes and 5,400 query assignments; old episodes 0–1 remain descriptive. These are previously studied tasks, not a fresh image or patient-disjoint confirmation set.

Candidates are fixed: frozen DINOv3 default patch mean768 and frozen Qwen visual merger mean2048. Each uses the positive control's row-unit, support-centered/RMS ridge lambda 1 and known uniform class intercept. Balanced five-fold validation leaves one image per class out, fits on 20 images, and produces 25 out-of-fold support scores. Feature preprocessing is fitted separately on each training fold. Both feature banks stay frozen.

For each unordered class pair A/B, count each observer's binary correctness on the ten held-out support images belonging to those classes. Choose the better observer; use equal margins when counts tie. The same comparison criterion applies to both sides of the pair. No query labels, query statistics, native support logits, or features adapted on all support enter these audits. Four-shot validation to five-shot deployment remains a measured transfer limitation.

For a query, class-center and L2-normalize each five-class native/DINO/Qwen score vector. Each pair margin combines half the native margin and half the selected auxiliary margin. Sum antisymmetric margins for each class and divide by five. When every pair uses equal auxiliary weights, this exactly reduces to `0.5 native + 0.25 DINO + 0.25 Qwen`. Thus the primary keeps the baseline weight fixed and changes only the pair-specific comparison choice.

The native model is the archived 100-step CoOp plus both-encoder LoRA baseline, SDR disabled. The imported code also includes SDR. No model fitting, new image processing, downloads or GPU work occur here.

## Results and controls

| Readout | Accuracy (%) |
| --- | ---: |
| Native joint | 65.87 |
| Native + DINO, fixed | 67.41 |
| Native + Qwen, fixed | 68.02 |
| Fixed equal auxiliary fusion | 68.00 |
| One observer selected per episode | 67.74 |
| DINO/Qwen scores without native | 66.98 |
| Support-selected class-pair rules, primary | 68.00 |

| Primary minus reference | Difference (pp) | Paired 95% CI |
| --- | ---: | --- |
| Native | +2.130 | [1.481, 2.722] |
| Native + DINO | +0.593 | [-0.111, 1.259] |
| Native + Qwen | -0.019 | [-0.556, 0.538] |
| Equal auxiliary fusion | +0.000 | [-0.370, 0.370] |
| Episode selector | +0.259 | [-0.241, 0.815] |

Only ChestX improves over equal fusion: CropDiseases +0.000 pp, EuroSAT RGB -0.148 pp, ISIC 2018 Task 3 -0.148 pp, and ChestX +0.296 pp. The primary's per-domain accuracies are 96.59%, 94.59%, 53.70%, and 27.11%, respectively. Improvement over native is insufficient to establish rule-selection utility because the fixed extra-evidence controls already achieve that gain.

The episode selector uses overall five-way held-out accuracy, while pair selection uses binary audits; their comparison alone does not isolate class-pair identity. The matched permutation control does: independently shuffle each episode's ten support-derived choices among its class pairs, preserving its numbers of DINO, Qwen and tie choices. Query features and candidate rules remain fixed. Across 1,000 fixed permutations, the primary exceeds the mean by **+0.148 pp [-0.129, 0.410]**, and does not exceed the 95th percentile; one-sided permutation p = **0.166**. The observed class-pair assignment has no established advantage over this control.

The auxiliary binary probe covers ten class pairs and 30 relevant queries per pair. Selected boundaries achieve 82.565%, versus 83.139% for averaged boundaries: **-0.574 pp [-0.931, -0.208]**. Its 21,600 binary comparisons are dependent; resampling clusters by episode. This negative comparison alone cannot distinguish noisy rule selection from an ensemble advantage, which is why the permutation control and the additional descriptive analysis are reported separately.

All intervals use 4,000 paired bootstrap draws stratified over 18 episodes per domain, seed 83547. Permutation seed 83546 is combined with the fixed task index. No best permutation, threshold, pooling or weight is selected. Both registered gate groups fail; the original outcome remains unchanged.

## Posthoc scope analysis

After freezing and auditing the primary outcome, a separate descriptive analysis examines the realized binary query set. The maximum per pair over the two individual boundaries is 84.852%; including their equal mixture gives 85.370%, versus the fixed mixture's 83.139%. The latter difference is 2.231 pp [2.009, 2.468]. These query-labelled maxima are optimistic finite-test-sample bounds, **not deployable accuracies, population headroom guarantees, or upper bounds on five-way classification**. Selecting maxima on 30 queries per pair includes selection optimism.

Among 320 class pairs where both held-out support and query accuracy differences are nonzero, the preferred individual boundary agrees in 165 cases. This count is descriptive; imbalanced preferences and dependent pairs prevent interpreting it as 320 independent fair-coin trials. More directly, the actual selected binary rules exceed the corresponding shuffled-identity mean by only **+0.131 pp [-0.116, 0.372]**. The analysis therefore does not establish transferable class-pair-specific selection information. It also does not prove that every possible support-only selector must fail.

The posthoc script, source/audit hashes, commands, per-pair counts, bounds and intervals are retained in the run's `selection_scope.json` and archived analyzer. No primary gate, prediction or candidate was changed. Stop this fixed selector without promoting a softer weight or a new threshold from these query outcomes.

## Literature and implications

[LEC, ICML 2026](https://proceedings.mlr.press/v306/wang26a.html) emphasizes assessing error after routing and uses a held-out calibration set for its claimed selection-conditioned guarantees. Our overlapping cross-validation predictions and four-shot/five-shot change do not meet that calibration setup; no guarantee is imported. [Efficient Ensemble Selection from Binary and Pairwise Feedback, May 2026 preprint](https://arxiv.org/html/2605.09588v1) formalizes complementarity using best-member utility and failure-conditioned queries. Its committee coverage is different from selecting the correct answer without a query verifier. Focused reading and transfer boundaries are recorded in `docs/literature/observer_pair_rules_20261019.json`.

Two useful observers and complementary corrected-error sets do not automatically supply a support-derived decision rule. This experiment establishes failure of the fixed hard selection procedure, not a flaw in the unchanged baseline or a new theorem. A more complex comparison module would still need evidence that its available inputs predict transferable rule quality, and must outperform ordinary fusion under the same information budget.

## Reproducibility

Config `experiments/configs/observer_pair_rules.json`; run `experiments/runs/20261019T144712_486420Z_observer_pair_rules`; curated outcomes `observer_pair_rules_20261019.json`. Commit `751a9e11c68ae78d0b21a3152495f04ae60ba92a`, actual dirty diff, code/config/rules snapshots, environments, commands and parent/data/model hashes retained.

Synthetic constant-weight, duplicate-observer, query-independence and support-audit isolation checks passed. Independent primal SVD verifies every full fit and balanced held-out fit, all 80 task predictions, audit counts, choices, permutations, intervals and gates; maximum numerical error **1.94e-14**. Previous observer controls reproduce within 4.25e-15. Imported baseline hashes are unchanged. CPU preparation 11.1309 s, diagnosis 9.2125 s, audit 17.9187 s and posthoc scope 0.2463 s, total **38.5085 s**, within 300 s. GPU, new neural fits and model downloads: zero.
