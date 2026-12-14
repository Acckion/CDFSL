# Single same-class support replacement and adaptation trajectories

Fixed before replacement outcomes, 2026-11-06. The user authorized detailed
experiments, observation, clear visualizations and analysis, without a compute
ceiling and with permission to use any GPU. The scope is the overfitting
mechanism in CDFSL, not a new regularizer or margin/TIR method.

## Question and competing explanations

Trace whether small changes in class-balanced support induce unreliable class
preferences, and whether adaptation amplifies them into confident new-image
decisions. Candidate explanations include limited class/subtype coverage,
sample/label heterogeneity, few-sample readout estimation, and an additional
effect of representation adaptation. Strong argmax sensitivity can also reflect
small score changes near ties. Large representation movement or data sensitivity
alone does not establish the mechanism.

The completed study found strong support dependence even with frozen visual
features. Therefore this protocol does not assume a visual-encoder origin.
Joint versus one-side training does not precisely identify causal contributions.

## Fixed design

Reuse all eight registered tasks (episode40/41) from the completed trajectory
study: CropDiseases, EuroSAT RGB, ISIC 2018 Task 3, ChestX. These remain development
tasks; episode identifiers do not restore independence or eliminate image overlap.
Retain the125 image order, names, prompts, immutable file hashes and preprocessing.

Reference training uses25 support A images. Each counterfactual replaces exactly
one A slot with one same-class B image. For each class choose the first two B
images as candidates, without consulting replacement results; each of25 slots
uses both candidates separately. The other three B images/class form a fixed
15-image heldout group. All75 queries remain fixed and cannot be replacements.
Every fit still has exactly five images/class and25 total; the other24 slots
remain identical. The removed image is unseen in that counterfactual, while the
inserted B image is seen. Roles must reflect each actual fit.

Train reference plus50 replacements per task under joint seed0, joint seed1,
vision-only seed0 and text-only seed0:8*51*4=1632fits. Add one identical-data
joint seed0 repeat per task (eight shams), for1640fits. Seed0 comparisons are fully
paired across modes. Seed1 is a joint-only replication and must not be pooled
into an unmatched mode comparison. No result selects a position/candidate to
train on or delete, and no query selects a checkpoint or hyperparameter.

Each fit starts from the identical initialization for its task/seed, fresh
optimizers, and the same permutation/dropout random stream. Preserve imported
CoOp/LoRA behavior and optimizer settings, SDR off. No augmentation or objective
change is introduced. Preserve training-only attention behavior for this study.

## Observation and implementation checks

Native evaluation observes all125 images after every update, including step0.
Batch125 reduces monitoring overhead; this differs from the old batch15 and can
change half-precision rounding. Recompute all references at batch125; never
substitute old logits for the paired comparison. Monitoring restores frozen
weights and all random streams exactly.

Save native logits, raw final image/text features, and all12 visual-block CLS
states for15 fixed probes (first A,first Q,third B image/class). The selected A
probe can become removed; report that actual role. All Q and heldout probes
remain untrained. Keep pre-update training loss, permutations, gradient/update
norms, source/environment/data hashes, and per-fit settings/results. Save exact
resume states every10steps; retain final adapters and reference checkpoints at
0/1/5/10/20/50/100. Completed optimizer resume files are temporary infrastructure.

Model reuse is permitted only after proving reset adapters/frozen state and
fresh optimizer/RNG reproduce fresh construction exactly. Dynamic file locks
prevent duplicate workers. Smoke checks compare original training, monitored
training, resume, and reused-model reset. No formal runs before passing checks.

## Prespecified analysis

For every replacement compare its new outputs to its task/mode/seed reference
at each step. Report native prediction flips, probability total variation,
centered-logit RMS (remove the across-class mean), query accuracy/CE and confidence
changes, corrections/harms versus the reference, and actual image/parameter
changes. Keep fixed-Q75,fixed-heldout15,common-training24,removed and inserted
images separate. Compare the replaced class with the other query classes.

Describe influence distributions over all25positions, candidate and seed
replicability, timing relative to common-support fit, and mode heterogeneity.
Report effects on both full score vectors and discrete predictions. A late
increase or gradient correlation alone does not establish amplification cause.
Class-center changes are centered across classes before comparing roles, to
reduce common displacement; this is not an identified true/noise decomposition.

Visualizations should include position-by-step heatmaps, score-change versus
prediction-flip comparisons, candidate/seed consistency, class influence matrices,
paired per-image probability curves, removed/inserted image panels and layer/text
feature changes. Provide all cases, not only large effects. High/low effects
selected after completion are illustrative development cases, not a selector.

Primary endpoint stays100; intermediate curves describe dynamics, not an
early-stopping rule. Independent recalculation must check key paired results.
The finite replacement identifies a training-data intervention. A mechanism
requires a subsequent specific information/update intervention and matched
controls; this study must not claim that step has already occurred.
