# Research focus: explain a mechanism of overfitting in CDFSL

User steering, 2026-11-06: the objective is a more detailed explanation of how
overfitting occurs in CDFSL. It is not to rediscover overfitting, list generic
regularizers, or treat support sensitivity itself as a mechanism.

This note does not amend the completed trajectory study's registered protocol
or numerical results. This note records the research scope; it launches no new
GPU experiment or method sweep.

## What the completed observations establish

The eight-task development study documents domain-dependent transfer of
adaptation, train/unseen-image gaps, prediction changes, and support/seed
sensitivity. Representation movement, center alignment, posterior confidence,
layer movement and support sensitivity are descriptive observations. They do
not establish a causal account of overfitting.

CropDiseases and EuroSAT RGB supply useful contrasting successful cases in this
study. Large movement occurs alongside successful transfer too. A candidate
mechanism must explain the difference in usefulness, rather than simply the
presence or size of movement. The cross-domain comparison alone does not
identify domain shift as the causal variable or prove a CDFSL-exclusive effect.

## One provisional account worth making precise

Few target examples may yield an empirical class-discriminating direction that
contains substantial sampling error. Feature adaptation may amplify that error
and encode it in the visual representation, instead of only fitting a readout
on fixed features. Seen examples then become well separated and aligned to
class text directions, while same-class unseen examples need not share the
induced discriminating change. Domain-dependent class signal and within-class
variation are possible conditions under which this occurs, not facts already
established by the four-domain comparison.

This is a candidate causal chain, not a mechanism conclusion. Terms such as
"sample-specific direction" must be independently operationalized using
support perturbations, cross-fitting, representations, or identifiable image
attributes; defining them merely as whatever hurts query accuracy is circular.
Raw image/parameter movement does not measure discriminative information.

## What would constitute progress toward a mechanism

1. Locate a specific measured change and its origin in support information and
   optimization. Separate class-dependent changes from common feature movement.
   A late-layer activation change alone does not identify a harmful layer.
2. Explain how that change affects actual new-image decisions over finite
   training. A one-step gradient, feature-pairing algebra, or correlation alone
   cannot establish the full-trajectory account.
3. Intervene selectively on the proposed change and compare matched controls:
   changing update magnitude, training length, or capacity can itself alter
   overfitting. An improvement after generic weakening is insufficient to
   validate the proposed mechanism.
4. State overturning outcomes. If the proposed component is not amplified, its
   selective intervention does not specifically affect new-image behavior, or
   a competing explanation accounts for the observations, revise the account.

Replacing a few support examples is a localization tool: by itself it shows
sensitivity, not the cause of sensitivity. Extra labeled examples used for
mechanistic diagnosis must stay separate from the 5-shot training protocol;
query labels may not determine the training intervention or checkpoint.

Competing explanations include class coverage and sample/label heterogeneity,
information or readout limitations in pretrained features, optimization effects,
and the imported model's training/evaluation behavior. Preserve the imported
baseline and separate implementation checks from scientific interventions.

## Working discipline

Keep one falsifiable mechanism question active. Do not automatically turn a
new metric, perturbation, or improved regularizer into a research contribution.
Discuss the substantive causal claim and alternatives with the researcher;
delegate faithful implementation, paired manifests, logging and verification
to the agent. A research idea needs a mechanism-specific prediction and a
discriminating intervention before a new method search.
