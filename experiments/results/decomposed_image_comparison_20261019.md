# Two-image comparison prerequisite diagnosis

Completed and independently audited. Eight reused 5-way5-shot development episodes, two per target dataset. All200support images are evaluated by strict leave-one-out; no original query pair inference was launched because the fixed support screen failed. These are support pseudo-query results, not final target-query accuracy.

Reference: [DeCoDe](https://arxiv.org/html/2607.00125v1), including the appendix2B model study. This fixed existingQwen3-VL-2B/NF4/224px probe chooses one support representative per class; it is not the paper's full5shotaverage reproduction and is not a novel method. Each call receives two images plus fixed domain wording, no class names. Both image orders are averaged.

| Readout | CropDiseases | EuroSAT RGB | ISIC 2018 Task 3 | ChestX | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched representative cosine | 84.0 | 76.0 | 44.0 | 26.0 | 57.5 |
| Two-image comparator | 86.0 | 72.0 | 46.0 | 24.0 | 57.0 |
| All support visual ridge | 94.0 | 90.0 | 40.0 | 32.0 | 64.0 |
| All support visual GDA | 96.0 | 88.0 | 52.0 | 38.0 | 68.5 |

Representatives are selected only from allowed support by cosine to the Qwen visual class mean. For each held image, remove it before class means/representatives are computed. The matched cosine control uses exactly those images. The stronger ridge/GDA controls use all remaining24support images. Comparisons with them change both the scoring rule and the amount of support retained, so their advantage is not evidence against every possible multi-support comparator.

The comparator corrects18visual-GDAerrors but breaks41correct decisions: net-23/200, or-11.5pp. The predeclared maximum regret was10pp; all other eligibility conditions pass. No original-query pair inference, new fusion winner, prompt sweep, model download or neural fit followed the failure. Native yes/no token mass median0.999961 is format compliance, not confidence in class correctness.

A separate support-only score analysis was registered before GPU launch. On each task's largest fixed group with identical representatives, interaction energy is the squared two-way-centered residual divided by squared class-centered score energy. All8groups are eligible; ratios range51.2%–96.4%. Zero meet the preregistered candidate-prior-dominance pattern. Independent projector-matrix and balanced-accuracy replay passes. This rejects that narrow explanation; it does not establish faithful semantic comparison or a different cause. No prediction correction or main gate changed.

Interpretation: the current two-image interface does respond to image combinations, but it does not outperform ordinary cosine on matched representatives. The useful evidence found in the previous observer study remains available through stronger independent readouts. Stop this fixed single-representative comparator; the broader support-derived-criterion question remains open. No new publishable mechanism or robust four-domain gain is claimed.

Resources: GPU288.395s including all load/smokes/hashes/support analysis; peak2.335938GiB. CPUprepare26.823s; independent main audit45.408s; registered score analysis+independent replay0.230s. All within fixed caps. Baseline imported code/parameters unchanged, SDRdisabled joint baseline retained.

Code commit: 751a9e11c68ae78d0b21a3152495f04ae60ba92a. Exact source snapshots, commands/environment, model/data hashes, all280representative plans and200case predictions: `experiments/runs/20261019T115600_969340Z_decomposed_image_comparison`. Config: `experiments/configs/decomposed_image_comparison.json`; curated numerical results: `experiments/results/decomposed_image_comparison_20261019.json`. New focused reading: `docs/literature/comparison_measurement_boundaries_20261019.json` (ASK preprint and ICML2026 LCSE).
