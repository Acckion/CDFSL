# Support screening and the prior induced by leave-one-out

Completed and independently audited. The preset5way5shot benchmark is balanced, with a specified uniform target prior. OrdinaryLOO leaves4images of the held class and5of the others. Empirical fold priors/intercepts can then penalize the held class. This is a known distributional-bias mechanism: [Austin et al., Science Advances2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12662204/), not a new classifier contribution.

The main intervention changes only the explicit prior/intercept while retaining the same24trainingimages and all feature/statistical fitting settings. Four feature banks and existing GDA/head readouts are reused. No joint-adapted supportLOO, new neural training, model download or GPU inference. The balanced5fold control trains20images,4perclass, so it also changes geometry and is not an isolated prior intervention.

| Readout | Empirical-prior LOO | Fixed-uniform-prior LOO | Balanced5fold |
| --- | ---: | ---: | ---: |
| F0_RIDGE | 49.5 | 56.0 | 54.5 |
| V_RIDGE | 64.0 | 68.0 | 68.0 |
| C5_RIDGE | 35.0 | 41.5 | 46.0 |
| M5_RIDGE | 41.0 | 46.0 | 50.0 |
| F0_GDA | 54.0 | 54.0 | 56.0 |
| V_GDA | 68.5 | 68.5 | 70.5 |
| H_ALL | 61.0 | 62.0 | 64.5 |
| H_HEC | 64.0 | 65.5 | 64.0 |

F0_RIDGE uses512D frozen CLIP features; V_RIDGE uses2048D Qwen visual means. C5_RIDGE uses the original CLIP5class logits, and M5_RIDGE the stored VLM category-compatibility contrasts. Their original preprocessing is preserved. H_ALL/H_HEC use the same448heads or support-ranked20heads at temperature10.

| Frozen CLIP ridge LOO | CropDiseases | EuroSAT RGB | ISIC 2018 Task 3 | ChestX |
| --- | ---: | ---: | ---: | ---: |
| Empirical prior | 92 | 66 | 26 | 14 |
| Fixed uniform prior | 92 | 70 | 36 | 26 |

The F0ridge6.5pp increase meets the registered5pp diagnostic threshold. All fixed plain ridge/GDA/all-head classifiers preserve every previously correctLOOdecision under the prior-only correction. Selected-head ranking is refit under each prior and is not claimed to be an intercept-only fixed-classifier intervention. An intercept-only toy gives0%empiricalLOOversus20%uniform/balancedvalidation on the balanced25labels; it is not an image-classification result.

With all25support, empirical and specified priors are exactly1/5. All available full-fit single-vector predictions remain identical, including existing query features; head models have exactly zero prior adjustment and unchanged full-fit selection. The semantic5D bank has no new query inference: its full-fit parameters remain identical. This study changes the validation interpretation, not any reported query accuracy.

Counterfactual uniform-prior eligibility retains the original outcomes: all-headpasses; selected20fails (ChestX22%below24%floor); semantic5Dfails (ChestX18%below20%floor). The balanced5fold secondary passes those small-sample floors, illustrating protocol sensitivity; its different training size/statistics do not justify replacing the primary correction or promoting a candidate. No candidate is automatically reopened.

Interpretation: some prior support screenings understated available discrimination, especially for regularized weak-signal readouts. This does not establish that all earlier failures were artifacts, that correctedLOOis unbiased, or that a new comparison rule generalizes. Existing query comparisons and the failure to beat matched strong controls remain valid. Updated workspace validation guidance is in docs/EXPERIMENT_RULES.md; future protocols must be fixed before results.

Resources: CPUprepare0.487s, diagnosis29.128s, independent audit29.658s; GPU0. AllLOOandbalancedfoldpredictions independently replayed bySVDand spectralGDA. Code commit751a9e11c68ae78d0b21a3152495f04ae60ba92a; commands/environment, raw predictions, source/data/model hashes: `experiments/runs/20261019T122922_688066Z_support_prior_shift`. Curated numerical results: `experiments/results/support_prior_shift_20261019.json`.
