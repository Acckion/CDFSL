# Experiment protocol

## Dataset contract

Canonical names: CropDiseases (38 PlantVillage color classes), EuroSAT (10 RGB classes), ISIC (2018 Task 3 training images, 7 classes in CSV order MEL/NV/BCC/AKIEC/BKL/DF/VASC), ChestX (7 single-label classes: Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumothorax). For ChestX exclude multi-label rows, No Finding, Pneumonia, and other diseases, following IBM's benchmark loader.

Sources: https://github.com/IBM/cdfsl-benchmark ; https://zenodo.org/records/7711810 ; https://challenge.isic-archive.com/data/ ; https://github.com/spMohanty/PlantVillage-Dataset ; https://nihcc.app.box.com/v/ChestXray-NIHCC . Cite dataset papers and follow source licenses. PlantVillage raw/color is an alternative source; do not assume its pool is identical to the benchmark's Kaggle train split. Report this difference explicitly until verified against published filelists.

Raw archives live in datasets/raw/. Prepared images and novel.json live in datasets/<canonical-name>/. JSON paths are absolute to match the current loader; regenerate after moving the workspace. novel.json denotes the target evaluation pool, not a newly invented class split. Do not create base/val copies of this same pool.

## Default study design

Use 5-way, 1/5-shot as the primary study; add 20/50-shot for historical benchmark comparisons. Use 15 queries per class and 600 episodes per seed, seeds 0/1/2. These are workspace defaults, not a claim that every historical paper used this protocol. Store fixed episodes before comparing methods. Support and query must be disjoint without replacement. Patient/lesion-level disjointness is required when claiming patient/lesion generalization; image-level benchmark results must state their limitation.

Train or select hyperparameters on an explicitly declared source/validation domain. No target query-label supervision or target-test checkpoint selection. The source domain is not supplied in this workspace; miniImageNet source training requires separate preparation. State CLIP pretraining provenance and distinguish CLIP transfer from historical ImageNet-only challenge eligibility.

## Reproducibility and reporting

Record Git commit and dirty diff, complete command/config, Python/PyTorch/CUDA/driver/GPU versions, dependency lock or pip freeze, CLIP weight hash, data provenance and archive SHA256, index SHA256, class order, prompts, preprocessing, trainable modules, optimizer/schedule, and seeds. Use unique run directories under experiments/runs/<timestamp>_<method>_<dataset>_<shot>_<seed>/.

Report mean episode accuracy (%) and 95% confidence interval, per dataset/shot/seed. Specify the CI calculation; the baseline uses 1.96 * episode std / sqrt(N). Report variation across seeds separately. Preserve per-episode accuracy for paired comparisons, failures, peak GPU memory, and runtime. Do not report the best seed as the primary result.

Start with baseline reproduction, then change one factor per ablation. Keep backbone, prompts, preprocessing, episode identities, and training budget fixed for comparable runs.

## Balanced support validation (2026-10-19)

For the preset balanced target episodes, declare the target class prior from the benchmark design, without estimating it from query labels. In a 5-way 5-shot leave-one-out fold, the held class has 4 training images while the others have 5. Empirical class priors and free classifier intercepts can therefore systematically depress the held class. When using this validation to assess a frozen classifier, keep the known target prior fixed and report the choice explicitly. Exact class-balanced folds are another option; record that leaving one image per class trains a 4-shot model. Neither approach eliminates all differences between validation and the full 5-shot fit. Freeze the validation protocol before outcomes, rather than choosing the best validation variant afterward.

Held-out support labels must also remain outside feature adaptation. A leave-one-out readout on features from CoOp/LoRA already trained on all support is not held-out validation; refit adaptation on each training fold or restrict that validation to frozen features. Within-class holdout is unavailable at 1-shot, so the 5-shot procedure does not apply there.

The verified prior/intercept effect and counterfactual historical eligibility are recorded in experiments/results/support_prior_shift_20261019.json, informed by Austin et al., Science Advances 2025, doi:10.1126/sciadv.adx6976. Historical gate outcomes remain recorded under their actual settings. Revised validation scores are not query-accuracy improvements and do not automatically reopen rejected candidates.

## Problem-driven evidence chains and adaptive reuse (2026-10-20)

Keep one main research question active rather than cycling through components. A testable modification is not by itself a research idea. Before launching another method intervention, state all four: the specific baseline failure condition, distinguishable competing mechanisms, the targeted modification implied by the proposed mechanism, and outcomes that would overturn it. If these cannot be stated, consolidate existing evidence and characterize the problem first. Do not invent a mechanism to justify an already written implementation.

Separate four claims: an additional representation contains useful information; support can identify the useful information or rule; a model can acquire and execute it; using it improves new-image classification. Evidence for one does not establish the others. Better teacher alignment is not automatically acquisition of decision-relevant information. Keep actual finite training and classification outcomes distinct from endpoint gradients, representation similarity, support fit and idealized counterfactuals.

Separate resource-allocation decisions from scientific conclusions. Failure of a small pilot's continuation gate can justify not expanding that implementation; a confidence interval crossing zero normally means insufficient evidence at its precision, not evidence of no effect or rejection of a broad idea. Use an explicit effect-size/equivalence criterion and adequate precision before ruling out a practically meaningful effect. A local gradient result is conditional on its parameterization, state, objective and displacement scale; it does not adjudicate a full training trajectory. Technical failures are not scientific rejections. Preserve original measurements, preregistered gates and decisions, adding dated interpretation corrections rather than silently changing old outcomes.

Treat tasks whose query outcomes have guided exploration as development data, including when labels were never backpropagated. A newly registered loss or method does not restore independence of previously inspected tasks. A historical holdout may support its original prespecified comparison, but once its outcomes inform further research it is not a fresh holdout for that research. The core80tasks currently reused across studies (four domains, episode0-19) and especially the eight episode0/1 tasks are development data now. The usage audit and claim boundaries are recorded in experiments/results/research_evidence_reset_20261020.json; this is not an exhaustive inventory of every older workspace task.

Any future confirmation needs an explicit prior-exposure and overlap check at the level of the claim. New episode numbers alone are not proof of fresh images or unseen outcome information. An image-disjoint generalization claim requires separation from development images; patient/lesion claims additionally follow the dataset contract. Freeze the substantive hypothesis, method and analysis before opening confirmation outcomes. Do not turn an uncertain result into a new method or search its variants on that same confirmation set. Evidence insufficiency should motivate a justified precision decision or competing-explanation analysis, not automatic abandonment or automatic expansion.

## Known baseline limitations

network_test_coop_lora.py hardcodes seed=0 and 16000 evaluation episodes, despite a CLI seed option. Its query count is 15. Its feature path is derived from the checkpoint path. It requires a source checkpoint and CUDA. Dataset defaults point at the author's old absolute directory: always pass -data_path explicitly. SimpleDataset/SubDataset can silently substitute another image after a load failure, and SubDataset repeats small classes. Validate all images and sampling constraints before publication. These issues are documented here; imported model behavior has not been changed by workspace setup.
