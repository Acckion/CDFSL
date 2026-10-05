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

## Known baseline limitations

network_test_coop_lora.py hardcodes seed=0 and 16000 evaluation episodes, despite a CLI seed option. Its query count is 15. Its feature path is derived from the checkpoint path. It requires a source checkpoint and CUDA. Dataset defaults point at the author's old absolute directory: always pass -data_path explicitly. SimpleDataset/SubDataset can silently substitute another image after a load failure, and SubDataset repeats small classes. Validate all images and sampling constraints before publication. These issues are documented here; imported model behavior has not been changed by workspace setup.
