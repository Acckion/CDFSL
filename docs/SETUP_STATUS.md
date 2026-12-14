# Setup status: 2026-10-05

The workspace is initialized on Git branch main. Origin is https://github.com/Acckion/CDFSL.git . Local commits are saved. Git HTTPS push failed because this machine has no GitHub login credentials; remote synchronization is not complete.

## Verified target pools

| Dataset | Indexed images | Classes |
| --- | ---: | ---: |
| CropDiseases | 54305 | 38 |
| EuroSAT RGB | 27000 | 10 |
| ISIC 2018 Task 3 | 10015 | 7 |
| ChestX single-label subset | 25848 | 7 |

All indexed images passed complete RGB decoding with Pillow. NIH raw data contains all 112120 PNG images across 12 downloaded archives. EuroSAT's archive MD5 matches the official Zenodo checksum. See data-manifest.json for all archive/index SHA256 values and class counts.

There are 24 episode manifests under datasets/<name>/, covering shots 1/5 and seeds 0/1/2. Each contains 600 five-way episodes with 15 queries per class. All 14400 episodes were checked for correct class labels, unique image indices, disjoint support/query sets, and matching data-index hashes. The imported baseline does not yet consume these manifests.

CropDiseases uses the original PlantVillage repository's raw/color pool. Its identity with the historical Kaggle benchmark pool has not been verified. Treat direct comparisons with published benchmark numbers accordingly.

## Environment and experiment limitations

The primary environment is now Conda `cdfsl` under `.conda/envs/cdfsl`, managed by workspace-local Miniforge. It contains Python 3.11.16, PyTorch 2.5.1+cu124, torchvision 0.20.1+cu124 and pinned baseline dependencies. See ENVIRONMENT.md, environment.yml, conda-explicit.txt and requirements-conda-lock.txt. The previously verified `.venv` is retained; AICOMP is unchanged.

The inherited CUDA 12.1 LD_LIBRARY_PATH caused the earlier undefined symbol __nvJitLinkComplete_12_4 failure. The new environment's Bash activation isolates this path and restores it on deactivate; the process wrapper provides the same isolation without activation. AICOMP was not modified. CPU/CUDA imports and small random CoOp/LoRA forwards passed on all four datasets. No model training, pretrained checkpoint loading, or baseline accuracy reproduction was performed.

The supplied code already includes CoOp, LoRA and SDR. Source data and source-trained checkpoints were not supplied. Review EXPERIMENT_RULES.md for hardcoded evaluation settings and dataset-loader substitution behavior before experiments.
