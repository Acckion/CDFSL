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

System Python has no pip, Pillow, or working venv bootstrap (ensurepip missing). No new training environment was installed. The existing /home2/fbohan/miniconda3/envs/AICOMP/bin/python has Pillow 12.3.0 and was used for image decoding.

PyTorch import in AICOMP failed with undefined symbol __nvJitLinkComplete_12_4 in libcusparse.so.12. Repair the CUDA library configuration or prepare an isolated environment before running GPU experiments. No model training, checkpoint loading, or baseline accuracy reproduction was performed.

The supplied code already includes CoOp, LoRA and SDR. Source data and source-trained checkpoints were not supplied. Review EXPERIMENT_RULES.md for hardcoded evaluation settings and dataset-loader substitution behavior before experiments.
