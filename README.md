# CDFSL research workspace

See [setup status](docs/SETUP_STATUS.md) for verified dataset counts, provenance, and remaining environment/Git authentication limitations.

The independent Conda CUDA environment is installed: see [environment setup](docs/ENVIRONMENT.md). Run `source .conda/etc/profile.d/conda.sh` then `conda activate cdfsl`; the activation hook isolates old CUDA library paths and restores them on `conda deactivate`.

Imported CLIP/CoOp/LoRA/SDR baseline: `clip_baseline/`. Remote: https://github.com/Acckion/CDFSL . Dataset and experiment setup does not establish baseline reproduction.

Read [experiment rules](docs/EXPERIMENT_RULES.md). Data stays outside Git under `datasets/`. Use `python3 scripts/prepare_datasets.py --dataset EuroSAT` after downloading the corresponding archive. Available names: EuroSAT, ISIC, CropDiseases, ChestX. Preparation validates counts and class order and writes the baseline-compatible `novel.json` with a SHA256 audit report.

Download or resume with `python3 scripts/download_datasets.py --dataset EuroSAT ISIC CropDiseases ChestX`. NIH ChestX archives total approximately 45 GB. Decode all indexed images with `python scripts/validate_images.py datasets/EuroSAT/novel.json` after activating `cdfsl`.

Freeze reproducible episodes with `python3 scripts/make_episodes.py datasets/EuroSAT/novel.json datasets/EuroSAT/episodes_5shot_seed0.json --shot 5 --seed 0`. Indices refer to the exact hashed JSON pool. The imported evaluation does not consume these manifests yet; integrating them is required before claiming paired episode comparisons.

After validating all four datasets, `python3 scripts/export_data_manifest.py` writes a small versioned provenance snapshot to `docs/data-manifest.json`.

From `clip_baseline/`, pass `-data_path ../datasets -dataset EuroSAT -split novel` to the existing evaluation entry point, together with the required source checkpoint. See the documented hardcoded seed/episode limitations before running. No source dataset, model weights, or GPU experiment has been prepared by this setup.
