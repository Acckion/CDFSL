# Installed environment

Primary Conda environment: `/home2/fbohan/CDFSL/.conda/envs/cdfsl`, Python 3.11.16, PyTorch 2.5.1+cu124, torchvision 0.20.1+cu124, CUDA runtime 12.4. This version pair follows the [official PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/#v251).

The workspace-local manager is [Miniforge](https://github.com/conda-forge/miniforge) 26.7.2-0 (Conda 26.7.2), installed without changing shell startup files. Installer SHA256 was checked against the official release asset digest: `281b0ac7d550802efc81af633225a5e6116d29ae72f3ab4eae7168c3931a4c05`.

## Activate and run

```bash
cd /home2/fbohan/CDFSL
source .conda/etc/profile.d/conda.sh
conda activate cdfsl
python -c 'import torch; print(torch.__version__, torch.version.cuda)'
```

The Conda activation hook removes the inherited `LD_LIBRARY_PATH` while this environment is active, preventing the host's CUDA 12.1 libraries from overriding the wheel's CUDA 12.4 dependencies. `conda deactivate` restores the previous value. The original AICOMP environment is unchanged; the previously verified `.venv` is retained as a fallback.

Without activating, use `bash scripts/run_python.sh <script> <arguments>`. This wrapper prefers the Conda interpreter and clears inherited CUDA library/compiler paths only for the launched process.

The desktop sandbox hides GPU devices. GPU runs need host execution; CPU imports and data preparation work inside the sandbox. On the host, choose an available GPU before running. No GPU is reserved by this setup.

## Dataset indices

All indices exist, use absolute image paths, and have zero missing images:

- `datasets/CropDiseases/novel.json`: 54305 images, 38 classes.
- `datasets/EuroSAT/novel.json`: 27000 images, 10 classes.
- `datasets/ISIC/novel.json`: 10015 images, 7 classes.
- `datasets/ChestX/novel.json`: 25848 images, 7 classes.

From `clip_baseline/`, pass `-data_path ../datasets -dataset EuroSAT -split novel` (substitute the dataset identifier). A trained source checkpoint is still required by the evaluation entry point.

## Reproduce the installation

With a working Conda installation, run from the repository root:

```bash
conda env create -f environment.yml
conda activate cdfsl
install -D scripts/conda_activate_cuda.sh "$CONDA_PREFIX/etc/conda/activate.d/cdfsl_cuda.sh"
install -D scripts/conda_deactivate_cuda.sh "$CONDA_PREFIX/etc/conda/deactivate.d/cdfsl_cuda.sh"
conda deactivate
conda activate cdfsl
```

`environment.yml` pins Python and installs the locked pip dependencies inside Conda. `conda-explicit.txt` records the installed Linux Conda packages; `requirements-conda-lock.txt` records the actual pip package versions. `requirements-cuda.txt` pins the CUDA framework wheels, and `requirements.txt` pins direct baseline dependencies. Environment directories are excluded from Git. The earlier incomplete system-Python venv is retained as `.venv-bootstrap-backup/`.

## Verification

`pip check` passed. Baseline training/evaluation, CoOp/LoRA, and SDR imports passed. Real image preprocessing and a 12-layer, width-64 random CoOp/LoRA model passed CPU and CUDA forwards on two images per dataset, producing finite `[2, 5]` logits. GPU verification used an RTX 3090 on physical device 6. See `conda-smoke-cpu.json` and `conda-smoke-cuda.json` for interpreter paths, commands, seeds, commit/status, memory use, and data hashes. Earlier venv verification is retained in `environment-smoke-*.json`.

```bash
bash scripts/run_python.sh scripts/smoke_environment.py --device cpu
CUDA_VISIBLE_DEVICES=6 bash scripts/run_python.sh scripts/smoke_environment.py --device cuda
```

These are environment checks with random weights, not pretrained-backbone validation or experimental accuracy results. No training or sweep was launched. Follow EXPERIMENT_RULES.md before full runs.
