# Paired adaptation and interaction diagnostic

## Scope and authorization

Compare the imported CLIP + LoRA + CoOp model on **CropDiseases**, **EuroSAT RGB**,
**ISIC 2018 Task 3**, and **ChestX**. Directory aliases are CropDiseases, EuroSAT,
ISIC, and ChestX. On 2026-10-05 the user authorized 600 episodes per condition,
seeds 0/1/2, and sharing physical GPUs 3 and 4. No existing process is terminated.
The versioned budget/config is `experiments/configs/interaction_comparison.json`.

The imported baseline files are unchanged. This study uses the imported
`finetune` model, official OpenAI CLIP ViT-B/16 initialization, and no source-domain
checkpoint. It is not the cached source-checkpoint evaluation entry point and is
not a claim to reproduce published baseline numbers.

## Fixed protocol

- 5-way, 1/5-shot, 15 queries/class; existing hashed episode manifests.
- 600 episodes per seed, seeds 0/1/2: 24 conditions, 14,400 paired episodes,
  and 43,200 independent adaptations (joint / LoRA-only / CoOp-only).
- 100 full-support optimizer steps for each adaptation; deterministic imported
  Resize-to-square, CenterCrop, CLIP normalization; no augmentation.
- Imported default LoRA: both encoders, all 12 layers, q/k/v projections, rank 16,
  alpha 8, dropout 0.25. The imported scaling is alpha / sqrt(rank).
- LoRA AdamW lr 2e-4 (PyTorch default weight decay 0.01); CoOp SGD lr 2e-3,
  momentum 0.9, weight decay 5e-4. No schedule or hyperparameter search.
- CoOp initialized from `a photo of a`, shared four-token context, class at end.
  Dataset-specific class phrases match the imported finetune entry point.
- Imported logit scale: 4 for 5-shot, 2 for 1-shot. SDR disabled.
- All variants retain the imported attention implementation, including
  training-only entropy-based attention scaling at the first visual block.
  Thus “CoOp-only” means frozen LoRA adapters in the same imported architecture,
  not a separately reconstructed vanilla CoOp implementation.
- The imported freeze list includes inactive `txt2visual_proj` parameters. Those
  are frozen in this runner: their forward branch requires visual block >=999 and
  is unreachable in the 12-layer model; they have no baseline optimizer updates.
- Imported mixed parameter dtypes and CUDA float16 autocast are retained. Training
  CE uses the returned logits' dtype, matching imported finetune; evaluation
  diagnostics use float32. CPU random smoke uses float32 and is explicitly marked.

## Independent ablations versus fixed-model corners

Every episode and method restores the same complete initialization, reseeds,
and creates fresh optimizers. LoRA-only updates only `lora_` parameters; CoOp-only
updates only `prompt_learner.ctx`; joint updates both. Frozen parameters are
checked against their initial values after training.

The joint model is additionally evaluated at four fixed-model parameter states:
LC (trained/trained), L0 (trained/initial), 0C (initial/trained), and 00
(initial/initial). “Initial” means the actual episode initialization, not zeroing
all adapters or replacing prompts. Define:

    I = s_LC - s_L0 - s_0C + s_00
    s_additive = s_L0 + s_0C - s_00

The runner verifies `s_additive + I = s_LC`, and checks that restoring the trained
joint model reproduces its logits. It snapshots and restores complete **unmerged**
states because imported LoRA merges BA into W on `eval()`; replacing A/B while
merged would produce incorrect corners. Tests include nonzero initial adapters.

The additive score is a fixed diagnostic (rho=0); no rho sweep or target-query
model selection is performed. These toggles are not causal identification and
are not equivalent to independently training the single-component models.

Report support/query accuracy, CE, mean true-class margin, class-centered
interaction RMS, interaction effect against the additive model's strongest wrong
class, and joint-minus-additive accuracy/CE. Positive accuracy effect means the
interaction helps; negative CE effect means it helps. Query labels are used only
to calculate these post-training measurements, never supplied to the model.

## Run and inspect

```bash
bash scripts/run_python.sh -m unittest discover -s tests -p 'test_adaptation_diagnostic.py' -v
bash scripts/run_python.sh scripts/compare_adaptation.py --smoke --device cpu --episodes 1 --steps 2
bash scripts/run_python.sh scripts/run_adaptation_study.py
bash scripts/run_python.sh scripts/run_adaptation_study.py --status experiments/runs/<study-directory>
```

Official weights must already exist at `experiments/weights/ViT-B-16.pt` and match
SHA256 `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`.
Weights, logs, logits and results remain outside Git. Each GPU gets one worker,
with a 9 GiB PyTorch allocator cap; this is not a memory reservation. An error
stops pending jobs and records the failure; another already-running condition is
allowed to finish. No automatic lower-batch/lower-rank/hyperparameter retry occurs.

After a stopped study, explicitly rerun with `--resume-study <study-directory>`.
Completed conditions are retained; unfinished conditions restart from episode 0
in a new run directory. Do not start a second launcher for a live study.

Each condition writes metadata, Git commit/status/diff, implementation snapshot,
imported code hashes, pip freeze, GPU/driver report, weight/index/manifest/audit
hashes, full options, class phrases, trainable names, per-episode assignments and
metrics, runtime, peak allocation, and the joint corner logits. `status.json`
tracks the queue; `aggregate.json` reports seed means and between-seed variation.
Per-condition CI uses the baseline convention: 1.96 * population episode std /
sqrt(N); a single-episode check has no CI. Paired differences use the same episodes.

## Interpretation boundaries

Small random-model smoke outputs and two-step pretrained checks are not study
results. The primary report requires all three seeds, without choosing the best
seed. A large interaction norm alone is not evidence of harm; inspect its
held-out effects and independent ablations together. These diagnostics do not
yet establish a deployable support-only reliability estimator.

Splits are image-level, not patient/lesion-level. CropDiseases uses PlantVillage
raw/color; its identity with the historical Kaggle pool remains unverified.
See EXPERIMENT_RULES.md and the data provenance manifest.
