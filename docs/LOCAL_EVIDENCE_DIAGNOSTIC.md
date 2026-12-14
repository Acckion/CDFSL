# Local evidence diagnostic

This is an exploratory measurement of the imported CLIP + LoRA + CoOp model, with SDR disabled. It does not establish a new method or reproduce a source-trained published checkpoint. Target datasets are CropDiseases, EuroSAT RGB, ISIC 2018 Task 3, and ChestX.

## Fixed pilot protocol

- Seed 0, episode 0 from each existing hashed 5-way manifest, 1/5-shot, 15 queries per class.
- The adaptation harness retains imported model behavior, optimizers, deterministic preprocessing, and 100 full-support steps. Read `ADAPTATION_COMPARISON.md` for optimizer and imported attention details.
- Official OpenAI ViT-B/16 weights, verified against SHA256 `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`.
- One query per class: the first query in the manifest, fixed before measuring predictions. Each condition has only five diagnostic images. These are not full-episode accuracy estimates.
- Measure before support adaptation and after joint LoRA + CoOp adaptation. Every episode uses a fresh backbone, prompt learner, and optimizer.
- Block 8 of 12 is fixed before observing results. Project residual patch tokens using final `ln_post` and `proj`, then normalize. This is a proxy for local text alignment; intermediate patches were not trained as standalone classifiers.
- Semantic score: cosine similarity to the true-class text feature. Contrast score: true-class similarity minus similarity to the strongest incorrect class in the original image prediction. Keep that competitor fixed for all interventions.
- Select 12 uniformly random patches per image; correlate their semantic/contrast scores with the change in true-versus-fixed-competitor margin when each patch is intervened upon.
- Replace residual patch tokens with a mixture of their original value and the within-image mean of all patch tokens. Strengths 0.5 and 1.0; never alter CLS directly. Group comparison uses the top 10% semantic patches, top 10% contrast patches, and the same number of randomly chosen patches.
- A positive margin drop means the original token supported the measured class margin. A negative drop means the intervention improved it. This is intervention sensitivity, not a causal identification claim.

Query labels enter only post-training diagnostic measurements and oracle patch ranking. They never enter model forward, gradients, optimizer updates, hyperparameter selection, or checkpoint selection. Oracle rankings are not proposed deployable inference rules. No target unlabeled adaptation is performed.

## Interpretation

Compare semantic-effect and contrast-effect Spearman correlations **within the same image**, then summarize paired differences. Look for consistency across images, domains, shots, adaptation stages, and intervention strengths. A small pilot can refute an overly simple hypothesis or reveal implementation problems; one episode per condition cannot establish generalization or statistical significance. Patches and the five images from one episode are not independent episodes. Do not calculate an episode confidence interval from these image or patch counts.

Mean replacement modifies the representation distribution; both strengths share this limitation. Increasing pilot size alone will not remove that confound. Before claiming a mechanism, replicate with another intervention, such as spatially matched pixel perturbations or norm-preserving token replacement, and include additional layers fixed using a source/validation protocol. Whether a contrast score improves measurement is separate from whether it can produce a useful label-free/support-only method.

Potential overlaps with TIR, ATHA, and CC-CDFSL must still be checked against their scoring, selection, and training mechanisms. A gap between semantic alignment and intervention sensitivity is evidence for a research question, not novelty of a training algorithm.

## Run and audit

Implementation smoke (tiny random model; no research claims):

```bash
bash scripts/run_python.sh -m unittest discover -s tests -p test_local_evidence.py -v
bash scripts/run_python.sh scripts/diagnose_local_evidence.py --smoke --datasets EuroSAT --shots 1 --steps 2 --patch-count 4
```

Fixed real-weight pilot (8 conditions, one episode each, 100 support steps):

```bash
bash scripts/run_python.sh scripts/diagnose_local_evidence.py --device cpu --steps 100
```

On 2026-10-05, after CPU and CUDA smoke checks, the fixed pilot was launched on the previously authorized shared physical GPU 3 with a 9 GiB allocator cap and a 30-minute wall-clock cap:

```bash
CUDA_VISIBLE_DEVICES=3 timeout --signal=TERM 1800 bash scripts/run_python.sh scripts/diagnose_local_evidence.py --device cuda --steps 100 > experiments/runs/local_evidence_pilot_gpu3.log 2>&1
```

The allocation cap is not a reservation. SIGTERM preserves completed conditions and records incomplete status. GPU and CPU use the imported mixed-precision and float32 paths respectively; do not pool their observations. An earlier single-condition CPU development run is excluded from the fixed GPU pilot because its random group selection differed between intervention strengths. The GPU pilot stores descriptive summaries in its own `summary.json` on successful completion. For partial runs:

```bash
bash scripts/run_python.sh scripts/summarize_local_evidence.py experiments/runs/<run-directory>
```

Unique run directories under ignored `experiments/runs/` contain settings, weight/index/manifest/selected-image hashes, data audits, assignments, prompts, trainable names, per-image/per-patch measurements, implementation copies, Git commit/status/diff, package environment, and runtime. The baseline harness snapshot is included because it is currently untracked. Preserve these raw artifacts locally; only curated summaries belong in Git.

Image-level medical splits do not prove patient/lesion disjointness. CropDiseases uses the local PlantVillage raw/color pool, whose equivalence to historical benchmark pools is unverified.

## Completed pilot: 2026-10-05

Run: `experiments/runs/20261005T125507_902515Z_local_evidence`; status `completed`, 8/8 conditions. Summed condition runtime was 361.89 seconds; peak allocated GPU memory was 3.20 GiB. The reviewed summary is [local_evidence_pilot_20261005.json](../experiments/results/local_evidence_pilot_20261005.json). CPU/CUDA random smoke checks and intervention/rank-correlation unit checks passed. The redundant CPU development run was stopped and excluded. Imported model files and the existing interaction study were preserved.

The following values are mean **per-image** Spearman correlations after 100 support adaptation steps, using strength 1.0. Each cell is semantic-effect / contrast-effect, computed on 12 randomly selected patches for each of five images.

| Dataset | 1-shot | 5-shot |
| --- | --- | --- |
| CropDiseases | -0.002 / -0.139 | -0.158 / -0.144 |
| EuroSAT RGB | -0.464 / -0.293 | -0.371 / -0.543 |
| ISIC 2018 Task 3 | -0.299 / -0.449 | -0.200 / -0.344 |
| ChestX | 0.125 / 0.060 | 0.026 / 0.158 |

The mean contrast-effect correlation exceeds the semantic-effect correlation in only 5 of 16 condition/strength comparisons. This does not support adopting the contrast score as a generally better patch ranking rule. It also does not establish that all local evidence methods fail.

Group intervention behaves differently from individual-patch correlation. At strength 1.0, semantic-top group replacement reduces the measured margin by 0.374/0.819 on CropDiseases 1/5-shot, versus random replacement by 0.032/0.066. On ChestX it improves the measured margin by 0.054/1.163; these five diagnostic images include only 1/0 correct original predictions in the two conditions. A measured improvement in margin is not necessarily a corrected prediction. These heterogeneous results do not justify pooling domains or claiming a universal foreground/background mechanism. Group and individual-token effects cannot be treated as additive without testing that assumption.

Numerical resolution matters: unadapted CropDiseases 1-shot has exactly zero measured effects for 27–30% of single-patch interventions. In adapted conditions, zero-effect fractions range from 0–13.3%. The current imported evaluation head uses half precision, and some rankings include tied effects. Zero effects alone do not prove quantization; the intervention may also have little influence. A second measurement should recompute the readout in float32 and use an independent intervention before making a mechanistic claim.

There is only one episode per condition, and the 1/5-shot manifests need not share classes/query images. This is neither a paired cross-shot comparison nor a paper accuracy evaluation. No checkpoint or training setting was selected using these observations. The immediate decision is to defer a new method based solely on local text margins and investigate the measurement and domain dependence first.
