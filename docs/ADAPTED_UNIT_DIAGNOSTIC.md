# Joint CoOp+LoRA unit replication

Prepared 2026-10-07. Targets: CropDiseases, EuroSAT RGB, ISIC 2018 Task 3, ChestX. This follows the frozen CLIP unit study without changing unit discovery/selection rules. The imported baseline includes CoOp, LoRA and SDR; this run uses the established joint CoOp+LoRA configuration with SDR disabled, not vanilla CLIP. Imported model files remain unchanged.

## Protocol

Fixed seed-0 5-way 5-shot episode manifests, episode IDs 0–1, 15 queries/class. Five folds each split support into 3 discovery/training, 1 selection-only validation and 1 outer test image/class. The fresh adapter is trained **only on the discovery images**, so validation and outer images do not influence representation training. Both CoOp and LoRA reset before every fit. Initialization seed=eid, adaptation seed=100000000+eid, unchanged optimizers and 100 steps. Keep baseline_options(5), including its native logit scale, even for the 3-image fold fits.

Extract raw contextual patches after visual block 8 and final projected image features through hooks on the actual imported model forward. Assert exact native logits versus unhooked prediction on every fold. Fit all dictionary centers, candidate rankings and unit prototypes on discovery only, as before. Global4 prototypes additionally use the validation image, matching the frozen diagnostic; adapter training still uses only discovery. Joint3 is the native fold-model classifier trained on 3 support images/class. It must not be described as a four- or five-image adapted baseline.

Compare unchanged seven visual methods. Also report each method fused with native fold logits, including Global4 fusion as a control: per image, independently standardize the 5 native logits and 5 one-versus-one vote scores; add with coefficient 1. No coefficient sweep or query-label selection. A fixed vote-based fusion is just one integration test; failure does not exclude all integration mechanisms. Local methods use pair votes with the original global tie-break; fused methods use native+vote scores and argmax. Query uses the fixed five-fold ensemble. Outer tests remain separate, with 25 predictions/episode.

Train a sixth fresh model on all 5 support images/class for the actual Joint5_reference. Same prompts, transforms, initialization, adaptation seeds, steps and optimizers. Report this separately from the three-image fold ensemble. Query labels enter only final evaluation. Compare Fusion–Joint3, Fusion–Joint5, Validation1–Global4, AllMean–Global4 and Validation1–AllMean using paired episode differences, not independent folds. Native and fusion per-query scores/predictions, role IDs, candidate validation scores and hashes are archived.

This is an 8-episode feasibility pilot, not evidence for consistent four-domain improvement. Only two episodes/domain make confidence intervals very unstable. Patient/lesion generalization is not established.

## Budget and execution status

At most 8 episodes and 48 fits, GPU 3 preferred, 6 GiB allocation cap, external and internal 3600-second bounds. Do not stop other processes. First run a real-weight 2-step smoke on CropDiseases and ISIC 2018 Task 3, one fold plus full baseline, one query/class; exclude smoke from results. Full run is permitted only after smoke passes.

Initial sandbox check could not see NVIDIA devices and PyTorch reported device_count=0. A subsequent authorized host check confirmed GPU access outside that isolation; GPU 3 has sufficient free memory for the allocation cap. Real-weight smoke has therefore started in that execution environment. Seven CPU numerical/role-isolation tests passed. Data preflight decoded 25 support and 5 query images in episode 0 of each exact dataset (120 real images total), with finite 224x224 tensors and matching audit/index hashes. This is a data check, not a model forward smoke. Receipt and source snapshots: `experiments/runs/20261006T171132_483130Z_adapted_units_preflight/receipt.json` (UTC directory timestamp; local date 2026-10-07). Its GPU-unavailable status describes only the initial sandbox.

Smoke command:
```bash
CUDA_VISIBLE_DEVICES=3 timeout --signal=TERM 600 bash scripts/run_python.sh scripts/diagnose_adapted_units.py --real-smoke --episodes 1 --steps 2 --datasets CropDiseases ISIC
```

After successful smoke:
```bash
CUDA_VISIBLE_DEVICES=3 timeout --signal=TERM 3600 bash scripts/run_python.sh scripts/diagnose_adapted_units.py --episodes 2 --steps 100
```

Sources: `scripts/diagnose_adapted_units.py`, `experiments/configs/adapted_units_pilot.json`. Raw outputs go to ignored `experiments/runs/*_adapted_units/`; no model checkpoints or caches enter Git.

Real-weight smoke completed: `experiments/runs/20261006T171230_065954Z_adapted_units/`, 2/2 domains, 27.79 seconds, peak 3.18 GiB, no failures. Both fold and full-support reference native logits exactly match the unhooked imported forward. All smoke outcomes excluded from research results. Full bounded pilot has started with the command above; output is redirected to ignored `experiments/runs/adapted_units_pilot_20261007.log`.

## Completed results

Full run `experiments/runs/20261006T171421_082857Z_adapted_units/` completed 8/8 episodes without failures, 2066.31 seconds (34.44 minutes), 3.22 GiB peak allocation. Reviewed 2026-10-08. Curated results: `experiments/results/adapted_units_pilot_20261007.json`; postprocessor: `scripts/summarize_adapted_units.py`. Verified actual image/index/manifest hashes, recorded discovery/validation/outer roles, 100 steps in all six fits/episode, candidate selection winners, native hook checks, per-query/outer accuracies, and maximum-score membership of saved query predictions. This is a record/source audit, not an independent retraining.

Mean query accuracy (%), two fixed episodes/domain, 150 queries/domain:

| Dataset | Joint5 reference | Joint3 ensemble | Global4 visual | Validation1 local | AllMean local | Fused Global4 | Fused Validation1 | Fused AllMean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CropDiseases | 98.00 | 96.67 | 96.00 | 94.67 | 94.67 | 96.00 | 96.00 | 96.00 |
| EuroSAT RGB | 92.67 | 94.00 | 93.33 | 86.00 | 89.33 | 94.67 | 94.00 | 94.67 |
| ISIC 2018 Task 3 | 60.67 | 60.00 | 60.67 | 36.67 | 43.33 | 60.67 | 57.33 | 58.67 |
| ChestX | 20.00 | 18.67 | 18.67 | 21.33 | 20.00 | 19.33 | 20.67 | 20.67 |

Validation1 vs AllMean query differences: 0.00, -3.33, -6.67, +1.33 pp. Fused Validation1 vs Joint5 differences: -2.00, +1.33, -3.33, +0.67 pp. Fused AllMean vs Joint5: -2.00, +2.00, -2.00, +0.67 pp. Overall net correct query counts relative to Joint5 are -5/600 for Validation1 fusion (-0.83 pp) and -2/600 for AllMean fusion (-0.33 pp); no four-domain improvement. EuroSAT RGB's AllMean fusion ties global-prototype fusion, so its gain cannot be attributed specifically to the discovered local differences.

Outer five-way support accuracy (Joint3 / Global4 / Validation1 / AllMean): CropDiseases 94/94/84/86, EuroSAT RGB 92/98/70/72, ISIC 2018 Task 3 44/44/30/26, ChestX 28/28/26/26. Local methods do not beat outer global prototypes in these eight episodes. The two-way selected-validation vs outer rates are 94.0→91.5, 79.35→76.09, 50.5→57.0, 71.5→64.0; unlike the frozen study, a uniform validation-to-outer decline is absent. These are pair metrics, not five-way accuracy.

Conclusion: using adapted features does not rescue this concrete hard selector in the pilot; ISIC local readouts are particularly weak. Native-score fusion recovers much of the lost accuracy but shows no consistent added benefit. Two episodes/domain are too few for robust effect estimates; the near-zero normal intervals for identical per-episode deltas are not strong significance evidence. The three-image fold ensemble differs from the full five-image baseline, and the frozen study's previously reported ten-episode means must not be used as paired before/after comparisons. Results constrain this fixed unit representation, selector and fusion rule, not the entire idea of support-based difference discovery. No additional GPU run or query-driven parameter search was launched.
