# Common role information diagnostic

Authorized 2026-10-15. Read docs/EXPERIMENT_RULES.md. Preserve imported CoOp/LoRA/SDR code, data, existing indices and manifests. Frozen official CLIP diagnostic on ISIC 2018 Task 3 only; not joint CoOp+LoRA accuracy or four-domain evidence. HAM10000 author-reviewed masks are privileged reference annotations, never deployable few-shot inputs. Roles are operational core/boundary regions, not clinically verified semantic parts.

Freeze experiments/configs/common_role_information_probe.json and a new manifest before feature extraction or any classification result. Reuse four old binary 5-shot tasks for implementation replication only; their results cannot change the new protocol. New stage: 40 five-way candidate episodes, each selecting its closest class pair from all 25 support embeddings, with five support and ten fixed query positions per selected class. Exclude all 176 old-panel ISIC feature-cache images. Split remaining images into fixed 40% support / 60% query pools per class before sampling, so no new image crosses support/query roles across episodes. Images may repeat between episodes within their role. New refers to this diagnostic's old cache, not to an untouched project-wide or patient-disjoint holdout. Raw image IDs, class mapping and both masks and image hashes must be retained. No mask-quality or accuracy-based task replacement.

All representations use one unchanged 224 input and one frozen CLIP forward. Obtain final patch tokens with the official output layer normalization and projection. Compare A_cls (CLS), A_patch (unpartitioned patch mean), B_foreground (mask-weighted patch mean), C_roles (ordered core/boundary means), D_random (same foreground pixels and group counts, randomized membership), E_swap (same role measurements, independently permuted identity per image). Five predeclared random replicates for each control; report all and their mean task accuracy, never select a replicate or ensemble it into the primary method. Matching D does not isolate semantic roles from spatial coherence or pooling statistics; E specifically tests shared slot identity while preserving each image's two observed vectors. Neither control proves medical correspondence.

Each pooled vector is unit normalized. Two-role vectors are concatenated with 1/sqrt(2); single vectors are duplicated with the same scaling, yielding 1024-dimensional unit inputs for all ridge methods. Fix support-only centered ridge lambda=1, no coordinate-wise scaling, unpenalized intercept. Native CLS prototype cosine is an additional baseline. No encoder, rule generator, source calibration, target-wide fitting or fusion training. Missing support measurements cause that method/task to fall back to A_cls; missing query measurements cause only that query to fall back. Report full-panel and available-only metrics and coverage. Unknown is not filled with a zero descriptor.

Reference masks are decoded via grayscale, longest side capped at256, core eroded by a5-pixel square radius, then all masks are resized to257 square and center cropped224 using nearest-neighbor. Image preprocessing retains the imported deterministic bilinear257 square/center224 transform. Pool occupancy within each16x16 patch. Require at least8pixels in each measured role. Query references and labels never select prompts, layers, roles, class pairs or hyperparameters.

Before full extraction, smoke four support images (two old, two new), verify image/mask IDs/native sizes, official CLS forward parity rtol1e-4/atol2e-5 and old cache agreement atol2e-5, token finiteness/dimensions, role count preservation and unit norms. Functional checks: consistent global role swap leaves ridge scores unchanged; support order invariance; query data cannot change fitted support model. Old stage must reproduce all 80 native cosine predictions from the old panel and pass independent pooling/arithmetic audit before new query classification. New task assignments are fixed beforehand; support-only selected pairs are written before new query images are encoded. No changing definitions after seeing old performance. Any bug fix needs a recorded failure, preserved source and rerun.

New-stage gate: role measurement coverage at least80% of planned800query assignments; all six predeclared paired-task95% lower endpoints for C against A_cls, A_patch, B, D mean, E mean and native cosine are positive; corrected native predictions exceed harmed ones. Intervals are descriptive normal task intervals, conditional on one seed and repeated images. Failure is insufficient support for this implementation, not proof that semantic comparisons cannot work. This is a gate for further research, not authority for automatic intervention training.

Budget: CPU two threads, no GPU/download, smoke120s, old180s, new1200s, independent audit240s, total1800s. Retain code/config/protocol snapshots, Git commit/dirty diff, environment, data/annotation/model hashes, frozen manifests, per-image patch tokens/roles/control seeds, per-task scores/predictions/coverage and correct/harm counts. Store large raw artifacts only in ignored run directories. Summarize key results after independent verification.

## Completed results 2026-10-15

Both independent audits passed. The original80 native cosine predictions reproduce exactly. The frozen new manifest has40binary5-shot tasks and800query assignments, involving311distinct selected support and605distinct query images. All176old cached ISIC images are excluded, and new support/query pools are globally disjoint. Across tasks images repeat within their role; intervals do not certify independent-image or patient generalization. All methods have100%measurement coverage and no fallback in either stage.

| Method | Old four-task accuracy (%) | New40-task accuracy (%) | New task95% halfwidth (pp) |
| --- | ---: | ---: | ---: |
| A 整图 CLS＋岭回归 | 63.750 | 62.375 | 4.785 |
| A 补充：整图局部特征 | 68.750 | 64.625 | 3.299 |
| B 病灶整体特征 | 62.500 | 66.000 | 3.799 |
| C 内部／边界共同角色 | 63.750 | 65.125 | 3.672 |
| D 随机分组，五次均值 | 62.500 | 65.950 | 3.808 |
| E 独立交换角色顺序，五次均值 | 58.250 | 65.125 | 3.589 |
| 冻结 CLIP 原型 cosine | 62.500 | 62.375 | 4.747 |

All predeclared random replicates are retained in the curated JSON; control means average accuracies rather than predictions. No replicate was selected.

| New paired C minus comparator | Difference (pp) | Descriptive95% halfwidth (pp) |
| --- | ---: | ---: |
| A_cls | +2.750 | 4.694 |
| A_patch | +0.500 | 3.095 |
| B_foreground | -0.875 | 1.642 |
| D_mean | -0.825 | 1.594 |
| E_mean | +0.000 | 1.181 |
| native_cosine | +2.750 | 4.759 |

The predeclared continue gate failed: none of the six paired lower endpoints is positive. C corrects112/hurts90 native cosine decisions, net22/800, but its +2.75pp mean difference has a4.76pp halfwidth. C does not establish an increment over foreground pooling, unpartitioned patches or randomized roles. The old C-minus-Emean gain of5.50pp did not repeat: the new mean is0.00pp with1.18pp halfwidth. This does not establish exact equality or the uselessness of richer semantic comparisons.

Current decision: do not train a comparator or improve the automatic observer on the strength of this role definition. The particular five-pixel core/boundary partition and fixed ridge have no established extra value. Foreground pooling's higher point estimate is not a confirmed foreground-localization gain; final patch tokens contain global context, and its difference from C also spans zero. This is diagnostic privileged-mask evaluation, not deployable few-shot performance.

Smoke8.06s, old57.03s, new569.51s, old independent audit11.83s, new audit129.21s; CPU2threads, no GPU/download/new neural training. Both classifiers are fitted on their task support only. Full audit verifies1383image caches against original image hashes and author archive mask bytes, including62palette masks decoded by luminance. It reconstructs all measurements/random controls and classifier scores using Gram eigendecomposition without runner imports.

Two preflight TorchScript interface failures occurred before classification: unsupported whole-module requires_grad_, then unsupported iteration of traced transformer blocks. Failed sources/metadata are retained in their original run directories. Final extraction uses the previously established eager reconstruction and official TorchScript forward parity; the manifest SHA256 remains accd7189e46a7f5fbd6f49275bfe385367f1f0a0ff6d8a1ad24fe8f222cbe22a across every attempt. No result-driven setting changes were made.

Canonical run: experiments/runs/20261015T083136_984449Z_common_role_information. Curated record: experiments/results/common_role_information_probe_20261015.json. Full settings, source/config snapshots, data/model/mask hashes, dependency freeze, actual commands and per-task scores/predictions are retained. Imported baseline diff is empty; raw artifacts remain ignored.
