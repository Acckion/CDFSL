# Fixed local and intermediate information diagnostic

Authorized 2026-10-16: 20 existing seed0 5-way 5-shot episodes each from CropDiseases, EuroSAT RGB, ISIC 2018 Task 3, ChestX. Same 25 support and 75 query images across all methods. These are development episodes. No query fitting, hyperparameter/layer selection, unlabeled adaptation, source training, downloads, or imported baseline edits.

The primary question is whether a fixed, simple support-trained readout of intermediate/local CLIP features improves new-image classification over final global features and the joint baseline. This is an information diagnostic, not yet a novel classification method.

## Pre-outcome specification

The exact frozen protocol is `experiments/configs/layer_information_diagnostic.json`. Only visual blocks 8 and 12. F is normalized final projected CLS; H/I are normalized raw block12/8 CLS. P8/P12 normalize each patch, average each of the four nonoverlapping 7x7 cells of the 14x14 grid, normalize each cell, then concatenate /2. B concatenates five unit branches equally, /sqrt(5), yielding 8192 dimensions. Raw intermediate states do not receive the final text projection or a learned normalization. Hooks observe the original forward without changing outputs.

All ridge readouts use lambda1, support-only feature/one-hot-label centering and an unpenalized intercept, float64 dual calculation. Primary: frozen B. Baselines: frozen F and original native joint CoOp+LoRA, SDR off, both encoders, 100 full-support steps from official CLIP, fresh episode state. Secondary: adapted B and adapted F. Also report individual streams without selecting the best.

Controls are dimension/norm-matched F copies (must match F exactly within numerical tolerance); global-only fusion G (replace each local branch by four copies of corresponding CLS /2); final F RBF kernel ridge with support-only median squared-distance bandwidth; three independent per-image patch shuffles with fixed seeds2042/2043/2044. Shuffle score averaging is fixed; all replicate results remain visible. Permutations are identical across blocks and adaptation states for each image. No shuffle degradation means no evidence for spatial ordering, not necessarily no patch-statistical information.

Episode-paired bootstrap, 4000 draws seed2050, sampled within each domain; equal-domain macro. Information gate: B-F macro>=2pp, lower95%>0, at least two domains gain>=2pp. If B does not robustly exceed F RBF (lower<=0), narrow interpretation to readout effects. Method gate additionally requires these gain criteria versus native joint and no domain drop below -1pp. Secondary gains cannot rescue primary failure. No automatic search or expansion after failure.

Budget: one GPU, allocator cap5GiB, <=3600 GPU wall seconds including real-model smoke, <=600 seconds CPU summary and independent audit, two CPU threads. Before formal runs check all selected images, native-hook equality, token shapes/norms/grid occupancy, shuffle mean preservation, F-copy equivalence, query isolation, fresh initialization, and LoRA merge/unmerge restoration. Store code/config/data/manifest/weight hashes, complete settings, environment and commands, per-episode outputs, failures/runtime/memory. Raw artifacts are ignored; only config, code, protocol and curated results belong in Git.

## Execution record

Pending. No result was used to choose the above settings.
