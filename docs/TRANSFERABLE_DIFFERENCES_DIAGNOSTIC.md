# Explicitly learning which support differences transfer to other images

Started2026-10-10 after user authorized learning which support differences predict another batch of images. Read `docs/EXPERIMENT_RULES.md` before method/data changes. Preserve imported CLIP baseline (CoOp,LoRA,SDR), existing comparator and raw data. This is a source-only feasibility experiment; no target data or labels used.

## Scope and important distinction

The original comparator already receives source-query classification supervision; this experiment does not claim that it previously trained only on support. Here, freeze that comparator and explicitly supervise a separate predictor of **per-slot usefulness on other images**. The goal is to determine whether support difference statistics can predict transferable decision value, not to label semantic attributes or claim causal evidence. Generator/value features are unchanged; this is not yet joint training of better questions.

A first old-image three-episode smoke found near-perfect source training decisions. Those training query images had been seen by the frozen comparator, so they give an optimistic/narrow teacher signal. No full run using those old query images was launched. Its smoke results are excluded. Preparation and method edits remain separate scripts.

## New teacher-image pool

`prepare_unseen_source_queries.py` selects16 additional train-split miniImageNet images per64 source classes,seed1210, excluding **all2048 comparator-training cache images and their pixel hashes**.1024 selected images have1024 unique hashes; all are checked against indexed pixel hashes. Raw arrays/index/class mappings remain immutable. Source raw array and index hashes verified; no validation or test images added to teacher training. CLIP pretraining overlap is not audited; disjointness is relative to comparator source-training images.

Extra cache: `experiments/runs/20261010T013359_156515Z_unseen_source_queries/fresh_query_features.pt`. Same frozen official CLIP ViT-B/16 weights, preprocessing, block8 states and2×2 pooling to7×7 tokens as original. Full extraction finished14.18seconds on GPU5, peak0.649GiB, no failures, after a four-image real smoke; split-forward/reference parity passed. Per-image hashes, raw array/index/cache/weight hashes, exact IDs, command, environment and source snapshots saved in raw run. Budget GPU5 preferred,3GiB/900seconds; no other process stopped.

## Predictor and fixed protocol

For each of12 slots and each of10 source class pairs, summarize support evidence only: squared class-mean separation; within-class dispersion; separation/(separation+dispersion); own-class peer cosine excluding self; cross-class cosine; mean/min own-minus-cross cosine margin; attention entropy mean/std; pooled pre-normalization value norm. Mean/std over the ten unordered pairs give20 input values/slot. The resulting descriptors are symmetric to class ordering and image ordering and contain no class-ID embeddings, query images or labels.

A shared20→32→1 GELU MLP predicts centered utility logits for slots. Feature normalization is fitted on source TRAIN data only. Teacher target is10*(individual slot source-query accuracy minus that episode's average slot accuracy). MSE directly teaches which support-defined view helped separate an independent batch. Softmax of predicted utility yields the final slot weights, shared across ten pairs. This scale is fixed before validation, not swept.

Reuse the original600 source training support/class assignments. Replace original query IDs with5 images/class sampled(seed1220) from the extra image/pixel-disjoint pool. Support and teacher queries have distinct cache-ID namespaces; actual array IDs and hashes, not numeric cache offsets, establish disjointness. Same40 source validation episodes as all preceding comparator studies, with disjoint16 validation classes. Actual per-slot source query decisions supply TRAIN targets; validation query labels only report utility prediction and classification.

Two equal-capacity, identical-initialization variants: true utility supervision (primary); episode-shuffled utility supervision (fixed teacher permutation seed1810). Shared batch seed1017, model seed1010,600 updates, batch32, AdamW lr0.001/weight_decay0.0001/gradient_clip5; fixed final checkpoints. A control can still learn population-level priors; the comparison tests episode-feature/utility association, not an absolute absence of all supervision.

Report weighted five-way accuracy and paired deltas, optional hard single-slot diagnostic, predicted/actual utility correlation and weight entropy. Source gate: primary weighted accuracy≥88.6% and greater than uniform87.2% and shuffled control. No target run is part of this round. Reused40-episode source validation is development evidence, not an untouched final benchmark.

## Related mechanism and verification

[Meta-Weight-Net §2.1–2.3](https://arxiv.org/html/1902.07379) uses separate meta-data to guide an explicit sample-weight function through classifier updates. This provides a related principle of evaluating utility on other examples. This pilot instead directly regresses frozen slot quality from support statistics; it has no bi-level classifier updates and is not a reproduction or novelty claim.

Three tests passed: class/image order invariance; support descriptor/weights unchanged by query changes; shared predictor slot permutation equivariance with finite gradients. Fresh-teacher three-train/one-validation episode real smoke passed both variant updates and original validation forward-count parity. Both smokes excluded from research results. Formal model run is CPU-only,2 threads,600seconds total, exactly two fixed600-update fits, no sweep. Frozen comparator tensors checked unchanged.

Files: `scripts/transferable_differences.py`, `scripts/train_transferable_differences.py`, `experiments/configs/transferable_differences_pilot.json`. Raw runs archive exact sources/config, source hashes, both assignment manifests, derived support/query scores, teacher targets, shuffled permutation, optimizer losses, final predictor state and per-episode validation.

## Actual results and interpretation

Full run `experiments/runs/20261010T013535_223092Z_transferable_differences` completed both600-update fits in131.23seconds, CPU2 threads, no failures. Same40 source validation episodes/1000 queries; frozen comparator unchanged. Small curated result: `experiments/results/transferable_differences_pilot_20261010.json`.

| Method | Validation accuracy % | Mean within-episode utility correlation | Hard single-slot accuracy % |
| --- | ---: | ---: | ---: |
| Uniform frozen comparator |87.20|not applicable|not applicable|
| True teacher utility predictor |86.90|0.3619|85.80|
| Episode-shuffled teacher control |86.90|0.3270|85.00|

Primary-minus-uniform is−0.30pp, exploratory paired95%CI±0.4283pp. Primary-minus-shuffled accuracy is0.00pp±0.2772pp. Utility correlation advantage over shuffled is0.03486±0.03784, whose interval includes zero. CIs use1.96×sample episode standard deviation/√40; episodes reuse images, so these are development estimates, not independent final-test evidence. True weight entropy is99.20% of uniform maximum; weights remain near uniform. No source gate pass or target-domain run.

The teacher has nonconstant slot quality in598/600 training episodes and40/40 validation episodes; mean across-slot accuracy standard deviation is4.42pp/train and5.74pp/validation. This rules out completely constant teacher targets, but does not establish precise supervision: per-slot utility is estimated from25 images/episode. Training fresh-query weighted accuracy95.44% also fails to beat uniform95.5267%; training utility correlation0.5966 versus shuffled0.5880 gives little separation even in training.

There is a positive association between these support statistics and slot quality, but the nearly comparable shuffled control means that association does not demonstrate useful episode-specific learning from true quality supervision. Population-level regularities can survive teacher shuffling. The frozen descriptors aggregate ten class pairs and give all queries one slot-weight vector; this loses pair-specific and query-specific information. These are plausible limitations, not experimentally established causes. This pilot does not show that generic support statistics can reliably identify transferable key differences, and does not falsify learning richer class differences jointly with the comparator.

Post-run audit passed: frozen checkpoint/cache/derived-data hashes; fresh teacher array-ID and pixel-hash disjointness; original600 support/class assignments and seed1220 query sampling; unchanged40 validation assignments; utility recomputation from saved query scores; train-only normalization; seed1810 shuffle; both fixed-final predictor predictions. Audit script archived in raw run. No target images, labels, adaptation or imported baseline changes.
