# Geometry matched content exchange

Follow-up to `CONTENT_EXCHANGE_DIAGNOSTIC.md`. Frozen pretrained CLIP ViT-B/16; imported CoOp/LoRA/SDR baseline preserved. Same four target domains CropDiseases, EuroSAT RGB, ISIC 2018 Task 3, ChestX, same 40 fixed seed-0 5-shot episodes and five image-level support folds. No query adaptation or query-label tuning. Keep dictionary, unit selection, candidate recipient patches, random-unit choice and visual classifier fixed.

## Outcome blind matching declared before the run

For each unit/held recipient, enumerate up to four same-class and four cross-class training donor images. Use the existing nearest same-unit patch correspondence inside each donor image, allowing many-to-one correspondence. Donors and all model prototypes exclude all five held images. All candidate pairs replace the same four recipient slots with genuine donor tokens, without rescaling, interpolation or direction manipulation.

Keep only same/cross pairs with relative RMS displacement difference <=10%, absolute mean correspondence cosine difference <=0.02 and maximum per-patch relative displacement difference <=20%. Relative difference uses absolute difference divided by the two-value average, with a 1e-8 floor. Choose the eligible pair minimizing normalized RMS mismatch plus normalized cosine mismatch, breaking ties by higher mean correspondence cosine then donor order. Scores and classifier responses do not enter matching. If no pair qualifies, record a no-match skip; do not relax calipers.

For the primary selected-versus-random comparison, additionally require their average RMS displacement across same/cross interventions to differ by <=10%, and their average matching cosine by <=0.02. The random unit is the same seeded nonselected unit as before, not chosen by response or match outcome. Average compatible selected/random differences within fold/class-pair/recipient strata, then within episode. Report normal 95% interval halfwidth over episode means, not over correlated interventions. Cases outside geometric overlap are excluded, not assigned zero effect.

Compare matched effects to original nearest-donor effects on exactly the retained units/strata from the reference run `experiments/runs/20261006T121014_730056Z_content_exchange`. Audit image/index/manifest hashes, assignments, unchanged reference query predictions, original margins, held-image exclusion and every caliper. Reference query labels play no role in geometry matching or unit selection.

## Budget and checks

At most 40 episodes on GPU 3, 3 GiB allocator cap, 2700-second external timeout, within the existing small-pilot resource ceiling. No other process is stopped. Six exchange numerical tests passed, including equal-magnitude/opposite-content retention, rejection of nonoverlapping geometry and between-unit overlap constraints. Real-image/official-weight smoke on CropDiseases and ISIC 2018 Task 3 passed original forward equivalence and evaluated five/six matched unit comparisons, respectively. Smoke run `experiments/runs/20261006T123358_052968Z_geometry_exchange` is excluded from research results.

Full command: `CUDA_VISIBLE_DEVICES=3 timeout --signal=TERM 2700 bash scripts/run_python.sh scripts/diagnose_content_exchange.py --matched --episodes 10 --budget-seconds 2700`, redirected to `experiments/runs/geometry_exchange_pilot_20261006.log`. Complete command/settings, commit/dirty state, source snapshots, environment, weights, image/data/manifest hashes, seeds, all matching attempts and effects, failures, timing and memory are recorded in the raw run.

## Limits

Matching changes the donor-choice policy and restricts eligible samples. Results concern the overlap subset; domain-wide claims require adequate coverage. Mean cosine/RMS and patch displacement do not control all geometry, norms, repeated donor slots, backgrounds or semantic differences. Units and contextual features are not verified semantic parts. Original recipient CLS remains unchanged. This is a mechanism diagnostic and does not evaluate a new query classifier or accuracy improvement. Image-level sampling does not establish patient/lesion generalization; historical CropDiseases benchmark-pool equivalence remains unverified.

## Completed results

All 40 episodes completed without failure in 301.81 seconds (5.03 minutes), peak allocation 932,197,888 bytes (0.87 GiB), raw run `experiments/runs/20261006T123558_425902Z_geometry_exchange`. Curated results and per-episode effects: `experiments/results/geometry_exchange_pilot_20261006.json`. Six numerical tests and real-image smoke passed. Postprocessing verified identical image hashes, episode assignments and unmodified reference query predictions; every original margin agreed within 1e-5; all retained donors excluded held images and all geometric constraints passed. Commit `751a9e11c68ae78d0b21a3152495f04ae60ba92a`, with exact dirty source snapshots retained.

The raw config inherited a stale `controls` description saying displacement was not matched. The explicit caliper fields and executed source correctly implemented matching. The curated summary preserves that raw text plus a description correction; the reusable config description is corrected. Raw records are unchanged.

| Dataset | Selected cross-minus-same effect, ×1e-3 | Strict selected-minus-random effect, ×1e-3 | Eligible episodes | Fully matched fold/pair/recipient strata |
| --- | ---: | ---: | ---: | ---: |
| CropDiseases | 2.079 ± 0.294 | 0.144 ± 0.825 | 9 | 64 |
| EuroSAT RGB | 1.329 ± 0.240 | 1.977 ± 1.716 | 3 | 4 |
| ISIC 2018 Task 3 | 1.675 ± 0.149 | 0.490 ± 0.502 | 10 | 104 |
| ChestX | 0.183 ± 0.025 | 0.038 ± 0.083 | 10 | 206 |

These are cosine-margin effects, not accuracy gains. ± denotes exploratory normal 95% interval halfwidth over eligible episode means; especially unreliable with EuroSAT RGB's three eligible episodes. There are 1000 potential fold/pair/recipient strata per domain. Selected units had positive aggregate cross-minus-same contrast in all 10 episodes per domain. Strict selected-minus-random effects were positive in 5/9, 3/3, 8/10 and 6/10 eligible episodes, respectively. ISIC retains a positive tendency, but the normal interval includes zero.

Selected same/cross geometry overlap retained 1417/2822 (50.2%) CropDiseases comparisons, 705/1982 (35.6%) EuroSAT RGB, 2170/3000 (72.3%) ISIC 2018 Task 3 and 2519/3000 (84.0%) ChestX. Random units retained 494/806, 49/162, 628/986 and 837/1000 comparisons. The accepted selected/random effects total 8819 same/cross comparison pairs; only 424 additional pairwise selected/random comparisons satisfy between-unit geometry constraints, forming the 378 strata in the table.

Crucially, original nearest-donor selected-minus-random effects on these *same retained strata* were 0.124±0.563, 2.388±1.652, 0.609±0.766 and 0.053±0.099 (×1e-3). The matching-induced changes were +0.020±0.828, -0.411±2.785, -0.119±0.545 and -0.015±0.089. Every paired-change interval includes zero. Therefore, weaker primary evidence relative to the previous full-coverage summary cannot be attributed solely to removing displacement mismatch; restricted overlap and uncertainty materially change the comparison.

Conclusion: directional cross-class response survives matched donor geometry. Robust extra value of the current difference-selection rule over geometrically comparable random units is not established. EuroSAT RGB coverage is too sparse for a domain-wide conclusion. No query classifier or classification improvement is claimed.
