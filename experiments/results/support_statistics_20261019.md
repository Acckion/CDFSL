# Support aggregation and covariance orientation

CPU-only diagnosis on8reused5way5shot development episodes, two per target dataset. Existing frozen and adapted features are reused, with200supportLOOcases for frozen encoders and600queryassignments for allbanks. Joint CoOp+LoRA supportLOO is prohibited because adaptation used those labels. No feature extraction, model download or neural fit.

Controls keep class means, priors and regularization fixed. ISO has isotropic precision; FULL uses the existing HEC shared within-class covariance formula. Five signed-coordinate-permutation controls keep the residual Gram matrix and covariance/precision spectrum while changing only orientation. Random accuracies are the mean of individual classifiers.

| Feature bank | One representative cosine | All-support mean cosine | ISO | FULL | Random orientation mean | Ridge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen Qwen visual | 62.33 | 66.33 | 66.50 | 68.83 | 66.37 | 67.83 |
| Frozen CLIP | 55.00 | 62.67 | 62.83 | 67.67 | 62.50 | 65.00 |
| Joint CoOp+LoRA visual | 68.17 | 68.17 | 68.17 | 68.00 | 68.27 | 68.00 |

These are query accuracies; full-support fitting uses25images. SupportLOO fits24. Frozen Qwen support mean cosine65.0% becomes68.5% with FULL; matched representative cosine57.5%. Thus both pooling support and metric orientation contribute on that frozen observer.

For query classification, V_FULL-ISO is+2.33pp (95%pairedCI1.33 to3.33); V_FULL-random is+2.47pp (1.57 to3.37). Frozen CLIP FULL-ISO is+4.83pp (2.17 to7.50). In the joint visual bank, FULL-ISO is-0.17pp (-0.33 to0.00); FULL equals ridge at68.00%, versus native joint67.83%. The joint-relevance gate fails; orientation-evidence passes, combined route fails. This does not prove adaptation causally absorbed the metric, nor that no conditional metric could help.

The orientation effect is established discriminant-analysis methodology, not a new class-pair rule. Stop the generic covariance-addition route at this fixed setting. No hyperparameter/temperature/estimator search or new GPU run follows. All8tasks are reused development data; no confirmation or patient/lesion-generalization claim.

Statistics:4000paired episode bootstraps stratified by domain, seed83466,95%intervals; integer5scaled counts for random means. All predictions and gates independently replayed by spectralGDA/directISO/primalSVD; archived V/F0FULLpredictions match.

Resources: CPUprepare1.356s, diagnosis5.297s, independent audit5.386s; GPU0. Commit751a9e11c68ae78d0b21a3152495f04ae60ba92a. Exact commands/environment, seeds, feature/data/model hashes and per-image predictions: `experiments/runs/20261019T121833_703295Z_support_statistics`. Config: `experiments/configs/support_statistics_diagnostic.json`. New focused reading and limits: `docs/literature/support_statistics_20261019.json`, clarified by `docs/literature/support_statistics_read_scope_20261019.json`.
