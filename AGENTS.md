# Research workspace rules

- Scope: CLIP-based cross-domain few-shot learning on CropDiseases, EuroSAT RGB, ISIC 2018 Task 3, and ChestX. Keep these exact dataset identifiers.
- Preserve the imported baseline. Separate method changes from dataset preparation and infrastructure changes. Do not claim this imported code is vanilla CLIP: it contains CoOp, LoRA, and SDR.
- Read docs/EXPERIMENT_RULES.md before launching or changing experiments.
- Never commit images, credentials, downloaded archives, checkpoints, feature caches, or generated logs. Keep small configs and curated result tables in Git.
- Never tune hyperparameters or select checkpoints on target query labels. Declare any target-domain unlabeled adaptation and keep it separate from the supervised protocol.
- Record actual settings, code commit, data hashes, environment, command, seeds, and per-episode results. Never fabricate results or silently substitute missing/corrupt images.
- Run a small data and forward-pass smoke check before full GPU runs. Do not launch large sweeps without an explicit resource budget.
- Compare methods using the same episode manifests and support/query assignments. Reset episode-specific adaptation state between episodes.
- Keep raw data immutable. Changes to class mappings, filtering, splits, prompts, preprocessing, or evaluation must be documented and versioned.
