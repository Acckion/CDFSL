# Archived joint LoRA intruder causal pilot

Eight reused tasks, two per exact dataset; same25supports and75queries. Native100step joint CoOp+LoRA fits reused. No new fitting or query-label patch selection.

| Condition | Mean query accuracy (%) |
|---|---:|
| native | 67.8333 |
| intruder_down | 68.3333 |
| neighbor_down | 68.0000 |
| update_shrink | 68.3333 |

All continuation gates passed: **False**. Independent audit passed. GPU 184.76s, peak reserved 0.506GiB; CPU 67.18s.

Presence and attenuation are established techniques. This is a causal diagnostic, not a novel method. Eight old development tasks cannot establish generalization or patient-level performance.

Full fixed settings, per-domain/per-task outcomes, paired CIs, hashes, commands and limitations: `experiments/results/lora_intruder_causal_20261020.json`.
