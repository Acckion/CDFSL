"""Descriptive FMA pilot analysis, requiring all registered fit/checkpoint pairs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def accuracy(scores, labels, selected):
    return float(np.mean(scores[selected].argmax(-1) == labels[selected]) * 100)


def transitions(before, after, labels, selected):
    b, a = before.argmax(-1), after.argmax(-1)
    corrected = selected & (b != labels) & (a == labels)
    harmed = selected & (b == labels) & (a != labels)
    return {"corrected": int(corrected.sum()), "harmed": int(harmed.sum()),
            "total": int(selected.sum()),
            "net_pp": float((corrected.sum()-harmed.sum()) / selected.sum() * 100)}


def relation_metrics(a):
    gf, gt = a["f_graph"], a["t_graph"]
    mf, mt = gf.mean(-1), gt.mean(-1)
    cf, ct = gf-mf[:, None], gt-mt[:, None]
    return {"dga": ((gf-gt)**2).mean(-1), "mean_offset": (mf-mt)**2,
            "centered_residual": ((cf-ct)**2).mean(-1),
            "f_spatial_variance": (cf**2).mean(-1),
            "t_spatial_variance": (ct**2).mean(-1)}


def main(run):
    registration = json.loads((run / "registration.json").read_text())
    execution = json.loads((run / "execution.json").read_text())
    tasks = json.loads((run / "tasks.json").read_text())
    assert execution["status"] == "completed", "No adaptive partial-fit adjudication"
    assert sha(run / "tasks.json") == registration["tasks_sha256"]
    assert len(execution["completed_fits"]) == len(set(execution["completed_fits"])) == 32
    records, comparisons, sensitivities, hashes = [], [], [], {}
    for task in tasks:
        labels, roles = np.asarray(task["labels"]), np.asarray(task["roles"])
        cache = {}
        initialization = {}
        for support in ["A", "B"]:
            for seed in [0, 1]:
                for condition in ["independent_CE", "FMA"]:
                    name = f'{task["disk"]}_{support}_s{seed}_{condition}'
                    assert name in execution["completed_fits"]
                    settings = json.loads((run / name / "fit_settings.json").read_text())
                    assert settings["condition"] == condition
                    assert settings["support_role"] == support and settings["seed"] == seed
                    init = settings["initial_state_sha256"]
                    if seed in initialization:
                        assert init == initialization[seed], "Paired initialization mismatch"
                    initialization[seed] = init
                    for epoch in [0, 25, 50, 100]:
                        path = run / name / f"epoch{epoch:03d}.npz"
                        hashes[str(path.relative_to(run))] = sha(path)
                        with np.load(path, allow_pickle=False) as archive:
                            a = {k: archive[k] for k in archive.files}
                        assert np.array_equal(a["labels"], labels)
                        assert np.array_equal(a["roles"], roles)
                        assert all(np.isfinite(v).all() for k, v in a.items() if k not in ["roles", "labels"])
                        for branch in ["f", "t"]:
                            assert a[branch+"_graph"].shape == (125, 784)
                            assert a[branch+"_lr_scores"].shape == (125, 5)
                        metrics = relation_metrics(a)
                        np.testing.assert_allclose(metrics["dga"], metrics["mean_offset"]+metrics["centered_residual"], rtol=1e-5, atol=1e-7)
                        rec = {"dataset": task["dataset"], "support": support, "seed": seed, "condition": condition, "epoch": epoch, "groups": {}}
                        for group, selected in [("seen", roles == support), ("other_support", (roles != support) & (roles != "Q")), ("query", roles == "Q")]:
                            group_rec = {k: float(v[selected].mean()) for k, v in metrics.items()}
                            group_rec["mcr"] = float(a["mcr_image"][selected].mean())
                            for branch in ["f", "t"]:
                                for readout in ["lr_scores", "logits"]:
                                    group_rec[branch+"_"+readout+"_accuracy"] = accuracy(a[branch+"_"+readout], labels, selected)
                            rec["groups"][group] = group_rec
                        records.append(rec)
                        cache[support, seed, condition, epoch] = a
                for epoch in [0, 25, 50, 100]:
                    baseline = cache[support, seed, "independent_CE", epoch]
                    fma = cache[support, seed, "FMA", epoch]
                    q = roles == "Q"
                    comp = {"dataset": task["dataset"], "support": support, "seed": seed, "epoch": epoch}
                    for readout in ["lr_scores", "logits"]:
                        comp[readout] = transitions(baseline["f_"+readout], fma["f_"+readout], labels, q)
                        basepred = baseline["f_"+readout].argmax(-1)
                        newpred = fma["f_"+readout].argmax(-1)
                        teacher = fma["t_"+readout].argmax(-1)
                        teacher0 = baseline["t_"+readout].argmax(-1)
                        comp[readout]["incremental_harms_matching_joint_expert_wrong_class"] = int((q & (basepred == labels) & (newpred != labels) & (newpred == teacher)).sum())
                        comp[readout]["independent_exact_shared_wrong_class"] = int((q & (basepred != labels) & (basepred == teacher0)).sum())
                        comp[readout]["joint_exact_shared_wrong_class"] = int((q & (newpred != labels) & (newpred == teacher)).sum())
                    comparisons.append(comp)
        for condition in ["independent_CE", "FMA"]:
            for epoch in [0, 25, 50, 100]:
                for branch in ["f", "t"]:
                    # Same query images only; no spatial correspondence between distinct images.
                    maps = {(s, seed): cache[s, seed, condition, epoch][branch+"_graph"][roles == "Q"] for s in ["A", "B"] for seed in [0, 1]}
                    support_changes = [float(((maps["A", seed]-maps["B", seed])**2).mean()) for seed in [0, 1]]
                    seed_changes = [float(((maps[s, 0]-maps[s, 1])**2).mean()) for s in ["A", "B"]]
                    sensitivities.append({"dataset": task["dataset"], "condition": condition, "epoch": epoch, "branch": branch, "support_change_MSE": support_changes, "seed_change_MSE": seed_changes})
    final = [c for c in comparisons if c["epoch"] == 100]
    by_domain = {task["dataset"]: float(np.mean([c["lr_scores"]["net_pp"] for c in final if c["dataset"] == task["dataset"]])) for task in tasks}
    result = {"status": "completed_descriptive_development_analysis", "primary": "final foundation LR FMA minus independent CE", "domain_mean_delta_pp": by_domain, "macro_delta_pp": float(np.mean(list(by_domain.values()))), "fit_records": records, "paired_comparisons": comparisons, "graph_sensitivities": sensitivities, "evidence_sha256": hashes, "analysis_code_sha256": sha(__file__), "limitations": ["One class set per domain: no claim of32 independent tasks, robust CI or equivalence.", "Wrong-class agreement is observational and does not prove directed teacher influence.", "No query-based selection of checkpoint, subgroup, loss or hyperparameter.", "Raw support sensitivity is expected; it does not itself establish harmful sample dependence.", "An overall positive gain can coexist with harms; a nonpositive pilot gain does not disprove the research direction."]}
    output = run / "analysis.json"
    assert not output.exists(), "Do not overwrite interpretation"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"analysis": str(output), "domain_mean_delta_pp": by_domain, "macro_delta_pp": result["macro_delta_pp"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run.resolve())
