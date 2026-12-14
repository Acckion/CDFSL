"""Explain the completed attachment control from its frozen arrays only."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments/configs/source_support_response_cost_accounting.json"
CELLS = ["both_correct", "A_only_correct", "B_only_correct", "both_wrong_same_answer", "both_wrong_different_answers"]
NAMES = ["raw_ce_kd_support_matched", "raw_ce_kd_support_crossed", "raw_ce_kd_support_rich27"]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def logp(score):
    score = score - score.max(-1, keepdims=True)
    return score - np.log(np.exp(score).sum(-1, keepdims=True))


def lse(score):
    maximum = score.max(-1, keepdims=True)
    return (maximum + np.log(np.exp(score - maximum).sum(-1, keepdims=True))).squeeze(-1)


def deadline(seconds):
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("CPU accounting cap")))
    signal.setitimer(signal.ITIMER_REAL, seconds)


def extract(data, split):
    qa, qb, sa, sb = [data[split + "_" + name] for name in ["qA", "qB", "sA", "sB"]]
    truth = np.tile(np.arange(5).repeat(5), (512, 1)) if split == "source" else np.broadcast_to(data["validation_focal_local"][:, None], (192, 224))
    shape = truth.shape
    ids = data[split + "_query_ids"].reshape(-1)
    return qa.reshape(-1, 5), qb.reshape(-1, 5), sa.reshape(3, -1, 5), sb.reshape(3, -1, 5), truth.reshape(-1), ids, shape


def decomposition(qa, qb, sa, sb, truth):
    count = len(truth)
    rows = np.arange(count)
    mask = ~np.eye(5, dtype=bool)[truth]
    lpa, lpb = logp(8 * sa), logp(8 * sb)
    # Use logsumexp of the non-target probabilities, avoiding subtraction from1.
    lna = lpa[:, mask].reshape(3, count, 4)
    lnb = lpb[:, mask].reshape(3, count, 4)
    lwpa, lwpb = lse(lna), lse(lnb)
    v = lna - lwpa[..., None] - lnb + lwpb[..., None]
    a, b = qa[rows, truth], qb[rows, truth]
    wa, wb = 1 - a, 1 - b
    ra, rb = qa[mask].reshape(count, 4) / wa[:, None], qb[mask].reshape(count, 4) / wb[:, None]
    binary = .5 * (a - b)[None] * (lpa[:, rows, truth] - lwpa - lpb[:, rows, truth] + lwpb)
    relation = .5 * ((wa + wb) / 2)[None] * ((ra - rb)[None] * v).sum(-1)
    weight = .5 * (wa - wb)[None] * (((ra + rb) / 2)[None] * v).sum(-1)
    total = .5 * ((qa - qb)[None] * (lpa - lpb)).sum(-1)
    error = float(abs(total - binary - relation - weight).max())
    assert error < 2e-12
    midpoint = (qa + qb) / 2
    js = .5 * (qa * np.log(qa / midpoint) + qb * np.log(qb / midpoint)).sum(-1)
    tail_mid = (ra + rb) / 2
    tail_js = .5 * (ra * np.log(ra / tail_mid) + rb * np.log(rb / tail_mid)).sum(-1)
    return dict(binary=binary, relation=relation, weight=weight, total=total,
                teacher_JS=js, teacher_tail_JS=tail_js, max_error=error)


def group(mask, ids, qa, qb, pa, pb, truth, parts):
    n = int(mask.sum())
    ta, tb = qa.argmax(1), qb.argmax(1)
    row = dict(n=n, unique_query_images=len(set(ids[mask].tolist())), teachers={}, students={})
    for name, probability in [("A", qa), ("B", qb), ("probability_mean", (qa + qb) / 2)]:
        row["teachers"][name] = dict(correct=int(((probability.argmax(1) == truth) & mask).sum()),
            mean_true_label_log_loss=float(-np.log(probability[np.arange(len(truth)), truth])[mask].mean()) if n else None)
    for index, name in enumerate(NAMES):
        item = {}
        for view, pred, teacher in [("A", pa[index], ta), ("B", pb[index], tb)]:
            good = pred == truth
            copy = (pred == teacher) & (teacher != truth)
            other = ~good & ~copy
            assert np.array_equal(good.astype(int) + copy.astype(int) + other.astype(int), np.ones(len(truth)))
            item[view] = dict(correct=int((good & mask).sum()), wrong_teacher_copies=int((copy & mask).sum()), other_errors=int((other & mask).sum()))
        item["mean_AB_accuracy_percent"] = 50 * (item["A"]["correct"] + item["B"]["correct"]) / n if n else None
        item["coupling_means"] = {key: float(parts[key][index, mask].mean()) if n else None for key in ["total", "binary", "relation", "weight"]}
        row["students"][name] = item
    row["M_minus_X"] = {}
    for view, pred in [("A", pa), ("B", pb)]:
        gm, gx = pred[0] == truth, pred[1] == truth
        wins, losses = int((mask & gm & ~gx).sum()), int((mask & ~gm & gx).sum())
        delta_copy = row["students"][NAMES[0]][view]["wrong_teacher_copies"] - row["students"][NAMES[1]][view]["wrong_teacher_copies"]
        delta_other = row["students"][NAMES[0]][view]["other_errors"] - row["students"][NAMES[1]][view]["other_errors"]
        assert wins - losses == -delta_copy - delta_other
        row["M_minus_X"][view] = dict(wins=wins, losses=losses, net_correct=wins-losses,
            net_pp=100 * (wins-losses) / n if n else None, extra_wrong_teacher_copies=delta_copy, extra_other_errors=delta_other)
    row["mean_teacher_JS"] = float(parts["teacher_JS"][mask].mean()) if n else None
    row["mean_teacher_tail_JS"] = float(parts["teacher_tail_JS"][mask].mean()) if n else None
    return row


def compute(run):
    begin = time.monotonic()
    cfg = read(CONFIG)
    deadline(cfg["budget"]["CPU_compute_seconds"])
    run.mkdir()
    (run / "executed_accounting.py").write_bytes(Path(__file__).read_bytes())
    (run / "executed_config.json").write_bytes(CONFIG.read_bytes())
    parent = ROOT / cfg["parent_run"]
    completed = read(parent / "completed_research_unit_receipt.json")
    assert completed["status"] == "completed_and_curated" and completed["no_live_workers"]
    parent_response, parent_analysis = read(parent / "response.json"), read(parent / "analysis.json")
    assert sha(parent / "paired_response_arrays.npz") == parent_response["arrays_sha256"]
    assert sha(parent / "paired_response_contributions.npz") == parent_response["contributions_sha256"]
    inputs = [CONFIG, Path(__file__).resolve(), *[parent / name for name in ["registration.json", "analysis.json", "response.json", "curation.json", "completed_research_unit_receipt.json", "paired_response_arrays.npz", "paired_response_contributions.npz"]]]
    registration = dict(UTC=datetime.now(timezone.utc).isoformat(), status="registered_posthoc_before_teacher_joint_cell_counts",
        config=cfg, command=[sys.executable, *sys.argv], Python=sys.version, numpy=np.__version__,
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        tracked_worktree_status=subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True),
        input_and_code_sha256={str(path.relative_to(ROOT)): sha(path) for path in inputs},
        parent_completed_receipt=str((parent / "completed_research_unit_receipt.json").relative_to(ROOT)),
        GPU_seconds=0, new_fits=0, target_query_labels_used_for_fit=False, independent_confirmation=False, goal_complete=False)
    save(run / "registration.json", registration)
    print(json.dumps(dict(stage="registered", run=str(run.relative_to(ROOT)))), flush=True)
    result, scalar, maximum = {}, {}, 0.
    with np.load(parent / "paired_response_arrays.npz") as data, np.load(parent / "paired_response_contributions.npz") as old:
        for split in ["source", "validation"]:
            qa, qb, sa, sb, truth, ids, shape = extract(data, split)
            ta, tb, pa, pb = qa.argmax(1), qb.argmax(1), sa.argmax(2), sb.argmax(2)
            agood, bgood = ta == truth, tb == truth
            cell = np.select([agood & bgood, agood & ~bgood, ~agood & bgood, ~agood & ~bgood & (ta == tb)], [0, 1, 2, 3], default=4)
            parts = decomposition(qa, qb, sa, sb, truth)
            maximum = max(maximum, parts["max_error"])
            np.testing.assert_allclose(parts["total"].reshape((3, *shape)), old[split + "_total"], atol=2e-12, rtol=0)
            dq = (qa - qb).reshape((*shape, 5))
            dl = (logp(8 * sa) - logp(8 * sb)).reshape((3, *shape, 5))
            centered = .5 * ((dq - dq.mean(1, keepdims=True))[None] * (dl - dl.mean(2, keepdims=True))).sum(-1)
            np.testing.assert_allclose(centered, old[split + "_image_specific"], atol=2e-12, rtol=0)
            masks = {"all": np.ones(len(truth), dtype=bool), "teacher_answers_agree": ta == tb, "teacher_answers_disagree": ta != tb,
                     **{name: cell == index for index, name in enumerate(CELLS)}}
            summary = {name: group(mask, ids, qa, qb, pa, pb, truth, parts) for name, mask in masks.items()}
            cross = {}
            for view, prediction in [("A", pa), ("B", pb)]:
                gm, gx = prediction[0] == truth, prediction[1] == truth
                transition = np.select([gm & gx, gm & ~gx, ~gm & gx], [0, 1, 2], default=3)
                cross[view] = {}
                for ci, name in enumerate(CELLS):
                    cross[view][name] = {}
                    for ti, state in enumerate(["both_students_correct", "M_only_correct", "X_only_correct", "both_students_wrong"]):
                        selected = (cell == ci) & (transition == ti)
                        cross[view][name][state] = dict(n=int(selected.sum()),
                            mean_teacher_JS=float(parts["teacher_JS"][selected].mean()) if selected.any() else None,
                            M_coupling=float(parts["total"][0, selected].mean()) if selected.any() else None,
                            X_coupling=float(parts["total"][1, selected].mean()) if selected.any() else None)
            for index, name in enumerate(NAMES):
                for view in ["A", "B"]:
                    assert summary["all"]["students"][name][view]["correct"] == parent_response["summaries"][split][name]["correct_" + view]
            if split == "validation":
                assert summary["all"]["M_minus_X"]["A"]["net_correct"] == -121
                assert sum(summary[name]["n"] for name in CELLS) == 43008
                assert summary["A_only_correct"]["n"] + summary["both_correct"]["n"] == 41719
                assert summary["all"]["students"][NAMES[0]]["A"]["correct"] == parent_analysis["summary"]["uniform"]["focal"]["correct"][NAMES[0]]
            result[split] = dict(groups=summary, teacher_by_student_transitions=cross,
                                image_counts_overlap_between_groups=True, new_subgroup_significance_tests=False)
            for key in ["total", "binary", "relation", "weight", "teacher_JS", "teacher_tail_JS"]:
                scalar[split + "_" + key] = parts[key]
            for key, value in dict(cell=cell, truth=truth, query_ids=ids, teacher_A=ta, teacher_B=tb,
                                   teacher_mean=((qa + qb) / 2).argmax(1), pred_A=pa, pred_B=pb).items():
                scalar[split + "_" + key] = value
    np.savez_compressed(run / "accounting_arrays.npz", **scalar)
    output = dict(status="posthoc_support_response_costs_accounted", UTC=datetime.now(timezone.utc).isoformat(),
        summaries=result, max_coupling_decomposition_error=maximum, arrays_sha256=sha(run / "accounting_arrays.npz"),
        CPU_seconds=time.monotonic()-begin, peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        GPU_seconds=0, new_fits=0, boundaries=cfg["boundaries"], independent_confirmation=False, new_method_claim=False, goal_complete=False)
    assert output["CPU_seconds"] < cfg["budget"]["CPU_compute_seconds"] and output["peak_host_RSS_bytes"] < 2*1024**3
    save(run / "result.json", output)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(dict(status=output["status"], run=str(run.relative_to(ROOT)), CPU_seconds=output["CPU_seconds"],
        validation_cells={key: dict(n=row["n"], M_X_A=row["M_minus_X"]["A"], M_X_B=row["M_minus_X"]["B"]) for key, row in result["validation"]["groups"].items()})), flush=True)


def audit(run):
    begin = time.monotonic()
    reg = read(run / "registration.json")
    deadline(reg["config"]["budget"]["CPU_audit_seconds"])
    for path, expected in reg["input_and_code_sha256"].items():
        assert sha(ROOT / path) == expected, path
    parent = ROOT / reg["config"]["parent_run"]
    result = read(run / "result.json")
    assert result["arrays_sha256"] == sha(run / "accounting_arrays.npz")
    checked, maximum = 0, 0.
    with np.load(parent / "paired_response_arrays.npz") as original, np.load(run / "accounting_arrays.npz") as archived:
        for split in ["source", "validation"]:
            qa, qb, sa, sb, truth, ids, shape = extract(original, split)
            # Probability-ratio implementation, separate from the log-domain producer.
            pa = np.exp(8 * sa - (8 * sa).max(-1, keepdims=True)); pa /= pa.sum(-1, keepdims=True)
            pb = np.exp(8 * sb - (8 * sb).max(-1, keepdims=True)); pb /= pb.sum(-1, keepdims=True)
            rows = np.arange(len(truth)); mask = ~np.eye(5, dtype=bool)[truth]
            an = qa[mask].reshape(-1, 4); bn = qb[mask].reshape(-1, 4)
            wa, wb = an.sum(1), bn.sum(1); ra, rb = an/wa[:, None], bn/wb[:, None]
            pn = pa[:, mask].reshape(3, -1, 4); qn = pb[:, mask].reshape(3, -1, 4)
            pnm, qnm = pn.sum(-1), qn.sum(-1)
            ratio = np.log((pn/pnm[..., None])/(qn/qnm[..., None]))
            binary = .5*(qa[rows, truth]-qb[rows, truth])[None]*np.log((pa[:, rows, truth]*qnm)/(pb[:, rows, truth]*pnm))
            relation = .25*(wa+wb)[None]*((ra-rb)[None]*ratio).sum(-1)
            weight = .25*(wa-wb)[None]*((ra+rb)[None]*ratio).sum(-1)
            # Direct crossed-minus-matched KL difference.
            total = .5*(qb[None]*np.log(qb[None]/pa)+qa[None]*np.log(qa[None]/pb)
                          -qa[None]*np.log(qa[None]/pa)-qb[None]*np.log(qb[None]/pb)).sum(-1)
            for key, value in dict(binary=binary, relation=relation, weight=weight, total=total).items():
                maximum = max(maximum, float(abs(value-archived[split+"_"+key]).max()))
                np.testing.assert_allclose(value, archived[split+"_"+key], atol=2e-12, rtol=0)
                checked += value.size
            midpoint = (qa + qb) / 2
            entropy = lambda value: -(value*np.log(value)).sum(-1)
            teacher_js = entropy(midpoint) - .5*entropy(qa) - .5*entropy(qb)
            tail_js = entropy((ra+rb)/2) - .5*entropy(ra) - .5*entropy(rb)
            np.testing.assert_allclose(teacher_js, archived[split+"_teacher_JS"], atol=2e-12, rtol=0)
            np.testing.assert_allclose(tail_js, archived[split+"_teacher_tail_JS"], atol=2e-12, rtol=0)
            # Independent row-level counting includes all teacher/student correctness cells.
            counts = Counter(); copies = Counter(); joint = Counter(); cells=[]
            ta, tb = qa.argmax(1), qb.argmax(1)
            pred = np.stack((pa.argmax(2), pb.argmax(2)))
            for i, y in enumerate(truth):
                ca, cb = ta[i] == y, tb[i] == y
                cell = 0 if ca and cb else 1 if ca else 2 if cb else 3 if ta[i] == tb[i] else 4
                cells.append(cell)
                for gi in ["all", "teacher_answers_agree" if ta[i] == tb[i] else "teacher_answers_disagree", CELLS[cell]]:
                    counts[gi, "n"] += 1
                    for vi, teacher in enumerate((ta[i], tb[i])):
                        view = ["A", "B"][vi]
                        for ni, name in enumerate(NAMES):
                            v = pred[vi, ni, i]
                            outcome = "correct" if v == y else "wrong_teacher_copies" if v == teacher and teacher != y else "other_errors"
                            copies[gi, name, view, outcome] += 1
                        gm, gx = pred[vi, 0, i] == y, pred[vi, 1, i] == y
                        counts[gi, view, "wins"] += int(gm and not gx)
                        counts[gi, view, "losses"] += int(gx and not gm)
                for vi in [0, 1]:
                    gm, gx = pred[vi, 0, i] == y, pred[vi, 1, i] == y
                    ti = "both_students_correct" if gm and gx else "M_only_correct" if gm else "X_only_correct" if gx else "both_students_wrong"
                    joint[["A", "B"][vi], CELLS[cell], ti] += 1
            np.testing.assert_array_equal(cells, archived[split+"_cell"])
            for key, value in dict(truth=truth, query_ids=ids, teacher_A=ta, teacher_B=tb,
                                   teacher_mean=midpoint.argmax(1), pred_A=pred[0], pred_B=pred[1]).items():
                np.testing.assert_array_equal(value, archived[split+"_"+key])
            for key, group_value in result["summaries"][split]["groups"].items():
                assert group_value["n"] == counts[key, "n"]
                selected = np.ones(len(truth), dtype=bool) if key == "all" else ta == tb if key == "teacher_answers_agree" else ta != tb if key == "teacher_answers_disagree" else np.asarray(cells) == CELLS.index(key)
                assert group_value["unique_query_images"] == len(set(ids[selected].tolist()))
                for teacher, probability in [("A", qa), ("B", qb), ("probability_mean", midpoint)]:
                    expected = group_value["teachers"][teacher]
                    assert expected["correct"] == int((selected & (probability.argmax(1) == truth)).sum())
                    if selected.any():
                        assert abs(expected["mean_true_label_log_loss"] + np.log(probability[rows, truth])[selected].mean()) < 2e-12
                if selected.any():
                    assert abs(group_value["mean_teacher_JS"] - teacher_js[selected].mean()) < 2e-12
                    assert abs(group_value["mean_teacher_tail_JS"] - tail_js[selected].mean()) < 2e-12
                for ni, name in enumerate(NAMES):
                    for view in ["A", "B"]:
                        for outcome in ["correct", "wrong_teacher_copies", "other_errors"]:
                            assert group_value["students"][name][view][outcome] == copies[key, name, view, outcome]
                    if selected.any():
                        for component, value in dict(binary=binary, relation=relation, weight=weight, total=total).items():
                            assert abs(group_value["students"][name]["coupling_means"][component] - value[ni, selected].mean()) < 2e-12
                for view in ["A", "B"]:
                    for outcome in ["wins", "losses"]:
                        assert group_value["M_minus_X"][view][outcome] == counts[key, view, outcome]
            for view, rows_ in result["summaries"][split]["teacher_by_student_transitions"].items():
                for cell, transitions in rows_.items():
                    for transition, value in transitions.items():
                        assert value["n"] == joint[view, cell, transition]
    assert maximum < 2e-12
    output = dict(status="independently_curated_posthoc_accounting", UTC=datetime.now(timezone.utc).isoformat(),
        result_sha256=sha(run/"result.json"), accounting_script_sha256=sha(Path(__file__).resolve()),
        scalar_probability_ratio_checks=checked, max_probability_ratio_decomposition_error=maximum,
        independent_row_counting=True, query_allocations=55808, student_query_classifications=334848,
        CPU_seconds=time.monotonic()-begin, peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        GPU_seconds=0, new_fits=0, independent_confirmation=False, goal_complete=False)
    assert output["CPU_seconds"] < reg["config"]["budget"]["CPU_audit_seconds"] and output["peak_host_RSS_bytes"] < 2*1024**3
    save(run/"curation.json", output);signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["compute", "audit"])
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    folder = (ROOT/args.run).resolve()
    try:
        {"compute": compute, "audit": audit}[args.stage](folder)
    except BaseException as error:
        if folder.exists():
            path = folder/(args.stage+"_failure.json")
            if not path.exists():
                save(path, dict(UTC=datetime.now(timezone.utc).isoformat(), stage=args.stage,
                    error_type=type(error).__name__, error=str(error), GPU_seconds=0, new_fits=0))
        raise
