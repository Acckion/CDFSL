"""Independent native-output recalculation and fresh-process reference repeats."""
import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def repeat(run,part):
    import torch
    import observe_support_replacements as runner
    cfg,reg=runner.verify(run);runner.obs.setup_device(cfg)
    state=torch.jit.load(str(runner.ROOT/reg["weights"]),map_location="cpu").state_dict()
    checks=[]
    for task in read(run/"tasks.json")[part::2]:
        reference=next(j for j in read(run/"fits.json") if j["task_id"]==task["task_id"] and j["kind"]=="reference" and j["mode"]=="joint" and j["seed"]==0)
        job={**reference,"kind":"independent_reference_repeat","fit_id":reference["fit_id"]+"_software_fresh_repeat"}
        pixels=runner.obs.pixels_for(task,read(run/"images.json"));cache=runner.cache_model(task,0,state)
        runner.fit(run,cfg,job,task,pixels,cache)
        a=run/"fits"/reference["fit_id"];b=run/"fits"/job["fit_id"]
        for name in ("logits","visual","text","layer_cls"):
            np.testing.assert_array_equal(np.load(a/(name+".npy"),mmap_mode="r"),np.load(b/(name+".npy"),mmap_mode="r"))
        assert read(a/"training.json")==read(b/"training.json")
        checks.append({"task_id":task["task_id"],"reference":reference["fit_id"],"fresh_process_repeat":job["fit_id"],"all_observations_and_training_history_bitexact":True})
        del cache;torch.cuda.empty_cache()
    (run/f"independent_repeat_part{part}.json").write_text(json.dumps({"status":"passed","checks":checks,"extra_software_runs_excluded_from_scientific_summaries":True},indent=2)+"\n")


def check(run):
    from observe_support_replacements import verify
    cfg,reg=verify(run)
    tasks={t["task_id"]:t for t in read(run/"tasks.json")};jobs=read(run/"fits.json")
    references={(j["task_id"],j["mode"],j["seed"]):j for j in jobs if j["kind"]=="reference"}
    rz={key:np.asarray(np.load(run/"fits"/j["fit_id"]/"logits.npy",mmap_mode="r"),dtype=float) for key,j in references.items()}
    matrices={tid:np.load(run/"analysis/tasks"/tid/"curves.npz") for tid in tasks}
    indexes={tid:{name:i for i,name in enumerate(m["metric_names"].tolist())} for tid,m in matrices.items()}
    fitindexes={tid:{name:i for i,name in enumerate(m["fit_ids"].tolist())} for tid,m in matrices.items()}
    with (run/"analysis/all_endpoints.csv").open() as stream:endpoints={r["fit_id"]:r for r in csv.DictReader(stream)}
    checked=0
    for job in jobs:
        folder=run/"fits"/job["fit_id"];done=read(folder/"completed.json");settings=read(folder/"settings.json")
        assert done["frozen_state_bitexact"] and done["last_observed_step"]==100
        assert not settings["query_labels_passed_to_model"] and not settings["target_unlabeled_adaptation"]
        if job["mode"]=="vision_only":assert all(n.startswith("image_encoder.") for n in settings["trainable_names"])
        if job["mode"]=="text_only":assert all(not n.startswith("image_encoder.") for n in settings["trainable_names"])
        hist=read(folder/"training.json");assert [r["step"] for r in hist]==list(range(1,101))
        assert all(sorted(r["support_permutation"])==list(range(25)) for r in hist)
        if job["kind"]!="replacement":continue
        task=tasks[job["task_id"]];y=np.array(task["labels"]);q=np.array(task["fixed_query_indices"]);s=np.array(job["support_indices"])
        assert len(set(s.tolist()))==25 and set(s).isdisjoint(q) and set(s).isdisjoint(task["fixed_heldout_indices"])
        assert np.array_equal(y[s],np.repeat(np.arange(5),5));assert sum(i!=v for i,v in enumerate(s))==1
        z=np.asarray(np.load(folder/"logits.npy",mmap_mode="r"),dtype=float);r=rz[job["task_id"],job["mode"],job["seed"]]
        zq,rq=z[:,q],r[:,q];pred,ref=zq.argmax(2),rq.argmax(2);truth=y[q][None]
        correct,old=pred==truth,ref==truth
        p=np.exp(zq-zq.max(2,keepdims=True));p/=p.sum(2,keepdims=True)
        rp=np.exp(rq-rq.max(2,keepdims=True));rp/=rp.sum(2,keepdims=True)
        ce=zq.max(2)+np.log(np.exp(zq-zq.max(2,keepdims=True)).sum(2))-zq[:,np.arange(75),y[q]]
        rce=rq.max(2)+np.log(np.exp(rq-rq.max(2,keepdims=True)).sum(2))-rq[:,np.arange(75),y[q]]
        delta=(zq-zq.mean(2,keepdims=True))-(rq-rq.mean(2,keepdims=True))
        expected={"prediction_flip_pct":100*(pred!=ref).mean(1),"probability_tv":np.abs(p-rp).sum((1,2))/150,
                  "centered_logit_rms":np.sqrt((delta**2).sum((1,2))/375),"accuracy_pct":100*correct.mean(1),
                  "accuracy_change_pp":100*(correct.mean(1)-old.mean(1)),"corrected_count":(~old&correct).sum(1),"harmed_count":(old&~correct).sum(1),"ce":ce.mean(1),"ce_change":(ce-rce).mean(1),"confidence":p.max(2).mean(1),"confidence_change":(p.max(2)-rp.max(2)).mean(1)}
        m=matrices[job["task_id"]]["query"][fitindexes[job["task_id"]][job["fit_id"]]]
        for name,value in expected.items():
            np.testing.assert_allclose(m[:,indexes[job["task_id"]][name]],value,rtol=2e-6,atol=1e-5)
            assert abs(float(endpoints[job["fit_id"]]["query_"+name])-value[-1])<1e-9
        common=np.array([i for i in range(25) if i!=job["slot"]]);stable=None
        for step in range(100,-1,-1):
            if np.all(z[step,common].argmax(1)==y[common]) and np.all(r[step,common].argmax(1)==y[common]):stable=step
            else:break
        stored=endpoints[job["fit_id"]]["both_common_correct_to_end_from_step"]
        assert (None if stored=="" else int(stored))==stable
        checked+=1
    for image in read(run/"images.json").values():assert sha(image["path"])==image["sha256"]
    repeats=[read(run/f"independent_repeat_part{i}.json") for i in (0,1)]
    assert all(r["status"]=="passed" for r in repeats) and sum(len(r["checks"]) for r in repeats)==8
    result={"status":"passed","UTC":datetime.datetime.now(datetime.timezone.utc).isoformat(),"formal_fits":len(jobs),"paired_replacement_fits":checked,"query_states_per_pair":101,"independently_checked_query_metrics":len(expected),"native_query_image_state_pairs":checked*101*75,"fixed_data_hashes_checked":len(read(run/"images.json")),"all_group_training_permutations_and_class_balance_checked":True,"all_frozen_states_preserved":True,"source_hashes_and_weights_match":True,"eight_fresh_process_repeats_bitexact":True}
    (run/"analysis/independent_checks.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("repeat","check"));p.add_argument("run",type=Path);p.add_argument("--part",type=int,default=0);a=p.parse_args()
    if a.action=="repeat":repeat(a.run.resolve(),a.part)
    else:check(a.run.resolve())
