"""Independent NumPy derivative/vector audit, with no model execution."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RATIOS = {"visual_self":1., "half_visual_half_text":.5, "text_only":0.}


def read(p): return json.loads(Path(p).read_text())
def write(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n")
def rows(p): return [json.loads(line) for line in Path(p).read_text().splitlines()]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for value in iter(lambda:f.read(1024*1024),b""): h.update(value)
    return h.hexdigest()


def softmax(x):
    e=np.exp(x-np.max(x,axis=1,keepdims=True));return e/e.sum(1,keepdims=True)


def independent_features(x,text,smoke):
    x=np.asarray(x,np.float64);norm=np.linalg.norm(x,axis=1,keepdims=True);u=x/norm
    text=np.asarray(text,np.float64);text=text/np.linalg.norm(text,axis=1,keepdims=True)
    n=len(x);labels=np.arange(5) if n==5 else np.repeat(np.arange(5),5)
    a=u@u.T;semantic=(text@text.T)[labels[:,None],labels[None,:]]
    def through_norm(g): return (g-(g*u).sum(1,keepdims=True)*u)/norm
    derivatives={"uniform":through_norm(-(np.ones((n,n))*2)@u/n**2)};means={}
    for case,ratio in RATIOS.items():
        target=ratio*a+(1-ratio)*semantic;w=np.exp(target);means[case]=float(w.mean())
        derivatives["raw_"+case]=through_norm(-(w+w.T)@u/n**2)
        if smoke:
            residual=w-w.mean();derivatives["residual_"+case]=through_norm(-(residual+residual.T)@u/n**2)
        if case!="visual_self":
            e=(softmax(a)-softmax(target))/n**2
            derivatives["proper_"+case]=through_norm((e+e.T)@u)
    ce=(softmax(4*u@text.T)-np.eye(5)[labels])/n
    derivatives["CE"]=through_norm(4*ce@text)
    if n==25:
        within=(labels[:,None]==labels[None,:])&~np.eye(n,dtype=bool);between=labels[:,None]!=labels[None,:]
        mask=within/within.sum()-between/between.sum()
        derivatives["margin"]=through_norm((mask+mask.T)@u)
    return derivatives,means


def independent_vectors(z,means,n):
    values={name[9:]:np.asarray(z[name],np.float64) for name in z.files if name.startswith("gradient_")}
    def inner(a,b): return float(np.einsum("i,i->",a,b))
    def norm(a): return np.sqrt(inner(a,a))
    uniform=values["uniform"];ce=values["CE"];result={}
    for case in RATIOS:
        raw=values["raw_"+case];common=uniform*means[case];rn=norm(raw);cn=norm(common)
        value=dict(raw_common_parameter_gradient_cosine=inner(raw,common)/(rn*cn),
                   residual_to_raw_parameter_gradient_norm=norm(raw-common)/rn,
                   raw_gradient_norm=rn,common_gradient_norm=cn,raw_to_visual_CE_gradient_norm=rn/norm(ce),
                   raw_visual_CE_gradient_cosine=inner(raw,ce)/(rn*norm(ce)),
                   mean_offdiagonal_cosine_descent_derivative=n/(n-1)*inner(uniform,raw))
        if "margin" in values:
            value["raw_support_margin_descent_derivative"]=-inner(values["margin"],raw)
            value["equal_norm_common_support_margin_descent_derivative"]=-inner(values["margin"],common)*rn/cn
        if "residual_"+case in values:
            value["independent_residual_VJP_relative_error"]=norm(raw-common-values["residual_"+case])/rn
        if "proper_"+case in values:
            proper=values["proper_"+case];pn=norm(proper)
            value["proper_gradient_norm"]=pn;value["proper_to_raw_gradient_norm"]=pn/rn
            value["proper_raw_parameter_gradient_cosine"]=inner(proper,raw)/(pn*rn)
        result[case]=value
    return result


def audit(run):
    start=time.monotonic();m=read(run/"metadata.json");cfg=m["config"]
    assert m["stages"]["smoke"]["status"]==m["stages"]["full"]["status"]=="completed"
    def timeout(*_): raise TimeoutError("120-second CPU audit cap")
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,120)
    try:
        for p,h in m["source_hashes"].items(): assert sha(ROOT/p)==h==sha(run/Path(p).name)
        for p,h in m["imported_source_sha256"].items(): assert sha(ROOT/"clip_baseline"/p)==h
        assert sha(run/"tasks.json")==m["tasks_sha256"] and sha(run/"images.json")==m["images_sha256"]
        source=ROOT/cfg["source_run"]
        assert sha(source/"metadata.json")==m["source_metadata_sha256"] and sha(source/"audit.json")==m["source_audit_sha256"]
        tasks={t["task_id"]:t for t in read(run/"tasks.json")}
        for item in read(run/"images.json").values(): assert sha(item["path"])==item["sha256"]
        for info in m["source_provenance"].values():
            d=ROOT/"datasets"/info["disk"]
            assert sha(d/"novel.json")==info["index_sha256"] and sha(d/"episodes_5shot_seed0.json")==info["manifest_sha256"]
        all_results={};maximum_feature=0.;maximum_stat=0.
        for stage,count,n in [("smoke",4,5),("full",8,25)]:
            records=rows(run/(stage+"_tasks.jsonl"));assert len(records)==count
            expected=[(t["task_id"],state) for t in tasks.values() for state in (["initial"] if stage=="smoke" else cfg["states"])]
            assert [(r["task_id"],r["state"]) for r in records]==expected
            for row in records:
                task=tasks[row["task_id"]];cache=task["cached"]
                assert sha(cache["output"])==row["source_cache_sha256"]==cache["output_sha256"]
                assert sha(cache["adapters"])==row["source_adapters_sha256"]==cache["adapters_sha256"]
                assert row["original_all25support_FP16_cache_replay_exact"] and not row["query_observations_used"] and row["new_neural_fits"]==0
                e=row["evidence"]
                assert e["all_parameter_hash_before"]==e["all_parameter_hash_after"] and e["forward_replay_max_error"]==0
                assert e["visual_parameter_count"]==884736 and len(e["visual_parameter_names"])==72
                assert all(name.startswith("image_encoder.") and "lora_" in name for name in e["visual_parameter_names"])
                assert row["checks"]["proper_selftarget_gradient_zero"]
                assert row["peak_GPU_reserved_bytes"]<=5*1024**3
                assert sha(run/row["output"])==row["output_sha256"]
                with np.load(run/row["output"]) as z:
                    assert z["features"].shape==(n,512) and z["text"].shape==(5,512)
                    derivative,means=independent_features(z["features"],z["text"],stage=="smoke")
                    for key,value in derivative.items():
                        error=float(np.max(abs(value-z["cotangent_"+key])));maximum_feature=max(maximum_feature,error);assert error<1e-10
                    for case,value in means.items(): assert abs(value-row["weights"][case])<1e-12
                    stats=independent_vectors(z,means,n)
                    for case,values in stats.items():
                        assert values.keys()==row["statistics"][case].keys()
                        for key,value in values.items():
                            error=abs(value-row["statistics"][case][key]);maximum_stat=max(maximum_stat,error)
                            assert error<=1e-10*max(1,abs(value))
                        if stage=="smoke": assert values["independent_residual_VJP_relative_error"]<=.02
                    for key in z.files:
                        if key.startswith("gradient_"): assert z[key].shape==(884736,) and np.isfinite(z[key]).all()
                    if row["state"]=="initial":
                        cursor=0
                        for name,shape in zip(e["visual_parameter_names"],e["visual_parameter_shapes"]):
                            size=int(np.prod(shape))
                            if name.endswith("lora_A"):
                                for key in z.files:
                                    if key.startswith("gradient_"): assert np.max(abs(z[key][cursor:cursor+size]))==0
                            cursor+=size
                        assert cursor==884736
                if stage=="full": all_results[(row["dataset"],row["state"])]=stats
        gates={};primary=cfg["primary_target"];by_state={}
        for state in cfg["states"]:
            by_state[state]={d:all_results[(d,state)] for d in cfg["datasets"]}
            passed=[]
            for d in cfg["datasets"]:
                p=by_state[state][d][primary]
                ok=p["raw_common_parameter_gradient_cosine"]>=.95 and p["residual_to_raw_parameter_gradient_norm"]<=.25 and p["raw_support_margin_descent_derivative"]<0
                passed.append(bool(ok))
            gates[state]=dict(domains_passing=passed,at_least3domains=sum(passed)>=3)
        result=dict(status="completed_independently_audited_no_accuracy_claim",run=str(run.relative_to(ROOT)),config=cfg,
                    by_state=by_state,gates=gates,continue_to_training_design=all(v["at_least3domains"] for v in gates.values()),
                    independent_feature_derivative_max_error=maximum_feature,independent_vector_statistic_max_error=maximum_stat,
                    exact_FP16_cache_and_seeded_FP32_forward_replay_verified=True,initial_zero_B_implies_zero_A_gradient_verified=True,
                    all_parameter_hashes_unchanged=True,GPU_seconds_including_smoke=sum(s["elapsed_seconds"] for s in m["stages"].values()),
                    peak_GPU_reserved_bytes=max(r["peak_GPU_reserved_bytes"] for stage in ["smoke","full"] for r in rows(run/(stage+"_tasks.jsonl"))),
                    CPU_audit_seconds=time.monotonic()-start,new_neural_fits=0)
        assert result["GPU_seconds_including_smoke"]<=300
        write(run/"audit.json",result)
        m["CPU_stages"]["audit"]=dict(status="completed",elapsed_seconds=result["CPU_audit_seconds"],command=[sys.executable,*sys.argv])
        m["status"]="completed_audited";write(run/"metadata.json",m)
        curated=ROOT/"experiments/results/relation_parameter_gradient_20261019.json";assert not curated.exists()
        write(curated,result)
        print(json.dumps({k:result[k] for k in ["status","run","gates","continue_to_training_design","GPU_seconds_including_smoke","CPU_audit_seconds","independent_feature_derivative_max_error","independent_vector_statistic_max_error"]}),flush=True)
    except BaseException as error:
        m["failures"].append(dict(stage="CPU_audit",type=type(error).__name__,message=str(error)));m["status"]="audit_failed";write(run/"metadata.json",m);raise
    finally: signal.setitimer(signal.ITIMER_REAL,0)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("run",type=Path);audit(parser.parse_args().run.resolve())
