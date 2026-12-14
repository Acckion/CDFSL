"""Independent NumPy attribute projections and primal classifier recomputation."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
METHODS=("prototype","ridge","support_selected_ridge","ridge_support_loo")


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def primal(x,q,y,lam):
    xm,ym=x.mean(0),y.mean()
    xc=x-xm
    w=np.linalg.solve(xc.T@xc+lam*np.eye(x.shape[1]),xc.T@(y-ym))
    return (q-xm)@w+ym


def independent_score(x,q,y,method):
    if method=="prototype":
        a,b=x[y==0].mean(0),x[y==1].mean(0)
        return .5+(((q-a)**2).sum(1)-((q-b)**2).sum(1))/2,None
    if method=="ridge":
        return primal(x,q,y,1.),None
    candidates=[.1,1.,10.] if method=="ridge_support_loo" else [0,1]
    losses=[]
    for c in candidates:
        xx=x if method=="ridge_support_loo" else x[:,2*c:2*c+2]
        lam=c if method=="ridge_support_loo" else 1.
        values=[]
        for i in range(len(y)):
            ids=np.delete(np.arange(len(y)),i)
            values.append(primal(xx[ids],xx[i:i+1],y[ids],lam)[0])
        losses.append(float(np.mean((np.array(values)-y)**2)))
    chosen=[c for c,l in zip(candidates,losses) if l<=min(losses)+1e-12]
    if method=="ridge_support_loo":
        return primal(x,q,y,chosen[0]),chosen[0]
    return np.mean([primal(x[:,2*c:2*c+2],q[:,2*c:2*c+2],y,1.) for c in chosen],axis=0),chosen


def main():
    start=time.monotonic()
    pointer=read(ROOT / "experiments/runs/paco_official_active.json")
    run=ROOT / pointer["run_directory"]
    cfg=read(run / "execution_config.json")
    old=read(ROOT / cfg["previous_config"])
    assert sha(ROOT / old["objects"])==old["objects_sha256"]
    assert sha(ROOT / old["episodes"])==old["episodes_sha256"]
    objects=read(ROOT / old["objects"])
    episodes=read(ROOT / old["episodes"])
    feature=np.load(run / "features/attributes.npz")
    old_index=read(ROOT / old["panel_directory"] / "image_index.json")
    image_hashes={r["key"]:r["sha256"] for r in old_index["records"]}
    cache_files=sorted((run / "features/image_attributes").glob("*.npz"))
    assert len(cache_files)==len(feature["keys"])==168
    for i,path in enumerate(cache_files):
        row=np.load(path)
        key=str(row["key"])
        assert key==str(feature["keys"][i]) and str(row["image_sha256"])==image_hashes[key]
        for field in ("full_probabilities","full_logits","region_features"):
            assert np.array_equal(row[field],feature[field][i])
    manual_logits=feature["region_features"].astype(float)@feature["attribute_weight"].astype(float).T+feature["attribute_bias"].astype(float)
    logit_error=float(abs(manual_logits-feature["full_logits"]).max())
    assert logit_error<1e-4
    manual_probs=[]
    for a,b in ((0,30),(30,41),(41,55),(55,59)):
        z=manual_logits[:,a:b]
        ex=np.exp(z-z.max(1,keepdims=True))
        manual_probs.append(ex/ex.sum(1,keepdims=True))
    manual_probs=np.concatenate(manual_probs,axis=1)
    probability_error=float(abs(manual_probs-feature["full_probabilities"]).max())
    assert probability_error<1e-5
    conditional=np.stack([manual_probs[:,40]/(manual_probs[:,30]+manual_probs[:,40]),
                          manual_probs[:,57]/(manual_probs[:,55]+manual_probs[:,57])],axis=1)
    conditional_error=float(abs(conditional-feature["probabilities"]).max())
    assert conditional_error<1e-5
    summary=read(run / "evaluate/summary.json")
    old_result=read(ROOT / cfg["previous_result"])
    all_scores=0
    max_score_error=0.
    stratified={}
    flags=read(run / "pre_inference_semantic_flags.json")
    for name,cache in (("old_clip",np.load(ROOT / cfg["previous_run"] / "observer_probabilities.npz")),("official_paco",feature)):
        pp=cache["probabilities"]
        vectors=np.stack([1-pp[:,0],pp[:,0],1-pp[:,1],pp[:,1]],axis=1).astype(float)
        vm=dict(zip(cache["keys"].tolist(),vectors))
        predictions=read(run / "evaluate" / (name+"_predictions_before_scoring.json"))
        correct={c:Counter() for c in ("true_support","shuffled_support")}
        both={c:Counter() for c in correct}
        unchanged={c:Counter() for c in correct}
        by_stratum={}
        total=0
        changed_n=unchanged_n=0
        for e,p in zip(episodes,predictions):
            assert e["episode_id"]==p["episode_id"] and e["query_keys"]==p["query_keys"]
            x,q=(np.array([vm[k] for k in e[role+"_keys"]]) for role in ("support","query"))
            truth=np.array([objects[k]["attribute_targets"] for k in e["query_keys"]]).T
            label=truth ^ np.array(e["label_coding_xor"])[:,None]
            changed=truth[0]!=truth[1]
            total+=label.size
            changed_n+=int(changed.sum())
            unchanged_n+=int((~changed).sum())
            for condition,rows in p["conditions"].items():
                ylist=e["shuffled_support_labels"] if condition=="shuffled_support" else e["support_labels"]
                matrices={m:[] for m in METHODS}
                for j in range(2):
                    y=np.array(ylist[j],dtype=float)
                    if condition=="swapped_support":
                        y=1-y
                    for method in METHODS:
                        score,detail=independent_score(x,q,y,method)
                        stored=np.array(rows[j][method]["scores"])
                        error=float(abs(score-stored).max())
                        assert error<1e-10
                        max_score_error=max(max_score_error,error)
                        assert np.array_equal(score>.5,np.array(rows[j][method]["predictions"]))
                        if method=="support_selected_ridge":
                            assert detail==rows[j][method]["rule"]["selected_groups"]
                        if method=="ridge_support_loo":
                            assert detail==rows[j][method]["rule"]["selected_lambda"]
                        all_scores+=len(score)
                        matrices[method].append(score>.5)
                if condition not in correct:
                    continue
                for method,values in matrices.items():
                    hit=np.array(values)==label
                    correct[condition][method]+=int(hit.sum())
                    both[condition][method]+=int(hit.all(0)[changed].sum())
                    unchanged[condition][method]+=int(hit.all(0)[~changed].sum())
                    if condition=="true_support":
                        for j in range(2):
                            sf=any(flags[k]["any_observed_scope_difference"] for k in e["support_keys"])
                            for k,h in zip(e["query_keys"],hit[j]):
                                qf=flags[k]["any_observed_scope_difference"]
                                group=f"support_scope_flag={sf},query_scope_flag={qf}"
                                row=by_stratum.setdefault(group,{m:{"correct":0,"total":0} for m in METHODS})[method]
                                row["correct"]+=int(h)
                                row["total"]+=1
        for condition in correct:
            for method in METHODS:
                reported=summary[name][condition][method]
                assert abs(reported["accuracy_percent"]["mean"]-100*correct[condition][method]/total)<1e-10
                assert abs(reported["correct_switch_percent"]["mean"]-100*both[condition][method]/changed_n)<1e-10
                assert abs(reported["unchanged_both_correct_percent"]["mean"]-100*unchanged[condition][method]/unchanged_n)<1e-10
        for row in by_stratum.values():
            for vals in row.values():
                vals["accuracy_percent"]=100*vals["correct"]/vals["total"]
        stratified[name]=by_stratum
        if name=="old_clip":
            for method in METHODS[:3]:
                assert summary[name]["true_support"][method]==old_result["observer"]["true_support"][method]
    audit={"status":"passed","independent_primal_scores_checked":all_scores,"max_score_error":max_score_error,
           "individual_image_caches_verified":len(cache_files),
           "numpy_attribute_logit_max_error":logit_error,"numpy_attribute_probability_max_error":probability_error,
           "numpy_conditional_probability_max_error":conditional_error,"old_three_methods_exactly_reproduced":True,
           "annotation_scope_strata":stratified,"no_flag_does_not_mean_clear":True,"independent_human_review":"pending",
           "elapsed_seconds":time.monotonic()-start,"audit_code_sha256":sha(Path(__file__)),
           "attributes_sha256":sha(run / "features/attributes.npz"),"prediction_hashes":{
               n:sha(run / "evaluate" / (n+"_predictions_before_scoring.json")) for n in ("old_clip","official_paco")}}
    (run / "independent_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    summary.update(status="completed",independent_audit=audit,config=cfg,
                   data_and_training_scope_audit=read(run / "data_and_training_scope_audit.json"),
                   checkpoint_sha256=read(run / "features/model_load.json")["checkpoint_sha256"])
    previous_result=ROOT / "experiments/results/paco_official_observer_20261016.json"
    if previous_result.exists():
        previous=read(previous_result)
        for field in ("execution_attempts","total_gpu_wall_seconds_upper_bound","dependency_lock_sha256"):
            if field in previous:
                summary[field]=previous[field]
    (ROOT / "experiments/results/paco_official_observer_20261016.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({k:v for k,v in audit.items() if k!="annotation_scope_strata"}))


if __name__=="__main__":
    main()
