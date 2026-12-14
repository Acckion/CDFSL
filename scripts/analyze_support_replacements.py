"""Descriptive paired analysis of a complete fixed support-replacement study."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from analyze_adaptation_images import classification, dump_csv, read, unit
from support_replacement_metrics import centered, distance, paired, class_centers, stable_fit_step, frozen_prototype, rank_correlation


ROOT = Path(__file__).resolve().parents[1]
QUERY_METRICS = ["prediction_flip_pct", "probability_tv", "centered_logit_rms", "accuracy_pct", "reference_accuracy_pct",
                 "accuracy_change_pp", "corrected_count", "harmed_count", "ce", "ce_change", "true_probability_change",
                 "confidence", "confidence_change", "entropy_change", "visual_distance", "text_distance",
                 "visual_score_rms", "text_score_rms", "interaction_score_rms", "centered_feature_response_rms"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""): h.update(block)
    return h.hexdigest()


def load_fit(run, job):
    folder = run / "fits" / job["fit_id"]; complete = read(folder / "completed.json")
    assert complete["status"] == "completed" and complete["last_observed_step"] == 100
    for name, expected in complete["artifacts_sha256"].items(): assert sha(folder/name) == expected
    assert sha(folder/"training.json") == complete["training_sha256"]
    assert sha(folder/"final_adapters.pt") == complete["final_adapters_sha256"]
    arrays = {name: np.load(folder/(name+".npy"), mmap_mode="r") for name in ("logits", "visual", "text", "layer_cls")}
    assert arrays["logits"].shape == (101,125,5) and arrays["visual"].shape == (101,125,512)
    assert arrays["text"].shape == (101,5,512) and arrays["layer_cls"].shape == (101,12,15,768)
    assert all(np.isfinite(a).all() for a in arrays.values())
    if job["mode"] == "text_only": np.testing.assert_array_equal(arrays["visual"], np.broadcast_to(arrays["visual"][0], arrays["visual"].shape))
    if job["mode"] == "vision_only": np.testing.assert_array_equal(arrays["text"], np.broadcast_to(arrays["text"][0], arrays["text"].shape))
    history = read(folder/"training.json"); assert [r["step"] for r in history] == list(range(1,101))
    assert complete["frozen_state_bitexact"] and not read(folder/"settings.json")["query_labels_passed_to_model"]
    return arrays


def writer_for(path):
    stream = path.open("w", newline="")
    return stream, None


def write_rows(stream, writer, rows):
    if not rows: return writer
    if writer is None:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader()
    writer.writerows(rows)
    return writer


def write_viewer(out, job, task, values):
    payload = {"job": job, "classes": task["class_names"], "labels": task["labels"], "roles": task["roles"],
               "keys": task["image_keys"], "probes": task["probe_indices"],
               "probability": np.round(values["probability"].transpose(1,0,2),5).tolist(),
               "reference_probability": np.round(values["reference_probability"].transpose(1,0,2),5).tolist(),
               "prediction": values["prediction"].T.tolist(), "reference_prediction": values["reference_prediction"].T.tolist(),
               "visual_response": np.round(values["visual_response"].T,6).tolist(),
               "probability_tv": np.round(values["probability_tv"].T,6).tolist(),
               "layer_response": np.round(values["layer_response"].transpose(2,1,0),6).tolist(),
               "text_response": np.round(values["text_response"].T,6).tolist()}
    template = (ROOT/"scripts/templates/support_replacement_viewer.html").read_text()
    data = json.dumps(payload,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    (out/"viewers"/(job["fit_id"]+".html")).write_text(template.replace("PAYLOAD",data))


def analyze_task(run_string, task):
    run = Path(run_string); out = run/"analysis"; target=out/"tasks"/task["task_id"]; target.mkdir(parents=True)
    jobs = [j for j in read(run/"fits.json") if j["task_id"] == task["task_id"]]
    references = {(j["mode"],j["seed"]):load_fit(run,j) for j in jobs if j["kind"] == "reference"}
    normalized = {key:{name:unit(arrays[name]) for name in ("visual","text","layer_cls")} for key,arrays in references.items()}
    first = next(iter(references.values()))
    for arrays in references.values():
        for name in arrays: np.testing.assert_array_equal(arrays[name][0],first[name][0])
    shams=[]
    for j in jobs:
        if j["kind"] != "sham": continue
        a=load_fit(run,j); ref=references[j["mode"],j["seed"]]
        for name in a: np.testing.assert_array_equal(a[name],ref[name])
        refjob=next(x for x in jobs if x["kind"]=="reference" and x["mode"]==j["mode"] and x["seed"]==j["seed"])
        assert read(run/"fits"/j["fit_id"]/"training.json") == read(run/"fits"/refjob["fit_id"]/"training.json")
        shams.append(j["fit_id"])
    labels=np.asarray(task["labels"]); query=np.asarray(task["fixed_query_indices"]); held=np.asarray(task["fixed_heldout_indices"])
    replaced=[j for j in jobs if j["kind"]=="replacement"]
    curves=np.empty((len(replaced),101,len(QUERY_METRICS)),dtype=np.float32)
    role_curves=np.empty((len(replaced),101,4),dtype=np.float32)
    layer_curves=np.empty((len(replaced),101,12,15),dtype=np.float32)
    endpoints=[]; initial_disagreements=0; native_states=0
    group_stream, group_writer=writer_for(target/"paired_step_metrics.csv")
    image_stream, image_writer=writer_for(target/"per_image_endpoint.csv")
    reference_endpoints=[]
    for key, arrays in references.items():
        z=arrays["logits"];pred,prob,true,ce,ent=classification(z,labels)
        reference_endpoints.append({"dataset":task["dataset"],"task_id":task["task_id"],"mode":key[0],"seed":key[1],
             "query_accuracy_pct":float((pred[-1,query]==labels[query]).mean()*100),
             "seen_accuracy_pct":float((pred[-1,:25]==labels[:25]).mean()*100),
             "query_ce":float(ce[-1,query].mean()),"query_confidence":float(prob[-1,query].max(-1).mean())})
    for number,job in enumerate(replaced):
        raw=load_fit(run,job); key=(job["mode"],job["seed"]); ref=references[key]; nr=normalized[key]
        for name in raw: np.testing.assert_array_equal(raw[name][0],ref[name][0])
        z,rz=raw["logits"],ref["logits"]
        f,t,layers=unit(raw["visual"]),unit(raw["text"]),unit(raw["layer_cls"])
        rf,rt,rl=nr["visual"],nr["text"],nr["layer_cls"]
        pred,prob,true,ce,entropy=classification(z,labels);rp,rprob,rtrue,rce,rentropy=classification(rz,labels)
        fd=distance(f,rf); td=distance(t,rt); ld=distance(layers,rl)
        slot,inserted=job["slot"],job["inserted_index"]; common=np.array([i for i in range(25) if i!=slot])
        groups={"query":query,"fixed_heldout":held,"common_training":common,"removed":[slot],"inserted":[inserted],
                "query_replaced_class":query[labels[query]==job["replaced_class"]],"query_other_classes":query[labels[query]!=job["replaced_class"]]}
        df,dt=f-rf,t-rt
        components={"visual":4*df@np.swapaxes(rt,1,2),"text":4*rf@np.swapaxes(dt,1,2),"interaction":4*df@np.swapaxes(dt,1,2)}
        score32=4*f@np.swapaxes(t,1,2);rscore32=4*rf@np.swapaxes(rt,1,2)
        np.testing.assert_allclose(sum(components.values()),score32-rscore32,rtol=1e-4,atol=2e-5)
        initial_disagreements+=int((score32.argmax(-1)!=pred).sum());native_states+=pred.size
        endpoint={**job};query_values=None;rows=[]
        for group,ids in groups.items():
            values=paired(z,rz,labels,ids)
            values["visual_distance"]=fd[:,ids].mean(1);values["text_distance"]=td.mean(1)
            for term,x in components.items(): values[term+"_score_rms"]=np.sqrt((centered(x[:,ids])**2).mean((1,2)))
            if group in ("query","fixed_heldout","common_training"):
                c,cr=class_centers(f,labels,ids),class_centers(rf,labels,ids)
                values["centered_feature_response_rms"]=np.sqrt((((c-c[:1])-(cr-cr[:1]))**2).mean((1,2)))
            else: values["centered_feature_response_rms"]=np.zeros(101)
            for step in range(101):
                rows.append({"dataset":task["dataset"],"task_id":task["task_id"],"fit_id":job["fit_id"],"mode":job["mode"],"seed":job["seed"],"slot":slot,"candidate":job["candidate"],"replaced_class":job["replaced_class"],"group":group,"step":step,"images":len(ids),
                             **{name:float(v[step]) for name,v in values.items()}})
            endpoint.update({group+"_"+k:float(v[-1]) for k,v in values.items()})
            if group=="query": query_values=values
        group_writer=write_rows(group_stream,group_writer,rows)
        for k,name in enumerate(QUERY_METRICS): curves[number,:,k]=query_values[name]
        role_curves[number]=np.stack([paired(z,rz,labels,groups[g])["probability_tv"] for g in ("query","common_training","removed","inserted")],axis=-1)
        layer_curves[number]=ld
        stable=stable_fit_step(z,rz,labels,common)
        endpoint["both_common_correct_to_end_from_step"]=stable
        endpoint["query_tv_at_stable_fit"]=float(query_values["probability_tv"][stable]) if stable is not None else None
        endpoint["query_tv_change_after_stable_fit"]=float(query_values["probability_tv"][-1]-query_values["probability_tv"][stable]) if stable is not None else None
        f0=rf[0]; original=np.arange(25);support=np.array(job["support_indices"])
        fp,rp0=frozen_prototype(f0,labels,support),frozen_prototype(f0,labels,original)
        endpoint.update(initial_outgoing_incoming_distance=float(distance(f0[slot],f0[inserted])),
                        frozen_proto_query_flip_pct=float((fp[query]!=rp0[query]).mean()*100),
                        frozen_proto_query_accuracy_change_pp=float(((fp[query]==labels[query]).mean()-(rp0[query]==labels[query]).mean())*100))
        endpoints.append(endpoint)
        tv=.5*np.abs(prob-rprob).sum(-1)
        image_rows=[]
        for i in range(125):
            different=np.flatnonzero(pred[:,i]!=rp[:,i]);now=pred[-1,i]==labels[i];before=rp[-1,i]==labels[i]
            role="query" if i in query else "fixed_heldout" if i in held else "removed" if i==slot else "inserted" if i==inserted else "common_training" if i in common else "unused_candidate"
            image_rows.append({"fit_id":job["fit_id"],"task_id":task["task_id"],"dataset":task["dataset"],"mode":job["mode"],"seed":job["seed"],"slot":slot,"candidate":job["candidate"],"image_index":i,"image_key":task["image_keys"][i],"role":role,"class_index":int(labels[i]),"class_name":task["class_names"][labels[i]],
                               "reference_prediction":int(rp[-1,i]),"replacement_prediction":int(pred[-1,i]),"reference_correct":bool(before),"replacement_correct":bool(now),"corrected":bool(now and not before),"harmed":bool(before and not now),"first_different_step":int(different[0]) if len(different) else None,"different_steps":len(different),"endpoint_tv":float(tv[-1,i]),"endpoint_visual_distance":float(fd[-1,i])})
        image_writer=write_rows(image_stream,image_writer,image_rows)
        write_viewer(out,job,task,{"probability":prob,"reference_probability":rprob,"prediction":pred,"reference_prediction":rp,"visual_response":fd,"probability_tv":tv,"layer_response":ld,"text_response":td})
    group_stream.close();image_stream.close()
    dump_csv(target/"endpoints.csv",endpoints);dump_csv(target/"reference_endpoints.csv",reference_endpoints)
    np.savez_compressed(target/"curves.npz",query=curves,roles=role_curves,layers=layer_curves,metric_names=np.array(QUERY_METRICS),fit_ids=np.array([j["fit_id"] for j in replaced]))
    checks={"task_id":task["task_id"],"replacement_fits":len(replaced),"shams_bitexact":shams,
            "all_initial_observations_identical":True,"all_artifact_hashes_checked":True,
            "fp32_native_prediction_disagreements":initial_disagreements,"native_image_states":native_states}
    (target/"checks.json").write_text(json.dumps(checks,indent=2)+"\n")
    return {"task":task,"endpoints":endpoints,"references":reference_endpoints,"checks":checks}


def main(run, workers):
    from observe_support_replacements import verify
    cfg,reg=verify(run);analysis_reg=read(run/"analysis_registration.json")
    for name,h in analysis_reg["source_hashes"].items(): assert sha(ROOT/name)==h
    jobs=read(run/"fits.json");missing=[j["fit_id"] for j in jobs if not (run/"fits"/j["fit_id"]/"completed.json").exists()]
    assert not missing,f"Require all{len(jobs)}fixed fits; missing{len(missing)}"
    out=run/"analysis";assert not out.exists(),"Preserve prior analysis"
    out.mkdir();(out/"tasks").mkdir();(out/"viewers").mkdir();(out/"thumbnails").mkdir()
    from PIL import Image
    tasks=read(run/"tasks.json");images=read(run/"images.json")
    for t in tasks:
        for i,k in enumerate(t["image_keys"]):
            assert sha(images[k]["path"])==images[k]["sha256"]
            with Image.open(images[k]["path"]) as im:
                im=im.convert("RGB");im.thumbnail((224,224));im.save(out/"thumbnails"/f"{t['task_id']}_{i}.jpg",quality=84)
    results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(analyze_task,str(run),t) for t in tasks]
        for future in as_completed(futures):
            result=future.result();results.append(result);print('Analyzed '+result["task"]["task_id"],flush=True)
    result_map={r["task"]["task_id"]:r for r in results};results=[result_map[t["task_id"]] for t in tasks]
    endpoints=[r for result in results for r in result["endpoints"]]
    dump_csv(out/"all_endpoints.csv",endpoints);dump_csv(out/"reference_endpoints.csv",[r for x in results for r in x["references"]])
    summary={"status":"complete_descriptive_development_analysis","fits":len(jobs),"replacement_fits":len(endpoints),"tasks":8,"states_per_fit":101,"metric_names":QUERY_METRICS,
             "task_checks":[r["checks"] for r in results],"limitations":cfg["analysis"]["limitations"],"domain_condition_summaries":[]}
    for d in cfg["datasets"]:
        for mode,seed in (("joint",0),("joint",1),("vision_only",0),("text_only",0)):
            selected=[r for r in endpoints if r["dataset"]==d and r["mode"]==mode and r["seed"]==seed]
            row={"dataset":d,"mode":mode,"seed":seed,"replacement_fits":len(selected),"task_count":len(set(r["task_id"] for r in selected))}
            fields=["query_prediction_flip_pct","query_probability_tv","query_centered_logit_rms","query_accuracy_change_pp","query_confidence_change","removed_true_probability_change","inserted_true_probability_change","common_training_accuracy_pct","frozen_proto_query_flip_pct"]
            for field in fields:
                values=np.array([r[field] for r in selected]);row[field+"_mean"]=float(values.mean());row[field+"_median"]=float(np.median(values));row[field+"_min"]=float(values.min());row[field+"_max"]=float(values.max())
            summary["domain_condition_summaries"].append(row)
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    dump_csv(out/"domain_condition_summary.csv",summary["domain_condition_summaries"])
    print(json.dumps({"analysis":str(out),"fits":len(jobs),"paired_fits":len(endpoints)}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("run",type=Path);parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args();main(args.run.resolve(),args.workers)
