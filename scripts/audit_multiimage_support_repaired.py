"""CPU-only provenance, native-input, scoring and fixed-gate audit."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n")
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def audit(run):
    start=time.monotonic();m=read(run/"metadata.json");s=read(run/"summary.json");cfg=m["config"]
    assert m["status"]=="audit_failed" and m["stages"]["diagnostic"]["status"]=="completed"
    assert m["failures"][-1]["type"]=="TypeError" and "canonical_probabilities" in m["failures"][-1]["message"]
    def timeout(*_):raise TimeoutError("120second CPU audit cap")
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,120)
    try:
        from transformers import AutoProcessor
        from torchvision import transforms
        for path,h in m["source_hashes"].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
        for path,h in m["imported_source_sha256"].items():assert sha(ROOT/"clip_baseline"/path)==h
        assert sha(run/"tasks.json")==m["tasks_sha256"] and sha(run/"images.json")==m["images_sha256"]
        source=ROOT/cfg["source_run"];assert sha(source/"metadata.json")==m["source_metadata_sha256"] and sha(source/"audit.json")==m["source_audit_sha256"]
        infra=ROOT/cfg["infrastructure_run"];assert sha(infra/"metadata.json")==m["infrastructure_metadata_sha256"]
        im=read(infra/"metadata.json");assert im["status"]=="model_ready" and im["stages"]["environment"]["status"]=="completed"
        for item in m["model_files"]:assert sha(ROOT/m["model_folder"]/item["name"])==item["sha256"]
        tasks=read(run/"tasks.json");old={t["task_id"]:t for t in read(source/"tasks.json")};registry=read(run/"images.json")
        assert len(tasks)==4 and set(registry)=={k for t in tasks for k in t["support_keys"]}
        assert not any("query" in k for t in tasks for k in t)
        pictures={};crop=transforms.Compose([transforms.Resize([257,257],interpolation=transforms.InterpolationMode.BILINEAR),transforms.CenterCrop(224)])
        for key,item in registry.items():
            assert sha(item["path"])==item["sha256"]
            with Image.open(item["path"]) as image:pictures[key]=crop(image.convert("RGB"))
            assert hashlib.sha256(np.asarray(pictures[key]).tobytes()).hexdigest()==item["crop224_sha256"]
        ridge={}
        for t in tasks:
            expected=old[t["task_id"]];assert t["support_keys"]==expected["image_keys"][:25]
            assert t["cached_frozen_features"]==expected["cached"]["output"] and sha(t["cached_frozen_features"])==t["cached_frozen_features_sha256"]
            positions=np.array([c*5+slot for c in range(5) for slot in range(4)]);h=np.eye(20)-np.ones((20,20))/20
            assert set(t["context_positions"])==set(positions) and t["heldout_positions"]==[4,9,14,19,24]
            expected_order=positions.copy();np.random.default_rng(2121+cfg["datasets"].index(t["dataset"])).shuffle(expected_order)
            np.testing.assert_array_equal(expected_order,t["context_positions"])
            with np.load(t["cached_frozen_features"]) as z:f=z["frozen_F"][:25].astype(float)
            with np.load(run/(t["task_id"]+"_frozen_support.npz")) as z:
                np.testing.assert_array_equal(z["F"],f)
                x=f[positions];q=f[t["heldout_positions"]];y=np.eye(5)[np.repeat(np.arange(5),4)]
                coefficient=np.linalg.lstsq(h@(x@x.T)@h+np.eye(20),h@y,rcond=None)[0]
                value=(q-x.mean(0))@x.T@h@coefficient+.2
                np.testing.assert_allclose(value,z["ridge_scores"],atol=1e-10,rtol=0);ridge[t["task_id"]]=value
        p=AutoProcessor.from_pretrained(str(ROOT/m["model_folder"]),local_files_only=True,trust_remote_code=False,min_pixels=50176,max_pixels=50176)
        ids=[p.tokenizer.encode(code,add_special_tokens=False)[0] for code in "ABCDE"]
        assert ids==m["code_token_ids"]
        records=[json.loads(line) for line in (run/"predictions.jsonl").read_text().splitlines()]
        lookup={t["task_id"]:t for t in tasks};maximum=0.;independent=[]
        instruction=("The class codes A, B, C, D, E are arbitrary names for five visual categories. Images with the same code belong to the same category. Infer the query image's class from the reference images. Reply with exactly one capital letter: A, B, C, D, or E. Do not add any other text.")
        for row in records:
            t=lookup[row["task_id"]];position=row["support_position"];mapping=cfg["label_maps"][row["map_index"]]
            assert row["true_class"]==position//5 and not row["groundtruth_passed_to_model"]
            assert position in t["identity_positions"] if row["kind"]=="identity" else position in t["heldout_positions"]
            contents=[{"type":"text","text":instruction+"\n"}]
            for i,pos in enumerate(t["context_positions"]):
                code="ABCDE"[mapping[pos//5]]
                contents += [{"type":"text","text":"Reference %02d:\n"%(i+1)},
                             {"type":"image","image":pictures[t["support_keys"][pos]]},
                             {"type":"text","text":"\nClass code: "+code+"\n"}]
            contents += [{"type":"text","text":"Query image (class code not given):\n"},
                         {"type":"image","image":pictures[t["support_keys"][position]]},
                         {"type":"text","text":"\nIts class code is:"}]
            msg=[{"role":"user","content":contents}]
            prompt=p.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
            assert prompt==row["prompt"] and hashlib.sha256(prompt.encode()).hexdigest()==row["prompt_sha256"]
            native=p.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt")
            assert hashlib.sha256(native["pixel_values"].numpy().tobytes()).hexdigest()==row["pixel_values_sha256"]
            assert sha(run/row["output"])==row["output_sha256"]
            with np.load(run/row["output"]) as z:
                for key in ["input_ids","attention_mask","image_grid_thw"]:np.testing.assert_array_equal(z[key],native[key].numpy())
                assert z["image_grid_thw"].tolist()==[[1,14,14]]*21
                logits=z["logits"].astype(float);assert np.isfinite(logits).all();selected=logits[ids]
                exp=np.exp(selected-selected.max());canonical=(exp/exp.sum())[mapping]
                mass=float(np.exp(selected-logits.max()).sum()/np.exp(logits-logits.max()).sum())
                maximum=max(maximum,float(np.max(abs(canonical-row["canonical_probabilities"]))))
                np.testing.assert_allclose(canonical,row["canonical_probabilities"],atol=1e-12,rtol=0)
                assert abs(mass-row["native_code_probability_mass"])<1e-12
                assert int(logits.argmax())==row["top_token_id"] and int(canonical.argmax())==row["canonical_prediction"]
            if row["kind"]=="heldout":assert row["ridge_prediction"]==int(ridge[t["task_id"]][position//5].argmax())
            independent.append({**row,"canonical_probabilities":canonical.tolist()})
        # Recompute the binding decision without importing the experiment's helper.
        identity=[r for r in records if r["kind"]=="identity"];assert len(identity)==16
        cases={r["case_id"] for r in identity};assert len(cases)==8
        pair_correct=0;consistent=0
        for case in cases:
            pair=[r for r in identity if r["case_id"]==case];assert sorted(r["map_index"] for r in pair)==[0,1]
            pair_correct+=int(all(r["canonical_prediction"]==r["true_class"] for r in pair))
            consistent+=int(pair[0]["canonical_prediction"]==pair[1]["canonical_prediction"])
        assert pair_correct==s["binding_pairs_both_correct"] and (pair_correct>=7)==s["binding_gate_met"]
        assert abs(consistent/8-s["label_renaming_consistency"])<1e-12
        held=[r for r in records if r["kind"]=="heldout"]
        if pair_correct<7:assert not held and not s["continue_gate_met"]
        else:
            assert len(held)==40;accuracy={};all_consistent=[]
            for d in cfg["datasets"]:
                subset=[r for r in held if r["dataset"]==d];case_ids={r["case_id"] for r in subset};assert len(case_ids)==5
                model_correct=0;ridge_correct=0
                for case in case_ids:
                    pair=[r for r in subset if r["case_id"]==case];assert sorted(r["map_index"] for r in pair)==[0,1]
                    prediction=np.mean([r["canonical_probabilities"] for r in pair],axis=0).argmax()
                    model_correct+=prediction==pair[0]["true_class"];ridge_correct+=pair[0]["ridge_prediction"]==pair[0]["true_class"]
                    all_consistent.append(pair[0]["canonical_prediction"]==pair[1]["canonical_prediction"])
                accuracy[d]=dict(model_accuracy_pp=20*model_correct,frozen4shot_ridge_accuracy_pp=20*ridge_correct)
                for key,value in accuracy[d].items():assert abs(value-s["by_dataset"][d][key])<1e-12
            differences=[v["model_accuracy_pp"]-v["frozen4shot_ridge_accuracy_pp"] for v in accuracy.values()]
            t=cfg["heldout"]["gates"]
            passed=bool(np.mean(differences)>=t["macro_advantage_over_frozen4shot_ridge_min_pp"] and
                sum(v>0 for v in differences)>=t["minimum_positive_domains"] and min(differences)>=t["worst_domain_delta_min_pp"] and
                min(v["model_accuracy_pp"] for v in accuracy.values())>=t["minimum_accuracy_each_domain_pp"] and np.mean(all_consistent)>=t["canonical_argmax_label_renaming_consistency_min"])
            assert passed==s["continue_gate_met"]
        smoke=read(run/"smoke.json");assert smoke["status"]=="passed" and smoke["repeated_image_logits_exact"]
        for case in smoke["cases"]:
            assert sha(run/case["output"])==case["output_sha256"]
            with np.load(run/case["output"]) as z:assert int(z["logits"].argmax())==ids[0]
        stage=m["stages"]["diagnostic"]
        assert stage["all_parameter_hash_before"]==stage["all_parameter_hash_after"] and stage["peak_GPU_reserved_bytes"]<=5*1024**3
        assert stage["elapsed_seconds"]<=900 and stage["completed_forwards"]==len(records)
        report=dict(status="passed",CPU_audit_seconds=time.monotonic()-start,independent_probability_max_error=maximum,
                    every_prompt_pixel_labelmap_and_input_reconstructed=True,source_only_support_lineage_and_frozen4shot_SVD_verified=True,
                    binding_and_conditional_heldout_gates_recomputed=True,parameters_unchanged_verified=True,
                    original_query_observations_used=False)
        write(run/"audit.json",report);m["status"]="completed_audited";m["CPU_audit"]=report;write(run/"metadata.json",m)
        print(json.dumps(report),flush=True)
    except BaseException as error:
        m["status"]="audit_failed";m["failures"].append(dict(stage="CPU_audit",type=type(error).__name__,message=str(error)));write(run/"metadata.json",m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("run",type=Path);audit(p.parse_args().run.resolve())
