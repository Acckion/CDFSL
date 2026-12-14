"""Bounded support-only native LVLM capability experiment, with conditional audit."""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
from multiimage_support import CODES,geometry,messages,probability,ridge_reference,gates,sha

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/"experiments/configs/multiimage_support_capability.json"
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n")


def processor(folder):
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(str(folder),trust_remote_code=False,local_files_only=True,
                                        min_pixels=50176,max_pixels=50176)


def prepare():
    start=time.monotonic();cfg=read(CONFIG);source=ROOT/cfg["source_run"];old=read(source/"metadata.json")
    def timeout(*_):raise TimeoutError("Fixed120second CPU preparation cap")
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,120)
    assert read(source/"audit.json")["status"]=="passed"
    infra=ROOT/cfg["infrastructure_run"];im=read(infra/"metadata.json")
    assert im["status"]=="model_ready" and im["stages"]["environment"]["status"]=="completed"
    model=ROOT/im["model_folder"];manifest=read(model/"download_manifest.json")
    assert manifest["revision"]==cfg["model"]["revision"]
    for item in manifest["files"]:assert sha(model/item["name"])==item["sha256"]
    for name in ["transformers","accelerate","bitsandbytes"]:assert importlib.metadata.version(name)==cfg["model"][name]
    from torchvision import transforms
    reference=transforms.Compose([transforms.Resize([257,257],interpolation=transforms.InterpolationMode.BILINEAR),transforms.CenterCrop(224)])
    source_tasks=read(source/"tasks.json");registry=read(source/"images.json");selected={};tasks=[]
    for di,d in enumerate(cfg["datasets"]):
        original=next(t for t in source_tasks if t["dataset"]==d and t["episode_id"]==0)
        cache=original["cached"];assert sha(cache["output"])==cache["output_sha256"]
        context=np.array([c*5+s for c in range(5) for s in range(4)])
        np.random.default_rng(2121+di).shuffle(context)
        task=dict(task_id=original["task_id"],dataset=d,episode_id=0,support_keys=original["image_keys"][:25],
                  context_positions=context.tolist(),heldout_positions=[4,9,14,19,24],identity_positions=[0,15],
                  cached_frozen_features=cache["output"],cached_frozen_features_sha256=cache["output_sha256"])
        for key in task["support_keys"]:
            item=registry[key];assert sha(item["path"])==item["sha256"]
            with Image.open(item["path"]) as image:
                image.verify()
            actual=geometry(item["path"])
            with Image.open(item["path"]) as image:expected=reference(image.convert("RGB"))
            np.testing.assert_array_equal(np.asarray(actual),np.asarray(expected))
            selected[key]=dict(**item,crop224_sha256=hashlib.sha256(np.asarray(actual).tobytes()).hexdigest())
        tasks.append(task)
    p=processor(model);ids=[p.tokenizer.encode(x,add_special_tokens=False) for x in CODES]
    assert all(len(x)==1 for x in ids) and len({x[0] for x in ids})==5
    # Verify complete21image request structure before any model/GPU use.
    dummy=Image.new("RGB",(224,224),(110,120,130))
    sample=messages([(dummy,CODES[i//4]) for i in range(20)],dummy)
    inputs=p.apply_chat_template(sample,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt")
    assert inputs["image_grid_thw"].tolist()==[[1,14,14]]*21
    image_id=p.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    assert int((inputs["input_ids"]==image_id).sum())==21*49
    run=ROOT/"experiments/runs"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")+"_multiimage_support")
    run.mkdir()
    paths=["scripts/run_multiimage_support.py","scripts/multiimage_support.py","scripts/audit_multiimage_support.py",
           str(CONFIG.relative_to(ROOT)),"docs/literature/multiimage_evidence_20261019.json"]
    hashes={}
    for path in paths:hashes[path]=sha(ROOT/path);shutil.copy2(ROOT/path,run/Path(path).name)
    write(run/"tasks.json",tasks);write(run/"images.json",selected)
    for t in tasks:
        with np.load(t["cached_frozen_features"]) as z:f=np.asarray(z["frozen_F"][:25]).copy()
        assert f.shape==(25,512)
        np.savez_compressed(run/(t["task_id"]+"_frozen_support.npz"),F=f,ridge_scores=ridge_reference(f))
    write(run/"CPU_smoke.json",dict(geometry_matches_original_all100images=True,code_ids=ids,
        native21image_grid_verified=True,merged_image_tokens=21*49,input_shapes={k:list(v.shape) for k,v in inputs.items()}))
    (run/"pip-freeze.txt").write_bytes(subprocess.check_output([sys.executable,"-m","pip","--disable-pip-version-check","freeze"],cwd=ROOT))
    (run/"git-status.txt").write_bytes(subprocess.check_output(["git","status","--short"],cwd=ROOT))
    (run/"git.diff").write_bytes(subprocess.check_output(["git","diff","--no-ext-diff"],cwd=ROOT))
    m=dict(status="registered",config=cfg,source_hashes=hashes,tasks_sha256=sha(run/"tasks.json"),images_sha256=sha(run/"images.json"),
           source_metadata_sha256=sha(source/"metadata.json"),source_audit_sha256=sha(source/"audit.json"),
           source_provenance=old["source_provenance"],imported_source_sha256=old["imported_source_sha256"],
           infrastructure_metadata_sha256=sha(infra/"metadata.json"),model_folder=str(model.relative_to(ROOT)),
           model_manifest_sha256=sha(model/"download_manifest.json"),model_files=manifest["files"],
           code_token_ids=[v[0] for v in ids],image_token_id=image_id,python=sys.version,torch=torch.__version__,numpy=np.__version__,
           git_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
           CPU_prepare_seconds=time.monotonic()-start,prepare_command=[sys.executable,*sys.argv],stages={},failures=[],
           new_neural_fits=0,original_query_observations_used=False,baseline_parameters_changed=False)
    assert m["CPU_prepare_seconds"]<=120
    write(run/"metadata.json",m);signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)


def parameter_hash(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        assert not p.requires_grad
        h.update(name.encode());h.update(str(p.dtype).encode());h.update(str(tuple(p.shape)).encode())
        h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def infer(model,p,msg,ids):
    prompt=p.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
    cpu=p.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt")
    note=dict(prompt=prompt,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),input_ids=cpu["input_ids"].numpy(),
              attention_mask=cpu["attention_mask"].numpy(),image_grid_thw=cpu.get("image_grid_thw",torch.empty((0,3),dtype=torch.int64)).numpy(),
              pixel_values_sha256=hashlib.sha256(cpu["pixel_values"].numpy().tobytes()).hexdigest() if "pixel_values" in cpu else None)
    if "image_grid_thw" in cpu:
        assert np.array_equal(note["image_grid_thw"],np.tile([1,14,14],(len(note["image_grid_thw"]),1)))
        assert int((cpu["input_ids"]==p.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum())==len(note["image_grid_thw"])*49
    with torch.inference_mode():
        out=model(**cpu.to("cuda"),use_cache=False,logits_to_keep=1,return_dict=True)
        logits=out.logits[0,-1].float().cpu().numpy()
    assert logits.ndim==1 and np.isfinite(logits).all()
    note["top_token_id"]=int(logits.argmax());note["top_token_text"]=p.tokenizer.decode([int(logits.argmax())])
    return logits,note


def execute(run):
    start=time.monotonic();m=read(run/"metadata.json");cfg=m["config"];assert not m["stages"]
    def timeout(*_):raise TimeoutError("Fixed900second GPU total cap including smoke and model load")
    signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGTERM,timeout);signal.setitimer(signal.ITIMER_REAL,900)
    stage=dict(status="running",command=[sys.executable,*sys.argv],completed_forwards=0);m["stages"]["diagnostic"]=stage
    def save():stage["elapsed_seconds"]=time.monotonic()-start;write(run/"metadata.json",m)
    save()
    try:
        for path,h in m["source_hashes"].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
        for path,h in m["imported_source_sha256"].items():assert sha(ROOT/"clip_baseline"/path)==h
        assert sha(run/"tasks.json")==m["tasks_sha256"] and sha(run/"images.json")==m["images_sha256"]
        for item in m["model_files"]:assert sha(ROOT/m["model_folder"]/item["name"])==item["sha256"]
        torch.set_num_threads(2);torch.manual_seed(2122);torch.cuda.manual_seed_all(2122)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        stage.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),initial_free_bytes=free)
        (run/"nvidia-smi.txt").write_bytes(subprocess.check_output(["nvidia-smi"]))
        import bitsandbytes as bnb
        from transformers import Qwen3VLForConditionalGeneration,BitsAndBytesConfig
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=["visual","lm_head"])
        model=Qwen3VLForConditionalGeneration.from_pretrained(str(ROOT/m["model_folder"]),local_files_only=True,
                trust_remote_code=False,quantization_config=quant,dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa")
        model.eval();model.requires_grad_(False)
        assert not any(isinstance(x,bnb.nn.Linear4bit) for x in model.model.visual.modules())
        quantized=sum(isinstance(x,bnb.nn.Linear4bit) for x in model.model.language_model.modules());assert quantized>0
        stage["quantized_language_linear_layers"]=quantized;stage["visual_model_quantized"]=False
        p=processor(ROOT/m["model_folder"]);ids=m["code_token_ids"];registry=read(run/"images.json");images={}
        for key,item in registry.items():
            assert sha(item["path"])==item["sha256"];image=geometry(item["path"])
            assert hashlib.sha256(np.asarray(image).tobytes()).hexdigest()==item["crop224_sha256"];images[key]=image
        tasks=read(run/"tasks.json");folder=run/"outputs";folder.mkdir(exist_ok=False)
        before=parameter_hash(model);stage["all_parameter_hash_before"]=before
        smoke=[]
        for name,content in [("text",[dict(type="text",text="Reply exactly with the single capital letter A.")]),
                            ("image",[dict(type="image",image=images[tasks[0]["support_keys"][0]]),dict(type="text",text="Reply exactly with the single capital letter A.")])]:
            msg=[dict(role="user",content=content)];logits,note=infer(model,p,msg,ids)
            assert int(logits.argmax())==ids[0],("Technical single-letter output smoke",name,note["top_token_text"])
            file=folder/("smoke_"+name+".npz");np.savez_compressed(file,logits=logits,input_ids=note.pop("input_ids"),attention_mask=note.pop("attention_mask"),image_grid_thw=note.pop("image_grid_thw"))
            smoke.append(dict(kind=name,output=str(file.relative_to(run)),output_sha256=sha(file),**note))
            if name=="image":
                replay,_=infer(model,p,msg,ids);np.testing.assert_array_equal(logits,replay)
        write(run/"smoke.json",dict(status="passed",cases=smoke,repeated_image_logits_exact=True));stage["smoke_passed"]=True;save()
        records=[]
        with (run/"predictions.jsonl").open("x") as stream:
            def run_cases(kind):
                for task in tasks:
                    with np.load(run/(task["task_id"]+"_frozen_support.npz")) as z:ridge=z["ridge_scores"]
                    positions=task["identity_positions"] if kind=="identity" else task["heldout_positions"]
                    for position in positions:
                        case_id=task["task_id"]+"_"+kind+"_s"+str(position)
                        for mi,mapping in enumerate(cfg["label_maps"]):
                            context=[(images[task["support_keys"][i]],CODES[mapping[i//5]]) for i in task["context_positions"]]
                            # The inference function receives pixels/context codes only.
                            query=images[task["support_keys"][position]]
                            logits,note=infer(model,p,messages(context,query),ids)
                            probabilities,mass=probability(logits,ids,mapping)
                            path=folder/(case_id+"_map"+str(mi)+".npz")
                            np.savez_compressed(path,logits=logits,input_ids=note.pop("input_ids"),attention_mask=note.pop("attention_mask"),image_grid_thw=note.pop("image_grid_thw"))
                            row=dict(case_id=case_id,task_id=task["task_id"],dataset=task["dataset"],kind=kind,support_position=position,map_index=mi,
                                true_class=position//5,canonical_prediction=int(probabilities.argmax()),canonical_probabilities=probabilities.tolist(),native_code_probability_mass=mass,
                                ridge_prediction=int(ridge[task["heldout_positions"].index(position)].argmax()) if kind=="heldout" else None,
                                output=str(path.relative_to(run)),output_sha256=sha(path),groundtruth_passed_to_model=False,**note)
                            stream.write(json.dumps(row,ensure_ascii=False)+"\n");stream.flush();records.append(row);stage["completed_forwards"]+=1;save()
            run_cases("identity")
            binding=gates(records,cfg,binding_only=True);write(run/"binding_gate.json",binding)
            if binding["binding_gate_met"]:run_cases("heldout")
        result=gates(records,cfg);after=parameter_hash(model);assert after==before
        stage.update(status="completed",all_parameter_hash_after=after,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
        assert stage["peak_GPU_reserved_bytes"]<=5*1024**3
        m["status"]="completed_pending_audit";save();result.update(status="pending_independent_audit",config=cfg,run=str(run.relative_to(ROOT)),GPU_seconds=stage["elapsed_seconds"],new_neural_fits=0,original_query_observations_used=False)
        write(run/"summary.json",result)
        print(json.dumps({k:result[k] for k in ["binding_pairs_both_correct","binding_gate_met","continue_gate_met","decision","GPU_seconds"]}),flush=True)
    except BaseException as error:
        stage.update(status="failed",peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else None)
        m["failures"].append(dict(stage="diagnostic",type=type(error).__name__,message=str(error)));m["status"]="technical_or_execution_failure";save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prepare",action="store_true");p.add_argument("--run",type=Path);args=p.parse_args()
    if args.prepare:prepare()
    else:execute(args.run.resolve())
