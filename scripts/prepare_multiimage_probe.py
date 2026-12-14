"""Isolated dependencies and pinned public model; no datasets or method changes."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
REPO="Qwen/Qwen3-VL-2B-Instruct"
REVISION="89644892e4d85e24eaac8bacfd4f463576704203"
SELECTED={"config.json","generation_config.json","preprocessor_config.json","video_preprocessor_config.json",
          "tokenizer_config.json","tokenizer.json","vocab.json","merges.txt","chat_template.json","model.safetensors","README.md"}


def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n")
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def prepare():
    run=ROOT/"experiments/runs"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")+"_multiimage_infrastructure")
    run.mkdir()
    m=dict(status="registered",repository=REPO,revision=REVISION,script_sha256=sha(__file__),
           command=[sys.executable,*sys.argv],python=sys.version,stages={},failures=[],
           budgets=dict(model_download_bytes=6*1024**3,model_download_seconds=900,environment_seconds=360,
                        planned_GPU_seconds=900,planned_GPU_memory_GiB=5),
           model_folder=str((ROOT/"experiments/weights"/("Qwen3-VL-2B-Instruct_"+REVISION[:12])).relative_to(ROOT)),
           environment=str((ROOT/".conda/envs"/run.name.replace("_multiimage_infrastructure","_multiimage_probe")).relative_to(ROOT)),
           baseline_environment_modified=False,new_neural_fits=0)
    (run/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    freeze=subprocess.check_output([sys.executable,"-m","pip","--disable-pip-version-check","freeze"],cwd=ROOT)
    (run/"baseline-pip-before.txt").write_bytes(freeze);m["baseline_pip_sha256"]=hashlib.sha256(freeze).hexdigest()
    (run/"git-status.txt").write_bytes(subprocess.check_output(["git","status","--short"],cwd=ROOT))
    (run/"git.diff").write_bytes(subprocess.check_output(["git","diff","--no-ext-diff"],cwd=ROOT))
    m["git_commit"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    write(run/"metadata.json",m);print(run,flush=True)


def environment(run):
    start=time.monotonic();m=read(run/"metadata.json");assert "environment" not in m["stages"]
    assert sha(__file__)==m["script_sha256"]
    def timeout(*_):raise TimeoutError("360-second environment setup cap")
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,360)
    env=ROOT/m["environment"];assert not env.exists();env.parent.mkdir(exist_ok=True,parents=True)
    stage=dict(status="running",command=[sys.executable,*sys.argv]);m["stages"]["environment"]=stage;write(run/"metadata.json",m)
    try:
        subprocess.run([sys.executable,"-m","venv","--system-site-packages",str(env)],check=True,timeout=60)
        import importlib.metadata
        # Retain the exact baseline torch/vision/numpy packages via inherited site-packages.
        constraints="".join(name+"=="+importlib.metadata.version(name)+"\n" for name in ["torch","torchvision","numpy"])
        (run/"constraints.txt").write_text(constraints)
        command=[str(env/"bin/python"),"-m","pip","--disable-pip-version-check","install","--only-binary=:all:",
                 "--constraint",str(run/"constraints.txt"),"--report",str(run/"pip-install-report.json"),
                 "transformers==4.57.1","accelerate==1.11.0","bitsandbytes==0.48.1"]
        stage["install_command"]=command
        child_env=os.environ.copy();child_env["CUDA_VISIBLE_DEVICES"]=""
        with (run/"environment-install.log").open("x") as log:
            subprocess.run(command,cwd=ROOT,env=child_env,stdout=log,stderr=subprocess.STDOUT,check=True,
                           timeout=max(1,350-(time.monotonic()-start)))
        smoke="import transformers,accelerate,bitsandbytes,torch;from transformers import Qwen3VLForConditionalGeneration,AutoProcessor;print(transformers.__version__,accelerate.__version__,bitsandbytes.__version__,torch.__version__)"
        stage["import_smoke"]=subprocess.check_output([str(env/"bin/python"),"-c",smoke],cwd=ROOT,env=child_env,timeout=30,text=True).strip()
        (run/"isolated-pip-freeze.txt").write_bytes(subprocess.check_output([str(env/"bin/python"),"-m","pip","--disable-pip-version-check","freeze"],cwd=ROOT,timeout=30))
        after=subprocess.check_output([sys.executable,"-m","pip","--disable-pip-version-check","freeze"],cwd=ROOT,timeout=30)
        assert hashlib.sha256(after).hexdigest()==m["baseline_pip_sha256"]
        stage["status"]="completed";stage["elapsed_seconds"]=time.monotonic()-start;assert stage["elapsed_seconds"]<=360
        m["status"]="environment_ready";write(run/"metadata.json",m);print(json.dumps(stage),flush=True)
    except BaseException as error:
        stage.update(status="failed",elapsed_seconds=time.monotonic()-start)
        m["failures"].append(dict(stage="environment",type=type(error).__name__,message=str(error)));m["status"]="environment_failed";write(run/"metadata.json",m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def model(run):
    start=time.monotonic();m=read(run/"metadata.json");assert "model" not in m["stages"]
    assert sha(__file__)==m["script_sha256"]
    stage=dict(status="running",command=[sys.executable,*sys.argv],files=[]);m["stages"]["model"]=stage;write(run/"metadata.json",m)
    def timeout(*_):raise TimeoutError("900-second model-download cap")
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,900)
    folder=ROOT/m["model_folder"];folder.mkdir(parents=True,exist_ok=True)
    try:
        url=f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true"
        with urllib.request.urlopen(url,timeout=20) as f:metadata=json.load(f)
        assert metadata["sha"]==REVISION and metadata.get("gated") is False
        assert metadata.get("cardData",{}).get("license")=="apache-2.0"
        write(run/"model-repository.json",metadata)
        files=[s for s in metadata["siblings"] if s["rfilename"] in SELECTED]
        assert {s["rfilename"] for s in files}==SELECTED
        assert sum(s["size"] for s in files)<=6*1024**3
        # Save small configs first, enabling CPU processor checks during weight transfer.
        files.sort(key=lambda s:(s["rfilename"].endswith(".safetensors"),s["rfilename"]))
        for info in files:
            name=info["rfilename"];path=folder/name;expected=info.get("lfs",{}).get("sha256")
            if path.exists():
                assert path.stat().st_size==info["size"] and (not expected or sha(path)==expected)
            else:
                part=path.with_name(path.name+".partial");assert not part.exists()
                address=f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}?download=true"
                request=urllib.request.Request(address,headers={"User-Agent":"CDFSL-public-model-research"})
                with urllib.request.urlopen(request,timeout=30) as response,part.open("xb") as stream:
                    total=0
                    while True:
                        chunk=response.read(1024*1024)
                        if not chunk:break
                        total+=len(chunk);assert total<=info["size"];stream.write(chunk)
                assert part.stat().st_size==info["size"]
                if expected:assert sha(part)==expected
                else:
                    data=part.read_bytes();git_hash=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
                    assert git_hash==info["blobId"]
                part.rename(path)
            stage["files"].append(dict(name=name,bytes=info["size"],sha256=sha(path),public_repository_blob=info["blobId"]))
            stage["elapsed_seconds"]=time.monotonic()-start;write(run/"metadata.json",m)
        stage["status"]="completed";stage["elapsed_seconds"]=time.monotonic()-start
        m["status"]="model_ready";write(folder/"download_manifest.json",dict(repository=REPO,revision=REVISION,files=stage["files"]))
        write(run/"metadata.json",m);print(json.dumps(dict(status="completed",files=len(stage["files"]),bytes=sum(x["bytes"] for x in stage["files"]),seconds=stage["elapsed_seconds"])),flush=True)
    except BaseException as error:
        stage.update(status="failed",elapsed_seconds=time.monotonic()-start)
        # Do not print redirect URLs or signed CDN query strings.
        m["failures"].append(dict(stage="model",type=type(error).__name__,HTTP_status=getattr(error,"code",None)))
        m["status"]="model_failed";write(run/"metadata.json",m);print(json.dumps(m["failures"][-1]),flush=True);raise RuntimeError("Pinned public model preparation failed; see recorded failure type") from None
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prepare",action="store_true");p.add_argument("--run",type=Path);p.add_argument("--stage",choices=["environment","model"]);args=p.parse_args()
    if args.prepare:prepare()
    elif args.stage=="environment":environment(args.run.resolve())
    else:model(args.run.resolve())
