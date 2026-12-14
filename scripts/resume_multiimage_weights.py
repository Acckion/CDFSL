"""Resume one public immutable model with verified HTTP byte ranges."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import signal
import sys
import threading
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n")
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def main(run):
    start=time.monotonic();m=read(run/"metadata.json");old=m["stages"]["model"]
    assert old["status"]=="failed" and "model_range_resume" not in m["stages"]
    assert m["failures"][-1]["type"]=="KeyboardInterrupt"
    # Installation and download briefly overlapped; reconcile only from actual
    # terminal installation receipt, retaining the original metadata unchanged.
    shutil.copy2(run/"metadata.json",run/"metadata_before_range_resume.json")
    receipt=read(run/"environment_completion_receipt.json");assert receipt["status"]=="completed"
    m["stages"]["environment"]=receipt
    remaining=900-old["elapsed_seconds"];assert remaining>0
    folder=ROOT/m["model_folder"];metadata=read(run/"model-repository.json")
    info=next(x for x in metadata["siblings"] if x["rfilename"]=="model.safetensors")
    prefix=folder/"model.safetensors.partial";prefix_size=prefix.stat().st_size;size=info["size"]
    assert 0<prefix_size<size and not (folder/"model.safetensors").exists()
    pieces=folder/"range_resume";pieces.mkdir(exist_ok=False)
    stage=dict(status="running",command=[sys.executable,*sys.argv],workers=8,
               prefix_bytes=prefix_size,prefix_sha256=sha(prefix),remaining_seconds_cap=remaining,parts=[])
    m["stages"]["model_range_resume"]=stage
    m["operational_addendum"]=dict(reason="Stopped slow public single-stream transfer intentionally; reuse prefix and retrieve remaining8byte ranges. Same model/revision/SHA and900s total download/6GiB budget.",
        environment_receipt_reconciled=True,original_metadata_snapshot="metadata_before_range_resume.json",
        metadata_snapshot_sha256=sha(run/"metadata_before_range_resume.json"),new_download_script_sha256=sha(__file__))
    (run/Path(__file__).name).write_bytes(Path(__file__).read_bytes());write(run/"metadata.json",m)
    stop=threading.Event();deadline=start+remaining
    def timeout(*_):stop.set();raise TimeoutError("Original900second cumulative download cap")
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    pool=concurrent.futures.ThreadPoolExecutor(max_workers=8)
    try:
        def fetch(index,begin,end):
            address=f"https://huggingface.co/{m['repository']}/resolve/{m['revision']}/model.safetensors?download=true&range_part={index}"
            headers={"Range":f"bytes={begin}-{end}","Accept-Encoding":"identity","User-Agent":"CDFSL-public-model-research"}
            request=urllib.request.Request(address,headers=headers);path=pieces/f"part_{index:02d}"
            with urllib.request.urlopen(request,timeout=10) as response,path.open("xb") as out:
                assert response.status==206
                expected=f"bytes {begin}-{end}/{size}";assert response.headers.get("Content-Range")==expected
                total=0
                while True:
                    if stop.is_set() or time.monotonic()>deadline:raise TimeoutError("Range deadline")
                    data=response.read(1024*1024)
                    if not data:break
                    total+=len(data);assert total<=end-begin+1;out.write(data)
            assert path.stat().st_size==end-begin+1
            return dict(index=index,begin=begin,end=end,bytes=path.stat().st_size,sha256=sha(path),content_range=expected)
        futures=[]
        for index in range(8):
            begin=prefix_size+(size-prefix_size)*index//8
            end=prefix_size+(size-prefix_size)*(index+1)//8-1
            futures.append(pool.submit(fetch,index,begin,end))
        for future in concurrent.futures.as_completed(futures):
            stage["parts"].append(future.result());stage["elapsed_seconds"]=time.monotonic()-start;write(run/"metadata.json",m)
        pool.shutdown(wait=True)
        assembled=folder/"model.safetensors.assembled";assert not assembled.exists()
        with assembled.open("xb") as out:
            for source in [prefix,*[pieces/f"part_{i:02d}" for i in range(8)]]:
                with source.open("rb") as stream:shutil.copyfileobj(stream,out,length=1024*1024)
        assert assembled.stat().st_size==size and sha(assembled)==info["lfs"]["sha256"]
        assembled.rename(folder/"model.safetensors")
        manifest=old["files"]+[dict(name="model.safetensors",bytes=size,sha256=info["lfs"]["sha256"],public_repository_blob=info["blobId"])]
        assert len(manifest)==11
        for item in manifest:assert (folder/item["name"]).stat().st_size==item["bytes"] and sha(folder/item["name"])==item["sha256"]
        stage.update(status="completed",elapsed_seconds=time.monotonic()-start,final_model_sha256=info["lfs"]["sha256"],total_download_seconds=old["elapsed_seconds"]+time.monotonic()-start,
                     total_download_bytes=sum(p["bytes"] for p in manifest))
        assert stage["total_download_seconds"]<=900 and stage["total_download_bytes"]<=6*1024**3
        m["status"]="model_ready";write(folder/"download_manifest.json",dict(repository=m["repository"],revision=m["revision"],files=manifest))
        write(run/"metadata.json",m);print(json.dumps({k:v for k,v in stage.items() if k not in ["parts","command"]}),flush=True)
    except BaseException as error:
        stop.set();pool.shutdown(wait=True,cancel_futures=True)
        stage.update(status="failed",elapsed_seconds=time.monotonic()-start)
        m["failures"].append(dict(stage="model_range_resume",type=type(error).__name__,HTTP_status=getattr(error,"code",None)))
        m["status"]="model_range_resume_failed";write(run/"metadata.json",m)
        print(json.dumps(m["failures"][-1]),flush=True);raise RuntimeError("Public range transfer failed; exact original attempt and validated pieces retained") from None
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=="__main__":main(Path(sys.argv[1]).resolve())
