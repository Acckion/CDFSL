"""Cached fixed native/member fusion; no new fitting or neural inference."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer

CONFIG=ROOT/'experiments/configs/response_function_readout.json'


def norm(z):
    z=np.asarray(z,float);z=z-z.mean(-1,keepdims=True);scale=np.linalg.norm(z,axis=-1,keepdims=True);assert np.all(scale>1e-12)
    return z/scale


def prepare():
    started=time.monotonic();timer(30);cfg=read(CONFIG);assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    source=ROOT/cfg['source_run'];meta=read(source/'metadata.json');assert meta['status']=='completed_audited' and read(source/'audit.json')['status']=='passed'
    parent=ROOT/meta['config']['source_run'];tasks=read(source/'tasks.json');assert tasks==read(parent/'tasks.json')
    new={(r['task_id'],r['condition']):r for r in (json.loads(s) for s in (source/'full_conditions.jsonl').read_text().splitlines())}
    old={(r['task_id'],r['condition']):r for r in read(parent/'outputs.json')};inputs=[]
    for task in tasks:
        for member in ['native']+cfg['members']:
            r=new[task['task_id'],member] if member in ['response','response_shuffled','invariance'] else old[task['task_id'],member]
            p=(source/r['output']) if member in ['response','response_shuffled','invariance'] else parent/r['path']
            h=r['output_sha256'] if member in ['response','response_shuffled','invariance'] else r['sha256'];assert sha(p)==h
            inputs.append(dict(task_id=task['task_id'],member=member,path=str(p),sha256=h,key='original'))
    rng=np.random.default_rng(84342);a=rng.normal(size=(10,5));b=rng.normal(size=(10,5));np.testing.assert_allclose(norm(a),norm(3*a+9),atol=1e-14,rtol=0)
    np.testing.assert_array_equal(norm(a).argmax(1),a.argmax(1));np.testing.assert_array_equal(((norm(a)+norm(a))/2).argmax(1),a.argmax(1))
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_response_function_readout');run.mkdir()
    sources=['scripts/response_function_readout.py','scripts/audit_response_function_readout.py',str(CONFIG.relative_to(ROOT)),'docs/EXPERIMENT_RULES.md']
    for p in sources:
        target=run/'source'/p;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,target)
    write(run/'tasks.json',tasks);write(run/'inputs.json',inputs)
    m=dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in sources},parent_hashes={str(source/f):sha(source/f) for f in ['metadata.json','summary.json','audit.json']},artifacts={'tasks.json':sha(run/'tasks.json'),'inputs.json':sha(run/'inputs.json')},
        source_code_commit=meta['git_commit'],data_provenance=meta['source_provenance'],CPU_prepare_seconds=time.monotonic()-started,prepare_command=[sys.executable,*sys.argv],registered_UTC=datetime.now(timezone.utc).isoformat(),smoke='normscale/offset,argmax,identityfusion verified',GPU_seconds=0)
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(dict(run=str(run.relative_to(ROOT)),status=m['status'])),flush=True)


def check(run,m):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/'source'/p)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifacts'].items():assert sha(run/p)==h


def analyze(run):
    started=time.monotonic();timer(30);m=read(run/'metadata.json');assert m['status']=='registered';check(run,m);cfg=m['config'];inputs={(r['task_id'],r['member']):r for r in read(run/'inputs.json')}
    truth=np.arange(75)//15;episodes=[];outputs=[];(run/'outputs').mkdir()
    for task in read(run/'tasks.json'):
        tid=task['task_id'];scores={}
        for c in ['native']+cfg['members']:
            r=inputs[tid,c];assert sha(r['path'])==r['sha256']
            with np.load(r['path']) as z:scores[c]=z[r['key']][25:].astype(float)
            assert scores[c].shape==(75,5) and np.isfinite(scores[c]).all()
        native=scores['native'].argmax(1);un=norm(scores['native']);coverage={}
        for c in cfg['members']:
            combined=.5*(un+norm(scores[c]));pred=combined.argmax(1);same=native==scores[c].argmax(1);assert np.all(pred[same]==native[same]);scores['native_plus_'+c]=combined
            coverage[c]=int(np.sum((native==truth)|(scores[c].argmax(1)==truth)))
        correct={c:z.argmax(1)==truth for c,z in scores.items()};path=run/'outputs'/(tid+'.npz');np.savez_compressed(path,**scores);outputs.append(dict(task_id=tid,path=str(path.relative_to(run)),sha256=sha(path)))
        episodes.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],correct={c:int(v.sum()) for c,v in correct.items()},
            native_changes={c:dict(breaks=int(np.sum(correct['native']&~v)),rescues=int(np.sum(~correct['native']&v))) for c,v in correct.items()},oracle_coverage_count=coverage))
    ds=cfg['datasets'];draws=np.random.default_rng(cfg['statistics']['seed']).integers(2,size=(8000,4,2))
    def array(c):return np.array([[e['correct'][c]*100/75 for e in episodes if e['dataset']==d] for d in ds])
    def stats(v):
        bs=np.stack([v[i][draws[:,i]].mean(1) for i in range(4)]).mean(0)
        return dict(mean_pp=float(v.mean()),descriptive_CI95_pp=np.quantile(bs,[.025,.975]).tolist(),by_dataset_pp={d:float(v[i].mean()) for i,d in enumerate(ds)})
    accuracy={c:stats(array(c)) for c in episodes[0]['correct']}
    comparisons={c:stats(array('native_plus_response')-array(c)) for c in ['native_plus_invariance','native_plus_response_shuffled','native_plus_native_seed','native_plus_RAW_full','native_plus_RAW_flat','native']}
    s=dict(status='completed_pending_audit',accuracy=accuracy,response_fusion_contrasts=comparisons,episodes=episodes,data_role=cfg['data_role'],new_method_claim=False)
    write(run/'outputs.json',outputs);write(run/'summary.json',s);m.update(status='completed_pending_audit',CPU_analysis_seconds=time.monotonic()-started,analysis_command=[sys.executable,*sys.argv],summary_sha256=sha(run/'summary.json'),outputs_sha256=sha(run/'outputs.json'));write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(status=m['status'],accuracy={c:round(v['mean_pp'],4) for c,v in accuracy.items()},contrasts=comparisons)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args();prepare() if a.prepare else analyze(a.run.resolve())
