"""One conditional-only input-binding control, reusing the verified executor."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
import torch
from PIL import Image
from run_kd_readout_replication import ROOT,read,write,sha,timer
from run_conditional_transfer_execution import execute

CONFIG=ROOT/'experiments/configs/conditional_transfer_binding.json'


def prepare():
    started=time.monotonic();timer(240)
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    cfg=read(CONFIG);parent=ROOT/cfg['parent_run'];binding=ROOT/cfg['binding_run'];family=ROOT/cfg['teacher_family_run']
    pm=read(parent/'metadata.json');bm=read(binding/'metadata.json');fm=read(family/'metadata.json')
    for p,m in [(parent,pm),(binding,bm),(family,fm)]:
        assert m['status']=='completed_audited' and sha(p/'audit.json')==m['audit_sha256']
        assert read(p/'audit.json')['status']=='passed'
    tasks=read(parent/'tasks.json');images=read(parent/'images.json');indexes=read(binding/'row_indexes.json')
    assert sha(binding/'row_indexes.json')==bm['artifact_hashes']['row_indexes.json']
    assert len(tasks)==8 and set(t['episode_id'] for t in tasks)=={2,3}
    for obj in images.values():
        assert sha(obj['path'])==obj['sha256']
        with Image.open(obj['path']) as im:im.verify()
        with Image.open(obj['path']) as im:im.convert('RGB').load()
    parents=[p/f for p in [parent,binding,family] for f in ['metadata.json','audit.json','tasks.json']]
    parents += [parent/f for f in ['images.json','teacher_targets.npz','full_conditions.jsonl','summary.json','query_extension.json','archived_conditions.json']]
    parents += [binding/'row_indexes.json']
    tt=np.load(parent/'teacher_targets.npz');new={};original={};selected={}
    rr={(r['task_id'],r['condition']):r for r in [json.loads(s) for s in (parent/'full_conditions.jsonl').read_text().splitlines()]}
    teacher_inputs=[]
    for t in tasks:
        tid=t['task_id'];idx=np.array(indexes[tid]);np.testing.assert_array_equal(idx//5,np.arange(25)//5)
        assert sorted(idx.tolist())==list(range(25))
        selected[tid]=idx.tolist();original[tid]=tt[tid+'__unprojected_conditional'].copy()
        new[tid+'__unprojected_conditional']=original[tid][idx].copy()
        new[tid+'__NORM_full']=tt[tid+'__NORM_full'].copy()
        for c in pm['config']['conditions']:
            row=rr[tid,c]
            for key in ['output','adapters','trajectory']:
                p=parent/row[key];assert sha(p)==row[key+'_sha256'];parents.append(p)
        rel='scores/'+tid+'.npz';p=family/rel
        assert sha(p)==fm['artifacts'][rel];parents.append(p)
        teacher_inputs.append(dict(task_id=tid,path=str(p),sha256=sha(p)))
    # Carry the parent's source/config dependencies and explicit archived NORM references.
    parents += [Path(p) for p in pm['parent_hashes']]
    for p,d in pm['parent_hashes'].items():assert sha(p)==d
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_conditional_transfer_binding');run.mkdir()
    sources=list(pm['source_hashes'])+['scripts/run_conditional_transfer_binding.py','scripts/audit_conditional_transfer_binding.py',str(CONFIG.relative_to(ROOT)),'docs/literature/conditional_transfer_binding_20261021.json']
    for p in sources:
        dest=run/'source'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,dest)
    for name,obj in [('tasks.json',tasks),('images.json',images),('archived_conditions.json',read(parent/'archived_conditions.json')),('row_indexes.json',selected),('teacher_inputs.json',teacher_inputs)]:write(run/name,obj)
    np.savez_compressed(run/'teacher_targets.npz',**new);np.savez_compressed(run/'original_targets.npz',**original)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    m={k:pm[k] for k in ['weights','weights_sha256','source_provenance','imported_source_sha256','teacher_model_revision','teacher_model_manifest_sha256','teacher_parameter_hash','git_commit','python','torch','numpy','CUDA_build']}
    m.update(status='registered',config=cfg,git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,CUDA_build=torch.version.cuda,source_hashes={p:sha(ROOT/p) for p in sources},parent_hashes={str(p):sha(p) for p in parents},
        artifact_hashes={p:sha(run/p) for p in ['tasks.json','images.json','archived_conditions.json','row_indexes.json','teacher_inputs.json','teacher_targets.npz','original_targets.npz']},
        CPU_prepare_seconds=time.monotonic()-started,command=[sys.executable,*sys.argv],stages={},failures=[],GPU_seconds=0)
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(run=str(run.relative_to(ROOT)),status=m['status'],CPU_prepare_seconds=m['CPU_prepare_seconds']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','replay','full']);a=p.parse_args()
    prepare() if a.prepare else execute(a.run.resolve(),a.stage)
