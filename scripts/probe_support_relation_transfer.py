"""Descriptive cached query geometry; never used as student input or selector."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1];CONFIG=ROOT/'experiments/configs/support_relation_interface_transfer_probe.json'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def normalized(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def profiles(x):
    x=normalized(np.array(x,dtype=np.float64));mu=x[:25].mean(0);a=x[:25]-mu;b=x[25:]-mu;p=b@a.T
    residual=(p.reshape(75,5,5)-p.reshape(75,5,5).mean(axis=2,keepdims=True)).reshape(75,25)
    return normalized(p),normalized(residual)
def support_kernel(x):
    s=normalized(np.array(x[:25],dtype=np.float64));k=s@s.T;np.fill_diagonal(k,0);r=k.sum(1);k=k-(r[:,None]+r[None,:])/23+k.sum()/(24*23);np.fill_diagonal(k,0);return k/np.linalg.norm(k)

def run(stage):
    started=time.monotonic();cfg=read(CONFIG);folder=ROOT/cfg['primary_run'];m=read(folder/'metadata.json');assert read(folder/f'stage_{stage}_audit.json')['status']=='passed'
    def stop(*_):raise TimeoutError('Fixed supplementaryCPUbudget')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,30)
    tasks=[t for t in read(folder/'tasks.json') if t['stage']==stage];rr=[json.loads(s) for s in (folder/f'{stage}_conditions.jsonl').read_text().splitlines()];lookup={(r['task_id'],r['condition']):r for r in rr};records=[];parents={}
    for t in tasks:
        tid=t['task_id'];qpath=ROOT/m['config']['qwen_feature_run']/'features'/f'{tid}.npz';assert sha(qpath)==m['parent_hashes'][str(qpath)]
        with np.load(qpath) as z:q=z['V'].copy()
        tq,tr=profiles(q);kt=support_kernel(q);parents[str(qpath)]=sha(qpath)
        for c in ['joint']+m['config']['conditions']:
            path=Path(t['cached']['output']) if c=='joint' else folder/lookup[tid,c]['output'];parents[str(path)]=sha(path)
            assert parents[str(path)]==(t['cached']['output_sha256'] if c=='joint' else lookup[tid,c]['output_sha256'])
            with np.load(path) as z:x=z['adapted_F'].copy() if c=='joint' else z['F'].copy()
            a,b=profiles(x);row=dict(task_id=tid,dataset=t['dataset'],condition=c,S_kernel_alignment=float(np.sum(support_kernel(x)*kt)),Q_profile_alignment=float(np.mean(np.sum(a*tq,axis=1))),Q_withinclass_profile_alignment=float(np.mean(np.sum(b*tr,axis=1))),query_labels_used=False)
            if c!='joint':
                trajectory=folder/lookup[tid,c]['trajectory'];parents[str(trajectory)]=sha(trajectory);trace=read(trajectory)['trajectory'];row['training_first_relation_loss']=trace[0]['relation_loss'];row['training_last_relation_loss']=trace[-1]['relation_loss']
            records.append(row)
    metrics=['S_kernel_alignment','Q_profile_alignment','Q_withinclass_profile_alignment'];macro={};bydomain={}
    for c in ['joint']+m['config']['conditions']:
        group=[r for r in records if r['condition']==c];macro[c]={k:float(np.mean([r[k] for r in group])) for k in metrics};bydomain[c]={d:{k:float(np.mean([r[k] for r in group if r['dataset']==d])) for k in metrics} for d in m['config']['datasets']}
    result=dict(status='descriptive_completed',stage=stage,config=cfg,source_hashes={str(CONFIG.relative_to(ROOT)):sha(CONFIG),'scripts/probe_support_relation_transfer.py':sha(__file__)},parent_hashes=parents,macro=macro,by_dataset=bydomain,episodes=records,CPU_seconds=time.monotonic()-started,command=[sys.executable,*sys.argv],limits='Noquerylabelsused; teacherqueryfeaturesonlymeasuredposthocafterprimaryaudit. Geometryalignmentisnot classificationutility andcannotrescuefailedprimarygates. No independentfullencoderaudit; cachedfeaturesalreadyhashverified.')
    dest=folder/f'stage_{stage}_transfer_probe.json';assert not dest.exists();dest.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps({k:result[k] for k in ['status','stage','macro','CPU_seconds']}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['A','B'],required=True);a=p.parse_args();run(a.stage)
