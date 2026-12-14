"""CPU-only, source-frozen decomposition of support aggregation and metric orientation."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from multiimage_support import sha
from support_statistics import readouts,summarize,prepare,discriminant,unit

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/support_statistics_diagnostic.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def limit(seconds):
    def timeout(*_):raise TimeoutError(f'Fixed CPU cap{seconds}s')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)

def register():
    start=time.monotonic();cfg=read(CONFIG);limit(cfg['budget']['CPU_prepare_max_seconds']);source=ROOT/cfg['source_run'];cache=ROOT/cfg['visual_cache_run'];old=read(source/'metadata.json');cm=read(cache/'metadata.json')
    for parent in [source,cache]:assert read(parent/'metadata.json')['status']=='completed_audited' and read(parent/'audit.json')['status']=='passed'
    for path,h in old['source_hashes'].items():assert sha(ROOT/path)==h
    for path,h in old['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h
    tasks=read(source/'tasks.json');assert tasks==read(cache/'tasks.json') and len(tasks)==8
    vh={};bh={}
    for t in tasks:
        tid=t['task_id'];v=cache/(tid+'_visual.npz');assert sha(v)==cm['visual_hashes'][tid];vh[tid]=sha(v)
        for key in ['output','adapters']:assert sha(t['cached'][key])==t['cached'][key+'_sha256']
        bh[tid]=t['cached']['output_sha256']
    # Small direct-primal parity before any measured readout.
    rng=np.random.default_rng(83467);x=rng.normal(size=(30,32));y=np.repeat(np.arange(5),5);xx,mu,r,tr,lp=prepare(x,np.arange(25),y);errors={}
    for mode in ['ISO','FULL']:
        precision=np.eye(32)*(32/tr) if mode=='ISO' else 32*np.linalg.inv(r.T@r+tr*np.eye(32));delta=xx[:,None,:]-mu[None];full=-.5*np.einsum('ncd,df,ncf->nc',delta,precision,delta)+lp;ours=discriminant(xx,mu,r,tr,lp,mode);err=float(np.max(abs((full-full.mean(1,keepdims=True))-(ours-ours.mean(1,keepdims=True)))));assert err<=1e-7;errors[mode]=err
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_support_statistics');run.mkdir();paths=['scripts/support_statistics.py','scripts/run_support_statistics_diagnostic.py','scripts/audit_support_statistics.py','scripts/multiimage_support.py',str(CONFIG.relative_to(ROOT)),'docs/literature/support_statistics_20261019.json'];hashes={}
    for path in paths:hashes[path]=sha(ROOT/path);shutil.copy2(ROOT/path,run/Path(path).name)
    write(run/'tasks.json',tasks);write(run/'smoke.json',dict(status='passed',synthetic_direct_precision_centered_logit_errors=errors))
    for name,args in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(args,cwd=ROOT))
    metadata=dict(status='registered',config=cfg,source_hashes=hashes,source_run_hashes={n:sha(source/n) for n in ['metadata.json','audit.json','summary.json','tasks.json','images.json']},visual_cache_hashes={n:sha(cache/n) for n in ['metadata.json','audit.json','tasks.json']},visual_hashes=vh,baseline_feature_hashes=bh,tasks_sha256=sha(run/'tasks.json'),source_provenance=old['source_provenance'],data_registry_sha256=old['images_sha256'],model_manifest_sha256=old['model_manifest_sha256'],imported_source_sha256=old['imported_source_sha256'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-start,GPU_seconds=0,new_neural_fits=0,new_model_downloads=0,stages={},failures=[])
    write(run/'metadata.json',metadata);signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)

def execute(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='registered';limit(cfg['budget']['CPU_diagnostic_max_seconds']);st=dict(status='running',command=[sys.executable,*sys.argv]);m['stages']['diagnostic']=st;write(run/'metadata.json',m)
    try:
        for path,h in m['source_hashes'].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
        for path,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h
        assert sha(run/'tasks.json')==m['tasks_sha256'];source=ROOT/cfg['source_run'];cache=ROOT/cfg['visual_cache_run']
        for name,h in m['source_run_hashes'].items():assert sha(source/name)==h
        for name,h in m['visual_cache_hashes'].items():assert sha(cache/name)==h
        previous=read(source/'summary.json');tasks=read(run/'tasks.json');labels=np.repeat(np.arange(5),5);truth=np.repeat(np.arange(5),15);episodes=[]
        for ti,task in enumerate(tasks):
            tid=task['task_id'];assert sha(cache/(tid+'_visual.npz'))==m['visual_hashes'][tid] and sha(task['cached']['output'])==m['baseline_feature_hashes'][tid]
            with np.load(cache/(tid+'_visual.npz')) as z:v=z['V'].copy()
            with np.load(task['cached']['output']) as z:f=z['frozen_F'].copy();j=z['adapted_F'].copy();native=z['native_logits'][25:].copy()
            support_predictions={};query_predictions={'native':native.argmax(1).tolist()}
            for bi,(bank,features) in enumerate([('V',v),('F0',f),('J',j)]):
                if bank!='J':
                    for i in range(25):
                        tr=np.delete(np.arange(25),i);scores=readouts(features,tr,labels[tr],ti,bi,cfg)
                        for key,score in scores.items():support_predictions.setdefault(bank+'_'+key,[]).append(int(score[i].argmax()))
                scores=readouts(features,np.arange(25),labels,ti,bi,cfg)
                for key,score in scores.items():assert np.isfinite(score).all();query_predictions[bank+'_'+key]=score[25:].argmax(1).tolist()
                if bank!='J':
                    key='DC_V_GDA' if bank=='V' else 'F0_GDA';pe=next(e for e in previous['support_screen']['episodes'] if e['task_id']==tid);qe=next(e for e in previous['query_screen']['episodes'] if e['task_id']==tid);assert support_predictions[bank+'_FULL']==pe['predictions'][key] and query_predictions[bank+'_FULL']==qe['predictions'][key]
            sc={k:int(np.sum(np.array(p)==labels)) for k,p in support_predictions.items()};qc={k:int(np.sum(np.array(p)==truth)) for k,p in query_predictions.items()}
            for bank in ['V','F0','J']:
                if bank!='J':sc[bank+'_ROTATED_mean']=float(np.mean([sc[f'{bank}_ROTATED_{seed}'] for seed in cfg['random_seeds']]))
                qc[bank+'_ROTATED_mean']=float(np.mean([qc[f'{bank}_ROTATED_{seed}'] for seed in cfg['random_seeds']]))
            episodes.append(dict(task_id=tid,dataset=task['dataset'],support_correct=sc,query_correct=qc,support_predictions=support_predictions,query_predictions=query_predictions))
        summary=summarize(episodes,cfg);summary.update(status='pending_independent_audit',run=str(run.relative_to(ROOT)),config=cfg,episodes=episodes,GPU_seconds=0,new_neural_fits=0,new_model_downloads=0);write(run/'summary.json',summary);st.update(status='completed',elapsed_seconds=time.monotonic()-start);m['status']='completed_pending_audit';write(run/'metadata.json',m)
        print(json.dumps(dict(orientation_passed=summary['orientation_passed'],joint_passed=summary['joint_passed'],route_passed=summary['route_passed'],V_query={k:v['mean_pp'] for k,v in summary['query_accuracy'].items() if k in ['V_FULL','V_ISO','V_ROTATED_mean','V_MEAN_COS','V_MEDOID_COS']},J_query={k:v['mean_pp'] for k,v in summary['query_accuracy'].items() if k in ['native','J_FULL','J_ISO','J_RIDGE']},CPU_seconds=st['elapsed_seconds'])),flush=True)
    except BaseException as error:
        st.update(status='failed',elapsed_seconds=time.monotonic()-start);m['status']='technical_failure';m['failures'].append(dict(type=type(error).__name__,message=str(error)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--run',type=Path);a=ap.parse_args()
    if a.prepare:register()
    else:execute(a.run.resolve())
