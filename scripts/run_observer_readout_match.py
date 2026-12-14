"""Cache-only observer/readout control; no new model or neural fitting."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/observer_readout_match.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def limit(seconds):
    def timeout(*_):raise TimeoutError(f'Fixed CPUcap{seconds}')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)
def processed(x):
    x=np.asarray(x,dtype=float);x=x/np.linalg.norm(x,axis=1,keepdims=True);x=x-x[:25].mean(0)
    return x/np.sqrt(np.mean(np.sum(x[:25]**2,axis=1)))
def unit(x):
    x=np.asarray(x,dtype=float);x=x-x.mean(1,keepdims=True);norm=np.linalg.norm(x,axis=1,keepdims=True)
    assert np.all(norm>1e-12) and np.isfinite(x).all();return x/norm
def ridge(x):
    target=np.eye(5)[np.repeat(np.arange(5),5)]-.2
    return x@x[:25].T@np.linalg.solve(x[:25]@x[:25].T+np.eye(25),target)+.2
def evaluate(banks,native,old):
    x={k:processed(v) for k,v in banks.items()};s={k+'_ridge':ridge(v) for k,v in x.items()}
    out=dict(s,native=native,old_archived_DINO_CLS_concat=old)
    for k in x:out['J_'+k]=(unit(native)+unit(s[k+'_ridge']))/2
    out['DINO_avg_jointkernel']=ridge(np.concatenate([x['A'],x['DINO_avg']],axis=1)/np.sqrt(2))
    out['A_DINO_avg_late']=(unit(s['A_ridge'])+unit(s['DINO_avg_ridge']))/2
    np.testing.assert_allclose(ridge(np.concatenate([x['DINO_avg'],x['DINO_avg']],axis=1)/np.sqrt(2)),s['DINO_avg_ridge'],atol=1e-10,rtol=0)
    return out

def smoke():
    rng=np.random.default_rng(83527);x=rng.normal(size=(100,9));z=processed(x);target=np.eye(5)[np.repeat(np.arange(5),5)]-.2
    u,s,vt=np.linalg.svd(z[:25],full_matrices=False);beta=vt.T@((s/(s*s+1))[:,None]*(u.T@target))
    np.testing.assert_allclose(ridge(z),z@beta+.2,atol=1e-10,rtol=0)
    y=np.vstack([x[:25],x[25:26]]);np.testing.assert_allclose(ridge(processed(y))[-1],ridge(z)[25],atol=1e-10,rtol=0)
    return {'status':'passed','independent_primal_SVD':True,'querybatch_independence':True}

def summarize(rows,cfg):
    assert len(rows)==8;draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,2,(4000,4,2))
    def stat(fn):
        a=np.array([[fn(r) for r in rows if r['dataset']==d] for d in cfg['datasets']],int)
        samples=np.stack([a[i][draws[:,i]].sum(1) for i in range(4)],1).sum(1)*100/600
        return dict(mean_pp=float(a.sum()*100/600),CI95_pp=np.quantile(samples,[.025,.975]).tolist(),by_dataset_pp={d:float(a[i].sum()*100/150) for i,d in enumerate(cfg['datasets'])})
    accuracy={k:stat(lambda r:r['counts'][k]) for k in rows[0]['counts']}
    pairs={'primary_native':('J_DINO_avg','native'),'primary_frozen_CLIP':('J_DINO_avg','J_F0'),
           'Qwen_primary':('J_V','J_DINO_avg'),'primary_early_fit':('J_DINO_avg','DINO_avg_jointkernel'),
           'same_heads_late_early':('A_DINO_avg_late','DINO_avg_jointkernel')}
    contrasts={k:stat(lambda r:r['counts'][a]-r['counts'][b]) for k,(a,b) in pairs.items()}
    g=cfg['generic_observer_gate'];gates={}
    for key,t in [('primary_native',g['primary_minus_native_min_pp']),('primary_frozen_CLIP',g['primary_minus_J_F0_min_pp'])]:
        v=contrasts[key];gates['gain_'+key]=v['mean_pp']>=t;gates['CI_'+key]=v['CI95_pp'][0]>0
    dom=list(contrasts['primary_native']['by_dataset_pp'].values());gates['positive_domains']=sum(v>0 for v in dom)>=g['minimum_positive_domains_vs_native'];gates['worst_domain']=min(dom)>=g['worst_domain_vs_native_min_pp']
    v=contrasts['Qwen_primary'];specific=v['mean_pp']>=cfg['observer_specificity_gate']['J_V_minus_primary_min_pp'] and v['CI95_pp'][0]>0
    return dict(accuracy=accuracy,contrasts=contrasts,generic_observer_gates={k:bool(v) for k,v in gates.items()},generic_observer_gate_passed=all(gates.values()),observer_specificity_gate_passed=bool(specific))

def prepare():
    start=time.monotonic();cfg=read(CONFIG);limit(cfg['budget']['CPU_prepare_max_seconds']);dino=ROOT/cfg['dino_run'];qwen=ROOT/cfg['qwen_run']
    assert read(dino/'audit.json')['status']==read(qwen/'audit.json')['status']=='passed'
    tasks=read(dino/'tasks.json');qtask={t['task_id']:t for t in read(qwen/'tasks.json')};assert len(tasks)==8
    for t in tasks:
        qt=qtask[t['task_id']]
        for key in ['dataset','episode_id','assignments','image_keys']:assert t[key]==qt[key]
        assert t['cached']['output_sha256']==qt['cached']['output_sha256']==sha(t['cached']['output'])
    paths=['scripts/run_observer_readout_match.py','scripts/audit_observer_readout_match.py',str(CONFIG.relative_to(ROOT)),
           'docs/literature/observer_identity_20261019.json','docs/EXPERIMENT_RULES.md']
    parents=[dino/p for p in ['metadata.json','audit.json','tasks.json','results.json','full_tasks.jsonl']]
    parents += [qwen/p for p in ['metadata.json','audit.json','tasks.json','summary.json','feature_records.json']]
    for t in tasks:
        tid=t['task_id'];parents += [Path(t['cached']['output']),dino/'full_outputs'/f'{tid}.npz',dino/f'{tid}_scores.npz',qwen/'features'/f'{tid}.npz',qwen/'scores'/f'{tid}.npz']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_observer_readout_match');run.mkdir()
    for path in paths:shutil.copy2(ROOT/path,run/Path(path).name)
    write(run/'tasks.json',tasks)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    qm=read(qwen/'metadata.json');dm=read(dino/'metadata.json')
    write(run/'metadata.json',dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in paths},parent_hashes={str(p):sha(p) for p in parents},
          tasks_sha256=sha(run/'tasks.json'),source_provenance=qm['source_provenance'],imported_source_sha256=qm['imported_source_sha256'],
          Qwen_model_manifest_sha256=qm['model_manifest_sha256'],DINO_model_sha256=dm['config']['weights_sha256'],
          git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,
          prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-start,stages={},failures=[],GPU_seconds=0,new_neural_fits=0))
    signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)

def load_task(task,cfg):
    dino,qwen=ROOT/cfg['dino_run'],ROOT/cfg['qwen_run'];tid=task['task_id']
    with np.load(task['cached']['output']) as z:banks={'A':z['adapted_F'].copy(),'F0':z['frozen_F'].copy()};native=z['native_logits'].copy()
    with np.load(dino/'full_outputs'/f'{tid}.npz') as z:banks.update(DINO_avg=z['dino_avg'].copy(),DINO_CLS=z['dino'].copy())
    with np.load(qwen/'features'/f'{tid}.npz') as z:banks['V']=z['V'].copy()
    with np.load(dino/f'{tid}_scores.npz') as z:old=z['joint_DINO'].copy()
    return banks,native,old

def execute(run):
    start=time.monotonic();m=read(run/'metadata.json');assert m['status']=='registered';cfg=m['config'];limit(cfg['budget']['CPU_diagnosis_max_seconds'])
    stage=dict(status='running',command=[sys.executable,*sys.argv]);m['stages']['diagnosis']=stage;write(run/'metadata.json',m)
    try:
        for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
        for p,h in m['parent_hashes'].items():assert sha(p)==h
        write(run/'smoke.json',smoke());tasks=read(run/'tasks.json');rows=[];records=[];(run/'outputs').mkdir();truth=np.repeat(np.arange(5),15);maximum=0.
        for task in tasks:
            tid=task['task_id'];s=evaluate(*load_task(task,cfg))
            with np.load(ROOT/cfg['qwen_run']/'scores'/f'{tid}.npz') as old:
                for key,reference in [('J_V','J_V_ridge'),('J_F0','J_F0_ridge'),('V_ridge','V_ridge')]:
                    err=float(np.max(abs(s[key][25:]-old[reference])));maximum=max(maximum,err);assert err<1e-9
            pred={k:v[25:].argmax(1) for k,v in s.items()};native=pred['native'];qpred=pred['J_V'];dpred=pred['J_DINO_avg'];correct=native==truth
            cross=dict(DINO_corrects=int(np.sum(~correct&(dpred==truth))),DINO_breaks=int(np.sum(correct&(dpred!=truth))),
                       Qwen_corrects=int(np.sum(~correct&(qpred==truth))),Qwen_breaks=int(np.sum(correct&(qpred!=truth))),
                       both_correct_same_native_error=int(np.sum(~correct&(dpred==truth)&(qpred==truth))),
                       DINO_only_correction=int(np.sum(~correct&(dpred==truth)&(qpred!=truth))),Qwen_only_correction=int(np.sum(~correct&(dpred!=truth)&(qpred==truth))))
            path=run/'outputs'/f'{tid}.npz';np.savez_compressed(path,**s);records.append(dict(task_id=tid,path=str(path.relative_to(run)),sha256=sha(path)))
            rows.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],counts={k:int(np.sum(p==truth)) for k,p in pred.items()},predictions={k:p.tolist() for k,p in pred.items()},corrections=cross))
        summary=summarize(rows,cfg);summary.update(status='pending_independent_audit',config=cfg,episodes=rows,archived_max_error=maximum,run=str(run.relative_to(ROOT)),GPU_seconds=0,new_neural_fits=0)
        write(run/'summary.json',summary);write(run/'records.json',records);stage.update(status='completed',elapsed_seconds=time.monotonic()-start);m['status']='completed_pending_audit';write(run/'metadata.json',m)
        print(json.dumps({k:v for k,v in summary.items() if k not in ['config','episodes']},ensure_ascii=False),flush=True)
    except BaseException as error:
        stage.update(status='failed',elapsed_seconds=time.monotonic()-start);m['status']='technical_failure';m['failures'].append(dict(type=type(error).__name__,message=str(error)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',type=Path);args=parser.parse_args()
    prepare() if args.prepare else execute(args.run.resolve())
