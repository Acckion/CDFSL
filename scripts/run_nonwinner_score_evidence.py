"""Cache-only exact interventions on nonwinner score identities."""
import argparse
from datetime import datetime,timezone
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from run_observer_readout_match import unit

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/nonwinner_score_evidence.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def timer(cap):
    def timeout(*_):raise TimeoutError(f'Preregistered CPU cap{cap}s')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,cap)

def variants(score,k):
    order=np.argsort(-score,kind='stable');n=24 if k==1 else 6
    tie=bool(score[order[k-1]]==score[order[k]])
    if tie:return np.repeat(score[None],n,0),True
    tail=np.array([i for i in range(5) if i not in order[:k]])
    perms=np.array(list(itertools.permutations(range(len(tail)))))
    out=np.repeat(score[None],n,0);out[:,tail]=score[tail][perms]
    return out,False

def rerank(score,reference):
    order=np.argsort(-score,kind='stable')
    if score[order[0]]==score[order[1]]:return score.copy(),True
    tail=np.array([i for i in range(5) if i!=order[0]])
    destination=tail[np.argsort(-reference[tail],kind='stable')]
    out=score.copy();out[destination]=np.sort(score[tail])[::-1]
    return out,False

def smoke():
    aux=unit(np.array([[.8,.6,.2,-.5,-1.1]]))[0];base=unit(np.array([[0,.8,.7,.6,0]]))[0]
    v,_=variants(aux,1);assert len(v)==24 and np.unique((base+v).argmax(1)).size>1
    assert all(x.argmax()==aux.argmax() for x in v)
    np.testing.assert_array_equal(np.sort(v,axis=1),np.repeat(np.sort(aux)[None],24,0))
    cls=np.array([3,0,4,1,2]);v2,_=variants(aux[cls],1)
    a=np.bincount((base+v).argmax(1),minlength=5);b=np.bincount(cls[(base[cls]+v2).argmax(1)],minlength=5)
    np.testing.assert_array_equal(a,b)
    tied=np.array([1,1,0,-1,-2.]);vv,tie=variants(tied,1);assert tie and np.all(vv==tied)
    vv,tie=variants(np.array([2,1,1,0,-2.]),2);assert tie and len(vv)==6
    return dict(status='passed',same_top1_different_fusion=True,class_relabel_equivariance=True,tie_boundary_identity=True)

def prepare():
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_max_seconds']);checks=smoke()
    source=ROOT/cfg['source_run'];m=read(source/'metadata.json');assert m['status']=='completed_audited' and read(source/'audit.json')['status']=='passed'
    tasks=read(source/'tasks.json');assert len(tasks)==80
    for d in cfg['datasets']:assert sorted(t['episode_id'] for t in tasks if t['dataset']==d)==list(range(20))
    parents=[source/f for f in ['metadata.json','audit.json','tasks.json','images.json','summary.json','score_records.json']]
    records={r['task_id']:r for r in read(source/'score_records.json')}
    for task in tasks:
        p=source/'scores'/f"{task['task_id']}.npz";assert sha(p)==records[task['task_id']]['sha256']
        assert sha(task['cached']['output'])==task['cached']['output_sha256'];parents += [p,Path(task['cached']['output'])]
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    paths=['scripts/run_nonwinner_score_evidence.py','scripts/audit_nonwinner_score_evidence.py','scripts/run_observer_readout_match.py',str(CONFIG.relative_to(ROOT)),
           'docs/literature/nonwinner_score_evidence_20261020.json','docs/EXPERIMENT_RULES.md']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_nonwinner_score_evidence');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'smoke.json',checks)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'metadata.json',dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in paths},parent_hashes={str(p):sha(p) for p in parents},tasks_sha256=sha(run/'tasks.json'),
          source_provenance=m['source_provenance'],imported_source_sha256=m['imported_source_sha256'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
          python=sys.version,numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-start,stages={},failures=[]))
    signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)

def summary(rows,cfg):
    analysis=[r for r in rows if r['episode_id'] in cfg['analysis_episode_ids']];assert len(analysis)==72
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,18,(4000,4,18))
    def stat(fn):
        a=np.array([[fn(r) for r in analysis if r['dataset']==d] for d in cfg['datasets']],np.int64)
        boot=np.stack([a[i][draws[:,i]].sum(1) for i in range(4)],1).sum(1)*100/(5400*24)
        return dict(mean_pp=float(a.sum()*100/(5400*24)),CI95_pp=np.quantile(boot,[.025,.975]).tolist(),by_dataset_pp={d:float(a[i].sum()*100/(1350*24)) for i,d in enumerate(cfg['datasets'])})
    accuracy={k:stat(lambda r:r['count24'][k]) for k in analysis[0]['count24']}
    delta={}
    for observer in ['Qwen','DINO']:
        for kind in ['PERM_TOP1','PERM_TOP2','F0_RANK']:
            delta[observer+'_REAL_minus_'+kind]=stat(lambda r:r['count24'][observer+'_REAL']-r['count24'][observer+'_'+kind])
        delta[observer+'_TOP2_minus_TOP1']=stat(lambda r:r['count24'][observer+'_PERM_TOP2']-r['count24'][observer+'_PERM_TOP1'])
    gates={}
    for kind in ['PERM_TOP1','F0_RANK']:
        value=delta['Qwen_REAL_minus_'+kind]
        gates[kind+'_gain']=value['mean_pp']+1e-10>=.5;gates[kind+'_CI']=value['CI95_pp'][0]>1e-10
        gates[kind+'_positive_domains']=sum(x>1e-10 for x in value['by_dataset_pp'].values())>=2
    return dict(accuracy=accuracy,deltas=delta,gates=gates,continue_gate_met=all(gates.values()))

def execute(run):
    m=read(run/'metadata.json');assert m['status']=='registered';cfg=m['config'];timer(cfg['budget']['CPU_diagnosis_max_seconds']);start=time.monotonic()
    m['stages']['diagnosis']=dict(status='running',command=[sys.executable,*sys.argv]);write(run/'metadata.json',m)
    try:
        for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
        for p,h in m['parent_hashes'].items():assert sha(p)==h
        source=ROOT/cfg['source_run'];rows=[];records=[];truth=np.repeat(np.arange(5),15);(run/'outputs').mkdir();maximum=0.;max_norm_error=0.;tie_counts={}
        for task in read(run/'tasks.json'):
            tid=task['task_id'];outputs={};counts={};ties={}
            with np.load(source/'scores'/f'{tid}.npz') as z:
                native=z['native'].copy();a=unit(native)[25:];reference=z['F0_ridge'][25:].copy()
                teacher={k:unit(z[v])[25:] for k,v in [('Qwen','V_ridge'),('DINO','DINO_avg_ridge')]}
                originals={'Qwen':z['J_V'][25:].copy(),'DINO':z['J_DINO_avg'][25:].copy()}
            with np.load(task['cached']['output']) as z:np.testing.assert_array_equal(native,z['native_logits'])
            outputs['native']=native[25:].argmax(1).astype(np.uint8);counts['native']=int(sum(outputs['native']==truth))*24
            for observer,t in teacher.items():
                real=.5*(a+t);err=float(np.max(abs(real-originals[observer])));maximum=max(maximum,err);assert err<=1e-12
                np.testing.assert_array_equal(real.argmax(1),originals[observer].argmax(1))
                outputs[observer+'_REAL']=originals[observer].argmax(1).astype(np.uint8)
                outputs[observer+'_AUX']=t.argmax(1).astype(np.uint8)
                counts[observer+'_REAL']=int(sum(outputs[observer+'_REAL']==truth))*24;counts[observer+'_AUX']=int(sum(outputs[observer+'_AUX']==truth))*24
                p1=[];p2=[];pf=[];ties[observer]={k:0 for k in ['PERM_TOP1','PERM_TOP2','F0_RANK']}
                for i in range(75):
                    one,tie1=variants(t[i],1);two,tie2=variants(t[i],2);rr,tief=rerank(t[i],reference[i]);rr=rr[None]
                    for kind,v,tie in [('PERM_TOP1',one,tie1),('PERM_TOP2',two,tie2),('F0_RANK',rr,tief)]:
                        np.testing.assert_array_equal(np.sort(v,axis=1),np.repeat(np.sort(t[i])[None],len(v),0))
                        assert np.all(v.argmax(1)==t[i].argmax())
                        max_norm_error=max(max_norm_error,float(np.max(abs(np.linalg.norm(v,axis=1)-np.linalg.norm(t[i])))))
                        ties[observer][kind]+=int(tie)
                    p1.append((.5*(a[i]+one)).argmax(1));p2.append((.5*(a[i]+two)).argmax(1));pf.append((.5*(a[i]+rr)).argmax(1)[0])
                outputs[observer+'_PERM_TOP1']=np.stack(p1,axis=1).astype(np.uint8)
                outputs[observer+'_PERM_TOP2']=np.stack(p2,axis=1).astype(np.uint8)
                outputs[observer+'_F0_RANK']=np.array(pf,np.uint8)
                counts[observer+'_PERM_TOP1']=int(np.sum(outputs[observer+'_PERM_TOP1']==truth))
                counts[observer+'_PERM_TOP2']=int(np.sum(outputs[observer+'_PERM_TOP2']==truth))*4
                counts[observer+'_F0_RANK']=int(np.sum(outputs[observer+'_F0_RANK']==truth))*24
            row=dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],count24=counts,ties=ties);rows.append(row)
            path=run/'outputs'/f'{tid}.npz';np.savez_compressed(path,**outputs);records.append(dict(task_id=tid,path=str(path.relative_to(run)),sha256=sha(path)))
        assert max_norm_error<1e-12
        result=summary(rows,cfg);result.update(status='pending_independent_audit',run=str(run.relative_to(ROOT)),config=cfg,episodes=rows,archived_score_max_error=maximum,invariant_norm_max_error=max_norm_error,invariant_failures=0)
        write(run/'summary.json',result);write(run/'records.json',records)
        m['status']='completed_pending_audit';m['stages']['diagnosis'].update(status='completed',elapsed_seconds=time.monotonic()-start);write(run/'metadata.json',m)
        print(json.dumps({k:v for k,v in result.items() if k not in ['config','episodes']}),flush=True)
    except BaseException as error:
        m['status']='technical_failure';m['stages']['diagnosis'].update(status='failed',elapsed_seconds=time.monotonic()-start);m['failures'].append(dict(type=type(error).__name__,message=str(error)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    prepare() if a.prepare else execute(a.run.resolve())
