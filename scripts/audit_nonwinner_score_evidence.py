"""Independent scalar enumeration audit for unchanged-top1 score interventions."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def normalized(x):
    x=np.asarray(x,np.float64);x=x-x.mean(1,keepdims=True);return x/np.sqrt((x*x).sum(1,keepdims=True))
def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,(int,float)) and not isinstance(a,bool):np.testing.assert_allclose(a,b,atol=1e-9,rtol=0)
    else:assert a==b

def audit(run):
    started=time.monotonic();root=Path(__file__).resolve().parents[1];m=read(run/'metadata.json');cfg=m['config']
    assert m['status']=='completed_pending_audit'
    def timeout(*_):raise TimeoutError('Independent CPU audit cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_max_seconds'])
    for p,h in m['source_hashes'].items():assert sha(root/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(root/'clip_baseline'/p)==h
    assert sha(run/'tasks.json')==m['tasks_sha256'] and read(run/'smoke.json')['status']=='passed'
    source=root/cfg['source_run'];parent={t['task_id']:t for t in read(source/'tasks.json')};tasks=read(run/'tasks.json');assert len(tasks)==80
    result=read(run/'summary.json');records=read(run/'records.json');rows=[];max_entropy_error=0.;counterfactuals=0;truth=np.repeat(np.arange(5),15)
    for task,record,oldrow in zip(tasks,records,result['episodes']):
        tid=task['task_id'];assert task==parent[tid] and record['task_id']==oldrow['task_id']==tid
        assert sha(run/record['path'])==record['sha256']
        expected=[f"{task['disk']}:{i}" for split in ['support','query'] for group in task['assignments'][split] for i in group]
        assert expected==task['image_keys'] and len(set(expected))==100
        with np.load(source/'scores'/f'{tid}.npz') as z:
            nraw=z['native'];a=normalized(nraw)[25:];f0=z['F0_ridge'][25:]
            banks={'Qwen':normalized(z['V_ridge'])[25:],'DINO':normalized(z['DINO_avg_ridge'])[25:]}
            real={'Qwen':z['J_V'][25:].copy(),'DINO':z['J_DINO_avg'][25:].copy()}
        with np.load(task['cached']['output']) as z:np.testing.assert_array_equal(nraw,z['native_logits'])
        outputs={'native':nraw[25:].argmax(1).astype(np.uint8)};counts={'native':int(sum(outputs['native']==truth))*24};ties={}
        for observer,aux in banks.items():
            np.testing.assert_allclose(.5*(a+aux),real[observer],atol=1e-12,rtol=0)
            outputs[observer+'_REAL']=real[observer].argmax(1).astype(np.uint8);outputs[observer+'_AUX']=aux.argmax(1).astype(np.uint8)
            counts[observer+'_REAL']=int(sum(outputs[observer+'_REAL']==truth))*24;counts[observer+'_AUX']=int(sum(outputs[observer+'_AUX']==truth))*24
            pred1=[];pred2=[];predf=[];ties[observer]={'PERM_TOP1':0,'PERM_TOP2':0,'F0_RANK':0}
            for qi in range(75):
                s=aux[qi];order=sorted(range(5),key=lambda k:(-s[k],k));variants={}
                for top in [1,2]:
                    keep=order[:top];rest=[k for k in range(5) if k not in keep];tie=s[order[top-1]]==s[order[top]]
                    copies=[]
                    for permutation in itertools.permutations(rest):
                        v=s.copy()
                        if not tie:
                            for dest,origin in zip(rest,permutation):v[dest]=s[origin]
                        copies.append(v)
                    kind=f'PERM_TOP{top}';variants[kind]=copies;ties[observer][kind]+=int(tie)
                rem=[k for k in range(5) if k!=order[0]];r=s.copy();tie=s[order[0]]==s[order[1]]
                if not tie:
                    dest=sorted(rem,key=lambda k:(-f0[qi,k],k));vals=sorted((s[k] for k in rem),reverse=True)
                    for k,v in zip(dest,vals):r[k]=v
                ties[observer]['F0_RANK']+=int(tie);variants['F0_RANK']=[r]
                for kind,copies in variants.items():
                    for v in copies:
                        assert np.array_equal(np.sort(v),np.sort(s)) and int(v.argmax())==int(s.argmax())
                        if kind=='PERM_TOP2':assert np.array_equal(v[order[:2]],s[order[:2]])
                        p=np.exp(v-v.max());p/=p.sum();q=np.exp(s-s.max());q/=q.sum()
                        max_entropy_error=max(max_entropy_error,float(abs(np.sum(p*np.log(p))-np.sum(q*np.log(q)))))
                        counterfactuals+=1
                pred1.append([int((a[qi]+v).argmax()) for v in variants['PERM_TOP1']])
                pred2.append([int((a[qi]+v).argmax()) for v in variants['PERM_TOP2']])
                predf.append(int((a[qi]+r).argmax()))
            outputs[observer+'_PERM_TOP1']=np.array(pred1,np.uint8).T;outputs[observer+'_PERM_TOP2']=np.array(pred2,np.uint8).T;outputs[observer+'_F0_RANK']=np.array(predf,np.uint8)
            counts[observer+'_PERM_TOP1']=int(np.sum(outputs[observer+'_PERM_TOP1']==truth));counts[observer+'_PERM_TOP2']=int(np.sum(outputs[observer+'_PERM_TOP2']==truth))*4
            counts[observer+'_F0_RANK']=int(np.sum(outputs[observer+'_F0_RANK']==truth))*24
        with np.load(run/record['path']) as z:
            assert set(z.files)==set(outputs)
            for k,v in outputs.items():np.testing.assert_array_equal(v,z[k])
        row=dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],count24=counts,ties=ties);compare(row,oldrow);rows.append(row)
    assert counterfactuals==372000 and max_entropy_error<=1e-12
    chosen=[r for r in rows if r['episode_id'] in cfg['analysis_episode_ids']];assert len(chosen)==72
    for d in cfg['datasets']:assert len([r for r in chosen if r['dataset']==d])==18
    draws=np.random.default_rng(83621).integers(0,18,(4000,4,18))
    def stats(fn):
        data=np.array([[fn(r) for r in chosen if r['dataset']==d] for d in cfg['datasets']],np.int64)
        boots=np.stack([data[i][draws[:,i]].mean(1) for i in range(4)],1).mean(1)*100/(75*24)
        return dict(mean_pp=float(data.mean()*100/(75*24)),CI95_pp=np.quantile(boots,[.025,.975]).tolist(),by_dataset_pp={d:float(data[i].mean()*100/(75*24)) for i,d in enumerate(cfg['datasets'])})
    acc={k:stats(lambda r:r['count24'][k]) for k in chosen[0]['count24']};delta={}
    for observer in ['Qwen','DINO']:
        for kind in ['PERM_TOP1','PERM_TOP2','F0_RANK']:
            delta[observer+'_REAL_minus_'+kind]=stats(lambda r:r['count24'][observer+'_REAL']-r['count24'][observer+'_'+kind])
        delta[observer+'_TOP2_minus_TOP1']=stats(lambda r:r['count24'][observer+'_PERM_TOP2']-r['count24'][observer+'_PERM_TOP1'])
    gates={}
    for kind in ['PERM_TOP1','F0_RANK']:
        v=delta['Qwen_REAL_minus_'+kind];gates[kind+'_gain']=v['mean_pp']+1e-10>=.5;gates[kind+'_CI']=v['CI95_pp'][0]>1e-10;gates[kind+'_positive_domains']=sum(x>1e-10 for x in v['by_dataset_pp'].values())>=2
    compare(acc,result['accuracy']);compare(delta,result['deltas']);compare(gates,result['gates']);assert all(gates.values())==result['continue_gate_met']
    elapsed=time.monotonic()-started;cpu=m['CPU_prepare_seconds']+m['stages']['diagnosis']['elapsed_seconds']+elapsed;assert cpu<=240
    report=dict(status='passed',tasks=80,primary_tasks=72,counterfactual_vectors=counterfactuals,sorted_score_and_top1_invariant_failures=0,full_confusion_invariance=True,max_entropy_error=max_entropy_error,
                independent_prediction_and_statistics_replay=True,CPU_audit_seconds=elapsed,CPU_total_seconds=cpu,GPU_seconds=0,auditor_sha256=sha(Path(__file__)),command=[sys.executable,*sys.argv])
    write(run/'audit.json',report);m['status']='completed_audited';m['audit']=report;write(run/'metadata.json',m);result['status']='completed_audited';result['audit']=report;write(run/'summary.json',result)
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);audit(p.parse_args().run.resolve())
