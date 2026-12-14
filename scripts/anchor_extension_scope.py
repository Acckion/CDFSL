"""Support-only comparison of two declared endpoint extensions."""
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

CONFIG=ROOT/'experiments/configs/anchor_extension_scope.json'


def softmax(z):
    z=np.asarray(z,float);p=np.exp(z-z.max(-1,keepdims=True));return p/p.sum(-1,keepdims=True)


def prepare():
    started=time.monotonic();timer(30);cfg=read(CONFIG);assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    source=ROOT/cfg['source_run'];m=read(source/'metadata.json');assert m['status']=='completed_audited' and read(source/'audit.json')['status']=='passed'
    parent=ROOT/m['config']['source_run'];pr=read(parent/'metadata.json');assert pr['status']=='completed_audited'
    inputs={r['task_id']:r for r in read(source/'inputs.json')}
    new={(r['task_id'],r['condition']):r for r in (json.loads(s) for s in (source/'full_conditions.jsonl').read_text().splitlines())}
    old={(r['task_id'],r['condition']):r for r in read(parent/'outputs.json')}
    tasks=[]
    for task in read(source/'tasks.json'):
        tid=task['task_id'];t=dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],class_names=task['class_names'],support_image_keys=task['image_keys'][:25])
        teacher=parent/inputs[tid]['teacher_path'];assert sha(teacher)==inputs[tid]['teacher_sha256'];t['teacher']=dict(path=str(teacher),sha256=sha(teacher))
        t['models']={}
        for c in ['native','RAW_full','response','response_shuffled','invariance']:
            r=new[tid,c] if c in ['response','response_shuffled','invariance'] else old[tid,c]
            p=source/r['output'] if c in ['response','response_shuffled','invariance'] else parent/r['path'];h=r['output_sha256'] if c in ['response','response_shuffled','invariance'] else r['sha256'];assert sha(p)==h
            t['models'][c]=dict(path=str(p),sha256=h)
        tasks.append(t)
    toyq=np.array([[.7,.1,.1,.05,.05]]);toyv=np.array([[[.01,.79,.1,.05,.05]]]);y=np.array([0]);anchor=.5*np.eye(5)[y]+.5*toyq
    p=.5*np.eye(5)[y,None]+.5*toyv;other=softmax(np.log(anchor[:,None])+np.log(toyv)-np.log(toyq[:,None]));assert p.argmax(-1).item()==0 and other.argmax(-1).item()==1
    np.testing.assert_allclose(softmax(np.log(anchor)+np.log(toyq)-np.log(toyq)),anchor,atol=1e-15,rtol=0)
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_anchor_extension_scope');run.mkdir()
    sources=['scripts/anchor_extension_scope.py','scripts/audit_anchor_extension_scope.py',str(CONFIG.relative_to(ROOT)),'docs/literature/anchor_extension_20261021.json','docs/EXPERIMENT_RULES.md']
    for p in sources:
        d=run/'source'/p;d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,d)
    write(run/'tasks.json',tasks)
    meta=dict(status='registered',config=cfg,registered_UTC=datetime.now(timezone.utc).isoformat(),source_hashes={p:sha(ROOT/p) for p in sources},parent_hashes={str(source/f):sha(source/f) for f in ['metadata.json','audit.json']},tasks_sha256=sha(run/'tasks.json'),source_code_commit=m['git_commit'],source_provenance=m['source_provenance'],python=sys.version,numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-started,GPU_seconds=0,smoke='Both extensions preserve the original point;strongerasure toy gives differentclass;fixedmass target always retainslabel.')
    write(run/'metadata.json',meta);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(dict(run=str(run.relative_to(ROOT)),status=meta['status'])),flush=True)


def check(run,m):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/'source'/p)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    assert sha(run/'tasks.json')==m['tasks_sha256']


def summarize(arrays,mask):
    n=int(mask.sum());labels=arrays['labels'][:,None];ii=np.arange(25)[:,None];vv=np.arange(2)[None,:]
    p=arrays['probability'];l=arrays['log_score'];q=arrays['teacher_changed'];q0=arrays['teacher_original'];gold=p[ii,vv,labels];lgold=l[ii,vv,labels];qgold=q[ii,vv,labels]
    original_margin=arrays['teacher_margin_original'][:,None];changed_margin=arrays['teacher_margin_changed']
    if n==0:return dict(n=0)
    return dict(n=n,probability_extension_label_changes=int(((p.argmax(-1)!=labels)&mask).sum()),log_score_extension_label_changes=int(((l.argmax(-1)!=labels)&mask).sum()),
        probability_extension_below_half=int(((gold<.5-1e-12)&mask).sum()),log_score_extension_below_half=int(((lgold<.5-1e-12)&mask).sum()),
        teacher_changed_label_mismatches=int(((q.argmax(-1)!=labels)&mask).sum()),teacher_positive_gold_margin_drop=int(((original_margin-changed_margin>1e-10)&mask).sum()),
        mean_probability_gold=float(gold[mask].mean()),mean_log_score_gold=float(lgold[mask].mean()),
        mean_total_variation=float((.5*np.abs(p-l).sum(-1))[mask].mean()),
        mean_teacher_gold_probability_drop=float((q0[np.arange(25),arrays['labels']][:,None]-qgold)[mask].mean()),
        mean_teacher_gold_logmargin_drop=float((original_margin-changed_margin)[mask].mean()))


def analyze(run):
    start=time.monotonic();timer(30);m=read(run/'metadata.json');assert m['status']=='registered';check(run,m);episodes=[];outputs=[];(run/'outputs').mkdir()
    for t in read(run/'tasks.json'):
        assert sha(t['teacher']['path'])==t['teacher']['sha256'];i=np.arange(25);labels=i//5
        with np.load(t['teacher']['path']) as z:z0=z['original'][i%5,i].copy();zv=z['changed'][i%5,i].copy()
        q0=softmax(z0);qv=softmax(zv);anchor=.5*np.eye(5)[labels]+.5*q0;probability=anchor[:,None]+.5*(qv-q0[:,None]);logscore=softmax(np.log(anchor[:,None])+np.log(qv)-np.log(q0[:,None]))
        np.testing.assert_allclose(probability,.5*np.eye(5)[labels,None]+.5*qv,atol=1e-15,rtol=0);np.testing.assert_array_equal(probability.argmax(-1),np.repeat(labels[:,None],2,axis=1))
        other0=z0.copy();other0[i,labels]=-np.inf;otherv=zv.copy();otherv[i[:,None],np.arange(2)[None,:],labels[:,None]]=-np.inf
        arrays=dict(labels=labels,teacher_original=q0,teacher_changed=qv,anchor=anchor,probability=probability,log_score=logscore,
            teacher_margin_original=z0[i,labels]-other0.max(-1),teacher_margin_changed=zv[i[:,None],np.arange(2)[None,:],labels[:,None]]-otherv.max(-1))
        masks={'all':np.ones((25,2),bool),'teacher_original_correct':np.repeat((q0.argmax(1)==labels)[:,None],2,axis=1)}
        stats={name:summarize(arrays,mask) for name,mask in masks.items()}
        views={view:{name:summarize(arrays,mask&(np.arange(2)[None,:]==v)) for name,mask in masks.items()} for v,view in enumerate(['high','low'])}
        actual={}
        for c,r in t['models'].items():
            assert sha(r['path'])==r['sha256']
            with np.load(r['path']) as z:p0=softmax(z['original'][:25]);pv=softmax(z['changed'][:25])
            arrays[c+'__original']=p0;arrays[c+'__changed']=pv;py=pv[i[:,None],np.arange(2)[None,:],labels[:,None]]
            actual[c]=dict(original_correct=int((p0.argmax(1)==labels).sum()),changed_label_mismatches=int((pv.argmax(-1)!=labels[:,None]).sum()),changed_below_half=int((py<.5-1e-12).sum()),mean_changed_label_probability=float(py.mean()))
        path=run/'outputs'/(t['task_id']+'.npz');np.savez_compressed(path,**arrays);outputs.append(dict(task_id=t['task_id'],path=str(path.relative_to(run)),sha256=sha(path)))
        episodes.append(dict(task_id=t['task_id'],dataset=t['dataset'],episode_id=t['episode_id'],strata=stats,views=views,actual=actual))
    counts=['n','probability_extension_label_changes','log_score_extension_label_changes','probability_extension_below_half','log_score_extension_below_half','teacher_changed_label_mismatches','teacher_positive_gold_margin_drop']
    totals={}
    for stratum in ['all','teacher_original_correct']:
        totals[stratum]={k:sum(e['strata'][stratum].get(k,0) for e in episodes) for k in counts}
        for k in ['mean_probability_gold','mean_log_score_gold','mean_total_variation','mean_teacher_gold_probability_drop','mean_teacher_gold_logmargin_drop']:
            domain=[]
            for d in m['config']['datasets']:
                rows=[e['strata'][stratum] for e in episodes if e['dataset']==d];n=sum(r['n'] for r in rows)
                if n:domain.append(sum(r.get(k,0)*r['n'] for r in rows)/n)
            totals[stratum][k]=float(np.mean(domain)) if domain else None
    s=dict(status='completed_pending_audit',episodes=episodes,totals=totals,scope=m['config']['data_role'],analytic_alternative_not_a_method=True,query_labels_used=False,training_changed=False)
    write(run/'outputs.json',outputs);write(run/'summary.json',s);m.update(status='completed_pending_audit',CPU_analysis_seconds=time.monotonic()-start,analysis_command=[sys.executable,*sys.argv],summary_sha256=sha(run/'summary.json'),outputs_sha256=sha(run/'outputs.json'));write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(dict(status=m['status'],totals=totals),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args();prepare() if a.prepare else analyze(a.run.resolve())
