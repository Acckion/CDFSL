"""Independent eigensystem/PRESS and classification audit of teacher sets."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import json
import shutil
import signal
import sys
import time
import numpy as np
from teacher_head_transport import ROOT,read,write,sha,data


def alternate(gram):
    n=26;hcenter=np.eye(n)-np.ones((n,n))/n;centered=hcenter@gram@hcenter;scale=np.trace(centered)/n
    e,u=np.linalg.eigh(centered/scale);hat=(u*(e/(e+.8))[None])@u.T;diag=np.diag(hat);den=1-diag
    counts=[];raw=[]
    for c in range(5):
        y=np.eye(5)[np.r_[np.arange(25)//5,c]]-.2
        pred=(hat@y-diag[:,None]*y)/den[:,None]+.2;z=4*pred
        prob=np.exp(z-np.logaddexp.reduce(z,axis=1,keepdims=True));indices=np.r_[np.arange(c*5,c*5+5),25]
        s=1-prob[indices,c];counts.append(1+int(np.count_nonzero(s[:5]>=s[-1]-1e-12)));raw.append(prob[-1])
    np.testing.assert_allclose(raw,np.broadcast_to(raw[0],(5,5)),atol=3e-13,rtol=0)
    return np.array(counts),raw[0]


def main(run):
    start=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU audit60s')));signal.setitimer(signal.ITIMER_REAL,60)
    reg=read(run/'registration.json');assert reg['status']=='completed_pending_independent_audit'
    for f,h in reg['source_sha256'].items():assert sha(ROOT/f)==sha(run/'source'/f)==h
    for f,h in reg['input_sha256'].items():assert sha(f)==h
    result=read(run/'result.json');assert sha(run/'result.json')==reg['result_sha256']
    freeze=read(run/'predictions_frozen_before_accuracy.json');assert sha(run/'predictions.npz')==freeze['prediction_sha256']
    arrays=data(run/'predictions.npz');tasks=read(run/'tasks.json');cfg=reg['config'];teacher=ROOT/cfg['teacher_cache'];inputs={r['task_id']:r for r in read(teacher/'inputs.json')};parent=data(ROOT/cfg['parent']/'predictions.npz')
    rows={r['task_id']:r for r in result['episodes']};prediction_rows=0;max_error=0.;summary={};by_size={};truepos=0
    write(run/'conditional_safety_accounting_registration.json',dict(status='post_primary_outcome_descriptive',UTC=datetime.now(timezone.utc).isoformat(),
        purpose='Report teacher/native/set correctness and flip costs by prespecified set size and dataset;no gate/model selection or fresh confirmation.'))
    for task in tasks:
        tid=task['task_id'];f=data(teacher/inputs[tid]['head_path'])['V'].astype(float);f/=np.linalg.norm(f,axis=1,keepdims=True);gram=f@f.T
        labels={};order=[]
        for field in ['support','query']:
            for c,ids in enumerate(task['assignments'][field]):
                for i in ids:key=task['disk']+':'+str(i);order.append(key);labels[key]=c
        assert order==task['image_keys'];truth=np.array([labels[k] for k in order[25:]])
        mask=arrays[tid+'__sets'];native=parent[tid+'__native'][25:];pred=arrays[tid+'__predictions'];raw=arrays[tid+'__raw_probabilities'];cnt=arrays[tid+'__pvalue_counts'];sizes=mask.sum(1)
        for j,i in enumerate(range(25,100)):
            selected=np.r_[np.arange(25),i];cc,pp=alternate(gram[np.ix_(selected,selected)])
            np.testing.assert_array_equal(cc,cnt[j]);err=float(abs(pp-raw[j]).max());assert err<3e-13;max_error=max(max_error,err)
            np.testing.assert_array_equal(cc>1,mask[j]);k=int(sizes[j]);top=np.zeros(5,bool);top[np.argsort(-pp,kind='stable')[:k]]=True
            def decision(m):return int(np.argmax(np.where(m,native[j],-np.inf))) if m.any() else int(native[j].argmax())
            original=int(native[j].argmax());expected=[original,decision(mask[j]),decision(top),int(np.flatnonzero(mask[j])[0]) if k==1 else original,int(pp.argmax()),int(parent[tid+'__teacher'][i].argmax())]
            np.testing.assert_array_equal(pred[j],expected);prediction_rows+=1
        row=rows[tid];nc=pred[:,0]==truth
        for col,name in enumerate(result['methods']):
            ok=pred[:,col]==truth;d={'correct':int(ok.sum()),'n':75,'rescues':int((ok&~nc).sum()),'breaks':int((~ok&nc).sum())};assert row['methods'][name]==d
        truepos+=int(mask[np.arange(75),truth].sum())
        if task['episode_id'] in cfg['primary_episode_ids']:
            for k in range(6):
                which=sizes==k;entry=by_size.setdefault(str(k),dict(n=0,native_correct=0,teacher_raw_correct=0,set_contains_truth=0,partial_rescues=0,partial_breaks=0,overrides=0,raw_top1_matches_singleton=0))
                values={'n':int(which.sum()),'native_correct':int((which&nc).sum()),'teacher_raw_correct':int((which&(pred[:,4]==truth)).sum()),'set_contains_truth':int((which&mask[np.arange(75),truth]).sum()),
                    'partial_rescues':int((which&~nc&(pred[:,1]==truth)).sum()),'partial_breaks':int((which&nc&(pred[:,1]!=truth)).sum()),'overrides':int((which&(pred[:,1]!=pred[:,0])).sum()),
                    'raw_top1_matches_singleton':int((which&(pred[:,4]==pred[:,3])).sum()) if k==1 else 0}
                for key,value in values.items():entry[key]+=value
            summary[tid]={'dataset':task['dataset'],'episode_id':task['episode_id'],'scores':{name:row['methods'][name]['correct']/75 for name in result['methods']}}
    assert prediction_rows==4800 and len(summary)==60
    for name,agg in result['primary'].items():
        chosen=[rows[t['task_id']] for t in tasks if t['episode_id'] in cfg['primary_episode_ids']]
        assert all(agg[k]==sum(r['methods'][name][k] for r in chosen) for k in ['correct','n','rescues','breaks'])
    rng=np.random.default_rng(20261022);idx=rng.integers(0,15,(8000,4,15));bootchecks={}
    for control in ['native','same_size_topk','singleton_only']:
        dd=np.array([[summary[t['task_id']]['scores']['partial_set']-summary[t['task_id']]['scores'][control] for t in tasks if t['dataset']==d and t['episode_id'] in cfg['primary_episode_ids']] for d in cfg['datasets']])
        sample=np.take_along_axis(np.broadcast_to(dd,(8000,4,15)),idx,axis=2).mean((1,2))*100;tail=.05/6;ci=np.quantile(sample,[tail,1-tail])
        np.testing.assert_allclose(ci,result['contrasts'][control]['development_CI98_333_pp'],atol=1e-12,rtol=0);bootchecks[control]=ci.tolist()
    assert sum(v['n'] for v in by_size.values())==4500
    assert sum(v['set_contains_truth'] for v in by_size.values())==result['sets']['true_class_retained']
    assert sum(v['partial_rescues'] for k,v in by_size.items() if int(k)>1)==result['sets']['multi_set_rescues']
    assert sum(v['partial_breaks'] for k,v in by_size.items() if int(k)>1)==result['sets']['multi_set_breaks']
    accounting=dict(status='post_outcome_descriptive',by_set_size=by_size,
        warning='Teacher set size,raw teacher prediction and singleton set label are distinct;this is not an AdaConG reproduction or a direct failure claim about its different calibration/weighting setup.')
    write(run/'conditional_safety_accounting.json',accounting)
    src='scripts/audit_teacher_partial_exclusion.py';dst=run/'source'/src;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/src,dst)
    audit=dict(status='passed',CPU_seconds=time.monotonic()-start,GPU_seconds=0,independent_eigendecomposition_PRESS_rows=prediction_rows,max_probability_error=max_error,
        all_manifest_labels_verified=True,all_predictions_and_flip_counts_recomputed=True,three_family_adjusted_bootstraps_verified=bootchecks,
        source_sha256={src:sha(dst)},accounting_sha256=sha(run/'conditional_safety_accounting.json'),command=[sys.executable,*sys.argv])
    write(run/'audit.json',audit);shutil.copy2(run/'result.json',run/'result_before_audit.json');shutil.copy2(run/'registration.json',run/'registration_before_audit.json')
    result.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'result.json',result);reg.update(status='completed_audited',audit_sha256=sha(run/'audit.json'),result_sha256=sha(run/'result.json'));write(run/'registration.json',reg)
    print(json.dumps(dict(audit=audit,conditional_accounting=accounting)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();main(a.run.resolve())
