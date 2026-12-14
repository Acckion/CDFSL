"""Independent CPU readout, metric, gate and provenance audit."""
import argparse
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np
import compare_adaptation as base

ROOT=base.ROOT
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['stages']['smoke']['status']==m['stages']['full']['status']=='completed'
    def timeout(*_):raise TimeoutError('CPU audit budget')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(cfg['budget']['CPU_summary_audit_seconds_max'])
    try:
        assert sum(s['seconds'] for s in m['stages'].values())<=cfg['budget']['GPU_total_seconds_max']
        for f,h in m['source_hashes'].items():assert base.sha256(ROOT/f)==h==base.sha256(run/Path(f).name)
        for f,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/f)==h
        for f,r in m['references'].items():assert base.sha256(run/'reference'/f)==r['sha256']
        assert base.sha256(ROOT/cfg['weights'])==cfg['weights_sha256'] and base.sha256(ROOT/cfg['original_weights'])==cfg['original_weights_sha256']
        assert base.sha256(run/'tasks.json')==m['tasks_sha256'] and base.sha256(run/'images.json')==m['images_sha256']
        for stage in ['smoke','full']:
            r=m['stages'][stage];assert r['observer_hashes_before']==r['observer_hashes_after'] and r['peak_GPU_reserved_bytes']<=5*1024**3
        tasks=read(run/'tasks.json');records=list(map(json.loads,(run/'full_tasks.jsonl').read_text().splitlines()));per=read(run/'per_episode.json');s=read(run/'summary.json');assert len(tasks)==len(records)==len(per)==80
        rows=[];maxerror=0.
        def ridge(z,regularizer=1):
            z=np.asarray(z,np.float64);mu=z[:25].mean(0);a=z[:25]-mu;b=z-mu;y=np.repeat(np.eye(5),5,axis=0);ym=y.mean(0);return b@a.T@np.linalg.solve(a@a.T+regularizer*np.eye(25),y-ym)+ym
        for t,r,p in zip(tasks,records,per):
            assert t['task_id']==r['task_id']==p['task_id'] and len(set(t['image_keys']))==100
            assert not r['checks']['query_labels_passed_to_observer']
            for k in ['features','scores']:assert base.sha256(r[k])==r[k+'_sha256']
            old=t['cached'];assert base.sha256(old['output'])==old['output_sha256']
            with np.load(r['features']) as ft,np.load(r['scores']) as actual,np.load(old['output']) as cache:
                for k in ft.files:assert np.isfinite(ft[k]).all();np.testing.assert_allclose(np.linalg.norm(ft[k],axis=1),1,atol=2e-6,rtol=0)
                d=dict(J=cache['adapted_F'],F0=cache['frozen_F'],Fine=ft['Fine'],OriginalPath=ft['OriginalPath']);d['J_copy']=np.concatenate([d['J'],d['J']],axis=1).astype(np.float64)/np.sqrt(2)
                for key,v in [('J_F0',d['F0']),('J_Fine',d['Fine']),('J_OriginalPath',d['OriginalPath']),('J_IQA',ft['IQA'])]:d[key]=np.concatenate([d['J'].astype(np.float64),v.astype(np.float64)],axis=1)/np.sqrt(2)
                for k,v in d.items():
                    expected=ridge(v);err=float(np.abs(expected-actual[k]).max());maxerror=max(err,maxerror);np.testing.assert_allclose(expected,actual[k],atol=2e-12,rtol=0)
                np.testing.assert_allclose(ridge(d['J'],2),actual['J_lambda2'],atol=2e-12,rtol=0)
                np.testing.assert_array_equal(actual['native'],cache['native_logits']);acc={k:float((actual[k][25:].argmax(1)==np.repeat(np.arange(5),15)).mean()) for k in actual.files};assert acc==p['accuracy'];rows.append((t['dataset'],acc))
        ds=list(cfg['datasets']);rng=np.random.default_rng(cfg['statistics']['bootstrap_seed']);draws=rng.integers(0,20,(cfg['statistics']['bootstrap_resamples'],4,20))
        def stats(fn):
            x=np.array([[fn(a) for d,a in rows if d==domain] for domain in ds]);assert x.shape==(4,20);boot=sum(x[j][draws[:,j]].sum(1) for j in range(4))/80
            return dict(mean_pp=float(x.sum()/80),CI95_pp=np.percentile(boot,[2.5,97.5]).tolist(),by_dataset_pp={d:float(x[j].mean()) for j,d in enumerate(ds)})
        def compare(a,b):
            np.testing.assert_allclose(a['mean_pp'],b['mean_pp'],atol=1e-10,rtol=0);np.testing.assert_allclose(a['CI95_pp'],b['CI95_pp'],atol=1e-10,rtol=0)
            for d in ds:assert abs(a['by_dataset_pp'][d]-b['by_dataset_pp'][d])<1e-10
        for k in cfg['conditions']:compare(stats(lambda a:100*a[k]),s['accuracy'][k])
        gates={}
        for k in cfg['gate']['controls']:
            delta=stats(lambda a:100*(a['J_Fine']-a[k]));compare(delta,s['primary_deltas'][k]);gates['gain_'+k]=delta['mean_pp']>=(cfg['gate']['IQA_gain_pp'] if k=='J_IQA' else cfg['gate']['gain_pp']);gates['CI_'+k]=delta['CI95_pp'][0]>0
        vals=list(s['primary_deltas']['native']['by_dataset_pp'].values());gates['positive_domains']=sum(v>0 for v in vals)>=cfg['gate']['positive_domains_min'];gates['worst_domain']=min(vals)>=cfg['gate']['worst_domain_min_pp']
        assert gates==s['gates'] and all(gates.values())==s['continue_gate_passed']
        elapsed=time.monotonic()-start;assert elapsed+s['CPU_summary_seconds']<cfg['budget']['CPU_summary_audit_seconds_max']
        audit=dict(status='passed',episodes=80,independent_ridge_metrics_gates=True,source_and_reference_hashes_verified=True,max_ridge_error=maxerror,CPU_seconds=elapsed,no_new_neural_fits=True)
        write(run/'audit.json',audit);m['status']='completed_audited';write(run/'metadata.json',m)
        curated=dict(study=cfg['study'],run=str(run.relative_to(ROOT)),config=cfg,summary=s,audit=audit,git_commit=m['git_commit'],GPU_seconds=sum(r['seconds'] for r in m['stages'].values()),representation_only_not_novel_method_claim=True)
        write(ROOT/'experiments/results/difference_pretrained_evidence_20261019.json',curated);print(json.dumps(audit),flush=True)
    finally:signal.alarm(0)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args();main(a.run.resolve())
