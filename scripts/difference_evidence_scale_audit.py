"""Posthoc interpretation check; cannot promote the failed preregistered primary."""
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
import compare_adaptation as base
from task_scale import cross_kernel,ridge_kernel

ROOT=base.ROOT
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')

def compute(data,seeds,index):
    kernels={};variance={}
    for k,x in data.items():kernels[k],variance[k]=cross_kernel(x)
    j,f,o,b=[kernels[k] for k in ['J','Fine','OriginalPath','F0']];vj,vf,vo,vb=[variance[k] for k in ['J','Fine','OriginalPath','F0']]
    k=dict(J_raw=j,J_scaled=j/vj,Fine_scaled=f/vf,OriginalPath_scaled=o/vo,raw_fusion=(j+f)/2,global_scaled_raw_fusion=(j+f)/(vj+vf),primary_scaled_fusion=(j/vj+f/vf)/2,matched_original_scaled_fusion=(j/vj+o/vo)/2,frozenF_scaled_fusion=(j/vj+b/vb)/2,duplicate_scaled=(j/vj+j/vj)/2)
    negative={}
    for seed in seeds:
        rng=np.random.default_rng(np.random.SeedSequence([seed,index]));perm=np.arange(100);perm[:25]=rng.permutation(25);shuffled,v=cross_kernel(data['Fine'][perm]);np.testing.assert_allclose(v,vf,atol=1e-12,rtol=0);noise,vn=cross_kernel(rng.standard_normal(data['Fine'].shape))
        k[f'shuffle_{seed}']=(j/vj+shuffled/v)/2;k[f'noise_{seed}']=(j/vj+noise/vn)/2;negative[str(seed)]=perm.tolist()
    scores={name:ridge_kernel(v,np.repeat(np.arange(5),5),1) for name,v in k.items()};np.testing.assert_allclose(scores['duplicate_scaled'],scores['J_scaled'],atol=2e-12,rtol=0)
    return scores,variance,negative

def stats(rows,cfg,field):
    ds=list(dict.fromkeys(r['dataset'] for r in rows));assert len(ds)==4 and len(rows)==80
    x=np.array([[field(r) for r in rows if r['dataset']==d] for d in ds]);assert x.shape==(4,20)
    rng=np.random.default_rng(cfg['statistics']['seed']);draws=rng.integers(0,20,(cfg['statistics']['bootstrap'],4,20));boot=np.stack([x[j][draws[:,j]].mean(1) for j in range(4)],1).mean(1)
    return dict(mean_pp=float(x.mean()),CI95_pp=np.quantile(boot,[.025,.975]).tolist(),by_dataset_pp={d:float(x[j].mean()) for j,d in enumerate(ds)})

def main():
    start=time.monotonic();cfgpath=ROOT/'experiments/configs/difference_evidence_scale_audit.json';cfg=read(cfgpath)
    def timeout(*_):raise TimeoutError('Registered180sCPUtotalcap')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(cfg['budget']['CPU_prepare_compute_audit_seconds_max'])
    parent=ROOT/cfg['parent'];pm=read(parent/'metadata.json');assert pm['status']=='completed_audited' and read(parent/'audit.json')['status']=='passed' and not read(parent/'summary.json')['continue_gate_passed']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_difference_evidence_scale_audit');run.mkdir();files=[cfgpath,Path(__file__),ROOT/'scripts/task_scale.py',ROOT/'scripts/compare_adaptation.py'];hashes={}
    for f in files:hashes[str(f.relative_to(ROOT))]=base.sha256(f);shutil.copy2(f,run/f.name)
    tasks=read(parent/'tasks.json');records=list(map(json.loads,(parent/'full_tasks.jsonl').read_text().splitlines()));assert len(tasks)==len(records)==80
    write(run/'metadata.json',dict(status='frozen',config=cfg,source_hashes=hashes,parent_metadata_sha256=base.sha256(parent/'metadata.json'),parent_audit_sha256=base.sha256(parent/'audit.json'),command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,git_commit=pm['git_commit'],stages={},original_failed_primary_unchanged=True))
    rows=[];output=[];maxerror=0.
    for index,(t,r) in enumerate(zip(tasks,records)):
        for key in ['features','scores']:assert base.sha256(r[key])==r[key+'_sha256']
        assert base.sha256(t['cached']['output'])==t['cached']['output_sha256']
        with np.load(r['features']) as ft,np.load(t['cached']['output']) as cache:
            data=dict(J=cache['adapted_F'].astype(np.float64),F0=cache['frozen_F'].astype(np.float64),Fine=ft['Fine'].astype(np.float64),OriginalPath=ft['OriginalPath'].astype(np.float64));native=cache['native_logits']
        scores,variance,perms=compute(data,cfg['negative_control_seeds'],index);scores['native']=native
        # Independent explicit concatenated-feature ridge for all deterministic conditions.
        centered={k:x-x[:25].mean(0) for k,x in data.items()};z={k:x/np.sqrt(variance[k]) for k,x in centered.items()}
        branch=dict(J_raw=centered['J'],J_scaled=z['J'],Fine_scaled=z['Fine'],OriginalPath_scaled=z['OriginalPath'],raw_fusion=np.concatenate([centered['J'],centered['Fine']],1)/np.sqrt(2),global_scaled_raw_fusion=np.concatenate([centered['J'],centered['Fine']],1)/np.sqrt(variance['J']+variance['Fine']),primary_scaled_fusion=np.concatenate([z['J'],z['Fine']],1)/np.sqrt(2),matched_original_scaled_fusion=np.concatenate([z['J'],z['OriginalPath']],1)/np.sqrt(2),frozenF_scaled_fusion=np.concatenate([z['J'],z['F0']],1)/np.sqrt(2),duplicate_scaled=np.concatenate([z['J'],z['J']],1)/np.sqrt(2))
        y=np.repeat(np.eye(5),5,axis=0);ym=y.mean(0)
        for k,x in branch.items():
            ref=x@x[:25].T@np.linalg.solve(x[:25]@x[:25].T+np.eye(25),y-ym)+ym;err=float(np.abs(ref-scores[k]).max());maxerror=max(maxerror,err);np.testing.assert_allclose(ref,scores[k],atol=2e-12,rtol=0)
        acc={k:float((v[25:].argmax(1)==np.repeat(np.arange(5),15)).mean()) for k,v in scores.items()}
        for family in ['shuffle','noise']:acc[family+'_mean']=float(np.mean([acc[f'{family}_{seed}'] for seed in cfg['negative_control_seeds']]))
        row=dict(task_id=t['task_id'],dataset=t['dataset'],accuracy=acc,support_variance=variance);rows.append(row)
        p=run/(t['task_id']+'.npz');np.savez(p,**scores);output.append(dict(task_id=t['task_id'],scores=str(p),sha256=base.sha256(p),permutations=perms))
    write(run/'per_episode.json',rows);write(run/'outputs.json',output)
    means={k:stats(rows,cfg,lambda r:100*r['accuracy'][k]) for k in cfg['conditions']};delta={k:stats(rows,cfg,lambda r:100*(r['accuracy']['primary_scaled_fusion']-r['accuracy'][k])) for k in cfg['screening_gate']['controls']};gates={}
    for k,d in delta.items():gates['gain_'+k]=d['mean_pp']>=(cfg['screening_gate']['minimum_gain_vs_native_pp'] if k=='native' else cfg['screening_gate']['minimum_gain_vs_other_controls_pp']);gates['CI_'+k]=d['CI95_pp'][0]>0
    d=list(delta['native']['by_dataset_pp'].values());gates['positive_domains']=sum(v>0 for v in d)>=cfg['screening_gate']['positive_domains_min'];gates['worst_domain']=min(d)>=cfg['screening_gate']['worst_domain_min_pp']
    # Independently check every mean/CI using a separate reduction, plus gates from saved outputs.
    ds=list(dict.fromkeys(r['dataset'] for r in rows));rng=np.random.default_rng(cfg['statistics']['seed']);draws=rng.integers(0,20,(cfg['statistics']['bootstrap'],4,20))
    for k,v in delta.items():
        a=np.array([[100*(r['accuracy']['primary_scaled_fusion']-r['accuracy'][k]) for r in rows if r['dataset']==dd] for dd in ds]);boot=sum(np.take(a[j],draws[:,j]).sum(1) for j in range(4))/80;np.testing.assert_allclose(np.percentile(boot,[2.5,97.5]),v['CI95_pp'],atol=1e-10,rtol=0)
    elapsed=time.monotonic()-start;assert elapsed<cfg['budget']['CPU_prepare_compute_audit_seconds_max']
    summary=dict(status='completed_audited',config=cfg,run=str(run.relative_to(ROOT)),accuracy=means,primary_deltas=delta,gates=gates,screen_passed=all(gates.values()),original_primary_remains_failed=True,posthoc_not_confirmatory=True,not_a_weight_sweep=True,CPU_seconds=elapsed,GPU_seconds=0,audit=dict(independent_explicit_feature_ridge=True,independent_bootstrap=True,max_ridge_error=maxerror))
    write(run/'summary.json',summary);m=read(run/'metadata.json');m.update(status='completed_audited',CPU_seconds=elapsed);write(run/'metadata.json',m);write(ROOT/'experiments/results/difference_evidence_scale_audit_20261019.json',summary);signal.alarm(0);print(json.dumps(dict(run=str(run),CPU_seconds=elapsed,primary_deltas=delta,screen_passed=summary['screen_passed'])),flush=True)

if __name__=='__main__':main()
