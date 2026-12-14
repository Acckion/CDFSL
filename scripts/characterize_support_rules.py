"""Characterize existing support constraints; no query outcomes or method fit."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def centered(t):return t-t.mean(0,keepdims=True)
def unit(t):return t/np.linalg.norm(t,axis=1,keepdims=True)


def geometry(s,t0,t):
    _,sigma,vt=np.linalg.svd(s,full_matrices=False);r=int(np.sum(sigma>max(s.shape)*np.finfo(np.float64).eps*sigma[0]));v=vt[:r]
    project=lambda x:(x@v.T)@v
    d=centered(t-t0);dn=float(np.sum(d*d));off=d-project(d);b=centered(t)-project(centered(t));b0=centered(t0)-project(centered(t0))
    _,rr=np.linalg.qr(b.T,mode='reduced');_,rr0=np.linalg.qr(b0.T,mode='reduced');nuclear=float(np.linalg.svd(rr@rr0.T,compute_uv=False).sum())
    def sqrt_psd(g):
        w,u=np.linalg.eigh((g+g.T)/2);assert min(w)>-1e-10;return(u*np.sqrt(np.maximum(w,0)))@u.T
    independent=float(np.linalg.svd(sqrt_psd(b@b.T)@sqrt_psd(b0@b0.T),compute_uv=False).sum());assert abs(independent-nuclear)<=1e-9
    gain=2*(nuclear-float(np.sum(b*b0)));assert gain>=-1e-10;gain=max(gain,0.)
    assert gain<=dn+1e-10
    if r==len(s):
        q,_=np.linalg.qr(s.T,mode='reduced');err=float(np.max(abs(q@q.T-v.T@v)));assert err<=1e-8;verification='QR'
    else:
        gram=s@s.T;err=float(np.max(abs(s.T@np.linalg.pinv(gram,rcond=1e-12)@s-v.T@v)));assert err<=1e-6;verification='Gram_pseudoinverse'
    return dict(support_rank=r,support_condition=float(sigma[0]/sigma[r-1]),support_sigma_min=float(sigma[r-1]),ambient_dimension=s.shape[1],unconstrained_dimension=s.shape[1]-r,isotropic_offspan_squared_fraction_reference=(s.shape[1]-r)/s.shape[1],centered_text_drift_L2=float(np.sqrt(dn)),drift_offspan_squared_fraction=float(np.sum(off*off)/dn) if dn>1e-24 else None,trained_centered_text_offspan_squared_fraction=float(np.sum(b*b)/np.sum(centered(t)**2)),orientation_only_removable_squared_prior_distance=gain,orientation_only_removable_fraction_of_total_squared_drift=gain/dn if dn>1e-24 else None,projector_independent_check=verification,projector_max_difference=err,nuclear_norm_independent_difference=abs(independent-nuclear))


def synthetic():
    rng=np.random.default_rng(83920);score_errors=[];gram_errors=[]
    for _ in range(32):
        d=16;r=4;n=7;c=5;basis,_=np.linalg.qr(rng.normal(size=(d,d)));v=basis[:,:r];null=basis[:,r:];s=rng.normal(size=(n,r))@v.T;t=unit(rng.normal(size=(c,d)));t0=unit(rng.normal(size=(c,d)));q,_=np.linalg.qr(rng.normal(size=(d-r,d-r)));rotation=v@v.T+null@q@null.T;tt=t@rotation
        se=float(np.max(abs(s@tt.T-s@t.T)));ge=float(np.max(abs(tt@tt.T-t@t.T)));assert se<1e-12 and ge<1e-12;score_errors.append(se);gram_errors.append(ge)
        b=centered(t)@null;b0=centered(t0)@null;u,_,vh=np.linalg.svd(b.T@b0);q=u@vh;rotation=v@v.T+null@q@null.T;fixed=t@rotation
        assert np.linalg.norm(centered(fixed-t0))<=np.linalg.norm(centered(t-t0))+1e-12
        assert np.max(abs(s@fixed.T-s@t.T))<1e-12 and np.max(abs(fixed@fixed.T-t@t.T))<1e-12
    # Both examples fit the same support and preserve exactly the text Gram.
    t0=np.array([[.6,.8,0],[-.6,-.8,0]]);rotation=np.array([[1.,0,0],[0,0,1],[0,-1,0]]);t=t0@rotation;s=np.array([[1.,0,0],[-1.,0,0]])
    np.testing.assert_array_equal(s@t0.T,s@t.T);np.testing.assert_allclose(t0@t0.T,t@t.T,atol=1e-15)
    q=unit(np.array([[.2,.7,-.68],[-.2,-.7,.68]]));truth=np.array([0,1]);before=(q@t.T).argmax(1);after=(q@t0.T).argmax(1);assert np.all(before!=truth) and np.all(after==truth)
    q2=unit(np.array([[.2,.7,.68],[-.2,-.7,-.68]]))@rotation;before2=(q2@t.T).argmax(1);after2=(q2@t0.T).argmax(1);assert np.all(before2==truth) and np.all(after2!=truth)
    return dict(status='passed',random_cases=32,maximum_support_score_error=max(score_errors),maximum_text_Gram_error=max(gram_errors),Procrustes_nonincrease_verified=True,constructed_positive_example=dict(native_correct=0,prior_correct=2,total=2),constructed_coadaptation_counterexample=dict(native_correct=2,prior_correct=0,total=2),toy_is_not_real_accuracy_evidence=True)


def main():
    started=time.monotonic()
    def stop(*_):raise TimeoutError('CPU120second structural-characterization budget')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,120)
    cfg=read(ROOT/'experiments/configs/support_rule_characterization.json');source=ROOT/cfg['source_run'];m=read(source/'metadata.json');assert m['status']=='completed_audited' and read(source/'audit.json')['status']=='passed';tasks=read(source/'tasks.json');rr={r['task_id']:r for r in [json.loads(s) for s in (source/'full_tasks.jsonl').read_text().splitlines()]};assert len(tasks)==80
    checks=synthetic();run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_support_rule_characterization');run.mkdir();paths=['scripts/characterize_support_rules.py','experiments/configs/support_rule_characterization.json','docs/literature/support_rule_identifiability_20261020.json','docs/EXPERIMENT_RULES.md']
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    parents={str(source/p):sha(source/p) for p in ['metadata.json','audit.json','tasks.json','full_tasks.jsonl']};records=[];support_inputs={}
    for t in tasks:
        tid=t['task_id'];r=rr[tid]
        for key in ['texts','raw_features']:assert sha(r[key])==r[key+'_sha256'];parents[r[key]]=r[key+'_sha256']
        output=t['cached']['output'];assert sha(output)==t['cached']['output_sha256'];parents[output]=t['cached']['output_sha256']
        with np.load(r['texts']) as z:t0=unit(z['T0_base'].astype(np.float64));tt=unit(z['Tt_base'].astype(np.float64))
        with np.load(r['raw_features']) as z:s=unit(z['Ft'][:25].astype(np.float64))
        with np.load(output) as z:logits=z['native_logits'][:25].astype(np.float64)
        assert s.shape==(25,512) and tt.shape==t0.shape==(5,512) and logits.shape==(25,5)
        truth=np.repeat(np.arange(5),5);a=logits.max(1);ce=float(np.mean(a+np.log(np.exp(logits-a[:,None]).sum(1))-logits[np.arange(25),truth]));correct=int(np.sum(logits.argmax(1)==truth));record=dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],support_correct=correct,support_total=25,support_CE_from_native_logits_FP64=ce,**geometry(s,t0,tt));records.append(record)
        for key,value in [('S',s),('T0',t0),('Tt',tt),('support_native_logits',logits)]:support_inputs[tid+'__'+key]=value
    np.savez(run/'support_only_inputs.npz',**support_inputs)
    metrics=['support_CE_from_native_logits_FP64','support_condition','centered_text_drift_L2','drift_offspan_squared_fraction','trained_centered_text_offspan_squared_fraction','orientation_only_removable_fraction_of_total_squared_drift']
    def summarize(a):return dict(tasks=len(a),all_support_correct_tasks=sum(r['support_correct']==25 for r in a),support_accuracy_pct=100*sum(r['support_correct'] for r in a)/(25*len(a)),rank_values=sorted({r['support_rank'] for r in a}),metrics={key:dict(mean=float(np.mean([r[key] for r in a])),median=float(np.median([r[key] for r in a])),minimum=float(min(r[key] for r in a)),maximum=float(max(r[key] for r in a))) for key in metrics})
    result=dict(kind='existing_support_only_structural_characterization',status='completed_structural_checks_not_query_validation',datasets=cfg['datasets'],overall=summarize(records),by_dataset={d:summarize([r for r in records if r['dataset']==d]) for d in cfg['datasets']},synthetic=checks,per_task=records,query_outcomes_evaluated=False,real_classifier_intervention_evaluated=False,GPU_seconds=0,new_neural_fits=0,scientific_keep_or_reject_decision=None,interpretation=['Support fit, mathematical non-identification and possible orientation change are measured separately.','High offspan energy is expected in512dimensions with atmost25independent support rows; not evidence that these directions are nuisance.','The constructed coadaptation example proves prior restoration is not universally safe. No target accuracy gain or harmful native drift established.'])
    write(run/'summary.json',result);write(run/'provenance.json',dict(source_hashes={p:sha(ROOT/p) for p in paths},parent_hashes=parents,support_only_inputs_sha256=sha(run/'support_only_inputs.npz'),git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip(),python=sys.version,numpy=np.__version__,platform=platform.platform(),command=[sys.executable,*sys.argv],CPU_seconds=time.monotonic()-started,threads=2,query_rows_used=[],data_role='development',source_run=str(source),config=cfg));signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(run=str(run),overall=result['overall'],by_dataset={d:dict(all_support_correct_tasks=v['all_support_correct_tasks'],support_accuracy_pct=v['support_accuracy_pct']) for d,v in result['by_dataset'].items()},synthetic=checks,CPU_seconds=time.monotonic()-started)),flush=True)


if __name__=='__main__':main()
