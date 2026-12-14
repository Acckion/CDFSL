"""Cached support interaction-gradient sensitivity and counterfactual controls."""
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
import torch
import compare_adaptation as base
from relation_head_visibility import kernel

ROOT=base.ROOT;CONFIG=ROOT/'experiments/configs/relation_interaction_sensitivity.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def timer(seconds):
    def stop(*_):raise TimeoutError('FixedCPUstagebudget')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,seconds)
def unit(x):return x/np.linalg.norm(x,axis=1,keepdims=True)
def ucenter(a):
    a=np.array(a,dtype=np.float64);np.fill_diagonal(a,0);n=len(a);r=a.sum(1);a-=r[:,None]/(n-2)+r[None,:]/(n-2)-a.sum()/((n-1)*(n-2));np.fill_diagonal(a,0);return a
def decompose(k):
    b=np.zeros_like(k);h=np.eye(5)-.2
    for c in range(5):
        for d in range(5):
            a=k[5*c:5*c+5,5*d:5*d+5];b[5*c:5*c+5,5*d:5*d+5]=ucenter(a) if c==d else h@a@h
    return k-b,b
def within_between(x):
    means=np.repeat(x.reshape(5,5,-1).mean(1),5,axis=0);within=x-means;between=means-means.mean(0);return means,within,float(np.sum(within**2)/np.sum(between**2))
def states(f,a):
    f=unit(np.array(f,dtype=np.float64));a=unit(np.array(a,dtype=np.float64));fm,fw,fr=within_between(f);am,aw,ar=within_between(a);assert ar>1e-16;gamma=float(np.sqrt(fr/ar));return dict(frozen=f,native=a,frozen_collapsed=unit(fm),native_residual_restored=unit(am+gamma*aw)),dict(frozen_within_between_ratio=fr,native_within_between_ratio=ar,restoration_gamma=gamma)
def gradients(x,k):
    tx=torch.tensor(x,dtype=torch.float64,requires_grad=True);loss=.5*(kernel(tx)-torch.tensor(k)).square().sum();g=torch.autograd.grad(loss,tx)[0].detach().numpy();return float(loss.detach()),g
def sensitivity(x,plus,minus):
    lp,gp=gradients(x,plus);lm,gm=gradients(x,minus);np_=np.linalg.norm(gp);nm=np.linalg.norm(gm);assert np_>1e-12 and nm>1e-12
    return dict(contrast=float(np.linalg.norm(gp-gm)/(np_+nm)),cosine=float(np.sum(gp*gm)/(np_*nm)),plus_loss=lp,minus_loss=lm,plus_gradient_norm=float(np_),minus_gradient_norm=float(nm)),dict(plus_gradient=gp,minus_gradient=gm)
def smoke():
    rng=np.random.default_rng(83750);a=rng.normal(size=(25,25));a=(a+a.T)/2;np.fill_diagonal(a,0);k=ucenter(a);k/=np.linalg.norm(k);c,b=decompose(k);p=np.kron(np.eye(5),np.ones((5,5))/5)
    np.testing.assert_allclose(b@p,0,atol=1e-14);assert abs(np.sum(c*b))<1e-14;np.testing.assert_allclose(np.linalg.norm(c+b),np.linalg.norm(c-b),atol=1e-14)
    x=unit(np.repeat(rng.normal(size=(5,12)),5,axis=0));r,_=sensitivity(x,c+b,c-b);assert r['contrast']<1e-10
    random=unit(rng.normal(size=(25,12)));non,_=sensitivity(random,c+b,c-b);assert non['contrast']>1e-4
    return dict(status='passed',hollow_block_interaction_projection=True,equal_norm_sign_reflection=True,collapsed_gradient_identity=True,noncollapsed_gradient_difference=True)

def prepare():
    start=time.monotonic();cfg=read(CONFIG);timer(45);checks=smoke();previous=ROOT/cfg['head_visibility_run'];pm=read(previous/'metadata.json');assert pm['status']=='completed_audited' and read(previous/'audit.json')['status']=='passed';assert read(previous/'summary.json')['mechanism_gate_passed'] is False
    targets=ROOT/cfg['teacher_kernel_run'];tm=read(targets/'metadata.json');assert tm['status']=='completed_audited';tasks=read(previous/'tasks.json');assert len(tasks)==8;parents=[previous/p for p in ['metadata.json','audit.json','tasks.json','summary.json']]+[targets/p for p in ['metadata.json','stage_A_audit.json','teacher_kernels.npz']]
    for t in tasks:assert base.sha256(t['cached']['output'])==t['cached']['output_sha256'];parents.append(Path(t['cached']['output']))
    paths=['scripts/run_relation_interaction_sensitivity.py','scripts/audit_relation_interaction_sensitivity.py','scripts/relation_head_visibility.py','scripts/compare_adaptation.py','experiments/configs/relation_interaction_sensitivity.json','docs/literature/relation_interaction_sensitivity_20261020.json','docs/EXPERIMENT_RULES.md'];run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_relation_interaction_sensitivity');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'smoke.json',checks)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'metadata.json',dict(status='registered',config=cfg,source_hashes={p:base.sha256(ROOT/p) for p in paths},parent_hashes={str(p):base.sha256(p) for p in parents},artifact_hashes={p:base.sha256(run/p) for p in ['tasks.json','smoke.json']},source_provenance=pm['source_provenance'],imported_source_sha256=pm['imported_source_sha256'],weights=pm['weights'],weights_sha256=pm['weights_sha256'],git_commit=pm['git_commit'],python=sys.version,torch=torch.__version__,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-start,prepare_command=[sys.executable,*sys.argv],stages={},failures=[]));signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)
def check(run,m):
    for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==base.sha256(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert base.sha256(p)==h
    for p,h in m['artifact_hashes'].items():assert base.sha256(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/p)==h
    assert base.sha256(ROOT/m['weights'])==m['weights_sha256']
def statistics(rows,cfg):
    ds=cfg['datasets'];draw=np.random.default_rng(83751).integers(2,size=(4000,4,2))
    def stat(fn):
        a=np.array([[fn(r) for r in rows if r['dataset']==d] for d in ds]);boot=sum(a[j][draw[:,j]].mean(1) for j in range(4))/4;return dict(mean=float(a.mean()),CI95=np.quantile(boot,[.025,.975]).tolist(),by_dataset={d:float(a[j].mean()) for j,d in enumerate(ds)})
    contrast={s:stat(lambda r:r['states'][s]['contrast']) for s in ['frozen','native','frozen_collapsed','native_residual_restored']};gap=stat(lambda r:r['states']['frozen']['contrast']-r['states']['native']['contrast']);g=cfg['gate'];be=sum(r['B_energy']>=g['minimum_B_energy'] for r in rows);atten=sum(r['native_over_frozen']<=g['native_over_frozen_contrast_max'] for r in rows);rest=sum(r['restored_over_native']>=g['restored_over_native_contrast_min'] for r in rows);collapsed=max(r['states']['frozen_collapsed']['contrast'] for r in rows)
    gates=dict(material_B_in_six=be>=6,attenuation_in_six=atten>=6,restoration_in_six=rest>=6,three_positive_domains=sum(v>0 for v in gap['by_dataset'].values())>=3,gap_CI_positive=gap['CI95'][0]>0,collapsed_invariance=collapsed<1e-10)
    return dict(contrast=contrast,frozen_minus_native=gap,B_energy=stat(lambda r:r['B_energy']),eligible_B_episodes=be,attenuated_episodes=atten,restored_episodes=rest,max_collapsed_contrast=collapsed,gates=gates,mechanism_gate_passed=all(gates.values()))
def compute(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='registered';timer(60);check(run,m);torch.set_num_threads(2);rec=dict(status='running',completed_tasks=0,command=[sys.executable,*sys.argv]);m['stages']['compute']=rec
    def save():rec['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        kernels=np.load(ROOT/cfg['teacher_kernel_run']/'teacher_kernels.npz');rows=[];out=run/'vectors';out.mkdir();outputs=[]
        for t in read(run/'tasks.json'):
            with np.load(t['cached']['output']) as a:f=a['frozen_F'][:25].copy();native=a['adapted_F'][:25].copy()
            ss,details=states(f,native);k=kernels[t['task_id']+'__Qwen_raw'];c,b=decompose(k);plus=c+b;minus=c-b;arrays=dict(K=k,C=c,B=b,plus=plus,minus=minus);results={}
            for name,x in ss.items():r,grads=sensitivity(x,plus,minus);results[name]=r;arrays[name+'_features']=x;arrays.update({name+'_'+key:value for key,value in grads.items()})
            assert results['frozen']['contrast']>1e-12 and results['native']['contrast']>1e-12
            rows.append(dict(task_id=t['task_id'],dataset=t['dataset'],episode_id=t['episode_id'],B_energy=float(np.sum(b*b)),states=results,native_over_frozen=results['native']['contrast']/results['frozen']['contrast'],restored_over_native=results['native_residual_restored']['contrast']/results['native']['contrast'],query_rows_used=[],query_labels_used=False,**details));path=out/f'{t["task_id"]}.npz';np.savez_compressed(path,**arrays);outputs.append(dict(task_id=t['task_id'],path=str(path.relative_to(run)),sha256=base.sha256(path)));rec['completed_tasks']+=1;save()
        result=statistics(rows,cfg);result.update(status='pending_independent_audit',config=cfg,run=str(run.relative_to(ROOT)),episodes=rows);write(run/'summary.json',result);write(run/'output_records.json',outputs);rec['status']='completed';m['status']='computed_pending_audit';save();print(json.dumps({k:v for k,v in result.items() if k not in ['config','episodes']}),flush=True)
    except BaseException as e:rec['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage='compute',type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args();prepare() if a.prepare else compute(a.run.resolve())
