"""Audit target corruption identities without neural/query computation."""
import argparse
from datetime import datetime,timezone
import itertools
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer

CONFIG=ROOT/'experiments/configs/kd_control_invariants.json'
PERMS=list(itertools.permutations(range(4)))
DER=[p for p in PERMS if all(j!=p[j] for j in range(4))]
LABELS=np.arange(25)//5


def permute(q,orders):
    result=q.copy()
    for i,c in enumerate(LABELS):
        other=np.array([j for j in range(5) if j!=c]);result[i,other]=q[i,other][orders[i]]
    return result


def coherence(d):
    gram=d@d.T;energy=float(np.sum(d*d))
    if energy<=1e-24:raise ValueError('Zero-energy class;no replacement or skipping')
    value=(float(np.sum(d,0)@np.sum(d,0))-energy)/(4*energy)
    assert -.25000000001<=value<=1.00000000001
    return float(value),gram,energy


def lp(z):
    a=z-z.max(1,keepdims=True);return a-np.log(np.exp(a).sum(1,keepdims=True))


def study(q,f,p,orders,states):
    shared=permute(q,np.tile(DER[0],(25,1)))
    generated=permute(q,orders);np.testing.assert_array_equal(generated,p)
    fields={'full':q,'per_image':p,'class_shared':shared};delta={k:v-f for k,v in fields.items()}
    for value in fields.values():
        np.testing.assert_array_equal(np.sort(q,1),np.sort(value,1))
        np.testing.assert_array_equal(q[np.arange(25),LABELS],value[np.arange(25),LABELS])
        np.testing.assert_allclose(value.sum(1),1,atol=1e-14)
    nine=np.stack([permute(q,np.tile(order,(25,1))) for order in DER])
    twentyfour=np.stack([permute(q,np.tile(order,(25,1))) for order in PERMS])
    mean9=nine.mean(0);mean24=twentyfour.mean(0)
    mean9_error=float(np.max(abs((mean9-f)+delta['full']/3)))
    mean24_error=float(np.max(abs(mean24-f)))
    assert mean9_error<1e-14 and mean24_error<1e-14
    classes=[]
    for c in range(5):
        sl=slice(c*5,c*5+5);metrics={};grams={}
        for name,d in delta.items():
            value,gram,energy=coherence(d[sl]);metrics[name]=value;grams[name]=gram
        reference=grams['full'];den=np.linalg.norm(reference);assert den>1e-24
        error=float(np.max(abs(grams['class_shared']-reference)));assert error<1e-14
        expected=reference/9;np.fill_diagonal(expected,np.diag(reference))
        expected_C=(float(expected.sum()-np.trace(expected)))/(4*np.trace(expected))
        np.testing.assert_allclose(expected_C,metrics['full']/9,atol=1e-14)
        classes.append(dict(class_id=c,coherence=metrics,full_energy=float(np.trace(reference)),
                            per_image_Gram_relative_change=float(np.linalg.norm(grams['per_image']-reference)/den),
                            class_shared_Gram_max_error=error,expected_independent_derangement_coherence=float(expected_C)))
    max_loss_error=max_grad_error=max_fd_error=0.
    for state in states:
        z=np.array(state['training_logits'],float);order=np.array(state['support_permutation']);assert sorted(order.tolist())==list(range(25))
        logp=lp(z);difference=-.5*np.sum((q[order]-f[order])*logp)/25
        losses=[-.5*np.sum((a[order]-f[order])*logp)/25 for a in nine]
        losses24=[-.5*np.sum((a[order]-f[order])*logp)/25 for a in twentyfour]
        max_loss_error=max(max_loss_error,abs(np.mean(losses)+difference/3),abs(np.mean(losses24)))
        contrast=-.5*(q[order]-f[order])/25
        gradients=np.stack([-.5*(a[order]-f[order])/25 for a in nine])
        max_grad_error=max(max_grad_error,float(np.max(abs(gradients.mean(0)+contrast/3))))
        row,col=np.unravel_index(np.argmax(abs(contrast)),contrast.shape);eps=1e-5;a=z.copy();b=z.copy();a[row,col]+=eps;b[row,col]-=eps
        def loss(zz):return -.5*np.sum((q[order]-f[order])*lp(zz))/25
        fd=(loss(a)-loss(b))/(2*eps);max_fd_error=max(max_fd_error,abs(fd-contrast[row,col]))
    assert max_loss_error<1e-13 and max_grad_error<1e-14 and max_fd_error<1e-9
    return dict(classes=classes,coherence={k:float(np.mean([c['coherence'][k] for c in classes])) for k in fields},
                mean_class_energy=float(np.mean([c['full_energy'] for c in classes])),
                per_image_Gram_relative_change=float(np.mean([c['per_image_Gram_relative_change'] for c in classes])),
                mean9_anti_contrast_max_error=mean9_error,mean24_flat_max_error=mean24_error,
                fixed_state_loss_identity_max_error=max_loss_error,fixed_state_output_gradient_identity_max_error=max_grad_error,
                finite_difference_max_error=max_fd_error),shared,mean9,mean24


def smoke():
    assert len(DER)==9 and len(PERMS)==24 and list(DER[0])==[1,0,3,2]
    rng=np.random.default_rng(84100);q=rng.uniform(.1,1,(25,5));q/=q.sum(1,keepdims=True)
    f=q.copy()
    for i,c in enumerate(LABELS):
        others=[j for j in range(5) if j!=c];f[i,others]=q[i,others].mean()
    orders=np.array([DER[rng.integers(9)] for i in range(25)])
    states=[dict(training_logits=rng.normal(size=(25,5)).tolist(),support_permutation=rng.permutation(25).tolist())]
    result,*_=study(q,f,permute(q,orders),orders,states)
    d=np.array([1.,-1,2.,-2.]);e=np.array([2.,1.,-1.,-2.])
    paired=[float(d[list(a)]@e[list(b)]) for a in DER for b in DER]
    np.testing.assert_allclose(np.mean(paired),float(d@e)/9,atol=1e-14)
    null=np.zeros((5,5));null[0]=[0,1,-1,0,0];null[1]=[0,1,1,-2,0]
    assert abs(coherence(null)[0])<1e-14
    try:coherence(np.zeros((5,5)))
    except ValueError:pass
    else:raise AssertionError('Zero-energy group not rejected')
    return dict(status='passed',all9and24_expectations=True,all81_independent_pair_products=True,
                shared_class_Gram_invariance=True,fixed_state_loss_and_gradient_identity=True,synthetic_zero_coherence=True,
                zero_energy_rejected=True,finite_difference_max_error=result['finite_difference_max_error'])


def summary(rows,cfg):
    draw=np.random.default_rng(cfg['statistics']['seed']).integers(18,size=(8000,4,18));out={}
    def stat(v):
        boot=np.stack([v[j][draw[:,j]].mean(1) for j in range(4)]).mean(0)
        return dict(mean=float(v.mean()),CI95=np.quantile(boot,[.025,.975]).tolist(),by_dataset={d:float(v[j].mean()) for j,d in enumerate(cfg['datasets'])})
    for transform in cfg['transforms']:
        values={name:np.array([[r['metrics'][transform]['coherence'][name] for r in rows if r['dataset']==d] for d in cfg['datasets']]) for name in ['full','per_image','class_shared']}
        result={name:stat(a) for name,a in values.items()}
        result['full_minus_per_image']=stat(values['full']-values['per_image'])
        for field in ['mean_class_energy','per_image_Gram_relative_change']:
            result[field]=stat(np.array([[r['metrics'][transform][field] for r in rows if r['dataset']==d] for d in cfg['datasets']]))
        out[transform]=result
    return out


def analyze():
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_analysis_seconds'])
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and all(os.environ[k]=='2' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'])
    synthetic=smoke();old,raw,state=[ROOT/cfg[k] for k in ['target_run','RAW_run','state_run']]
    parents=[]
    for p in [old,raw,state]:
        m=read(p/'metadata.json');assert m['status']=='completed_audited' and read(p/'audit.json')['status']=='passed' and sha(p/'audit.json')==m['audit_sha256']
        parents.extend(p/f for f in ['metadata.json','audit.json','tasks.json'])
    om,rm,sm=[read(p/'metadata.json') for p in [old,raw,state]]
    for p,m in [(old,om),(raw,rm)]:assert sha(p/'teacher_targets.npz')==m['artifact_hashes']['teacher_targets.npz'];parents.append(p/'teacher_targets.npz')
    assert sha(old/'teacher_records.json')==om['artifact_hashes']['teacher_records.json']
    records={r['task_id']:r for r in read(old/'teacher_records.json')};parents.append(old/'teacher_records.json')
    fitted={r['task_id']:r for r in ( __import__('json').loads(s) for s in (state/'full_conditions.jsonl').read_text().splitlines())};parents.append(state/'full_conditions.jsonl')
    tasks=read(old/'tasks.json');assert len(tasks)==72 and all(sum(t['dataset']==d for t in tasks)==18 for d in cfg['datasets'])
    for parent in [raw,state]:
        other={t['task_id']:t for t in read(parent/'tasks.json')}
        for t in tasks:
            for k in ['assignments','image_keys','class_names']:assert t[k]==other[t['task_id']][k]
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_kd_control_invariants');run.mkdir();(run/'outputs').mkdir()
    sources=['scripts/kd_control_invariants.py','scripts/audit_kd_control_invariants.py','scripts/run_kd_readout_replication.py',str(CONFIG.relative_to(ROOT)),'docs/literature/kd_control_invariants_20261020.json','docs/EXPERIMENT_RULES.md']
    for p in sources:
        dst=run/'source'/p;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,dst)
    write(run/'tasks.json',tasks);write(run/'smoke.json',synthetic)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    m=dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in sources},git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
           python=sys.version,numpy=np.__version__,command=[sys.executable,*sys.argv],environment={k:os.environ[k] for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
           original_provenance=sm['source_provenance'],weights_sha256=sm['weights_sha256'],GPU_seconds=0,new_training=0,query_rows_used=0)
    write(run/'metadata.json',m);print(dict(run=str(run.relative_to(ROOT)),status='registered'),flush=True)
    rows=[];outputs=[]
    with np.load(old/'teacher_targets.npz') as ot,np.load(raw/'teacher_targets.npz') as rt:
        for t in tasks:
            tid=t['task_id'];orders=np.array(records[tid]['non_target_derangements']);rr=fitted[tid];path=state/rr['trajectory'];assert sha(path)==rr['trajectory_sha256'];parents.append(path)
            trajectory=read(path)['trajectory'];states=[trajectory[k] for k in [0,49,99]];arrays={'orders':orders};results={}
            for name in cfg['transforms']:
                q=ot[tid+'__Qwen'] if name=='NORM' else rt[tid+'__RAW_full'];f=ot[tid+'__Qwen_flat'] if name=='NORM' else rt[tid+'__RAW_flat']
                p=ot[tid+'__Qwen_permuted'] if name=='NORM' else permute(q,orders)
                results[name],shared,mean9,mean24=study(q,f,p,orders,states)
                arrays.update({name+'__full':q,name+'__flat':f,name+'__per_image':p,name+'__class_shared':shared,name+'__mean9':mean9,name+'__mean24':mean24})
            out=run/'outputs'/(tid+'.npz');np.savez_compressed(out,**arrays);outputs.append(dict(task_id=tid,path=str(out.relative_to(run)),sha256=sha(out),state_path=str(path),state_sha256=rr['trajectory_sha256']))
            rows.append(dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],metrics=results))
    write(run/'episodes.json',rows);write(run/'outputs.json',outputs)
    result=dict(status='completed_pending_audit',run=str(run.relative_to(ROOT)),config=cfg,aggregates=summary(rows,cfg),
                scope='Target/output-gradientcontrast geometry only;no neuralupdate,queryutilityornewmethodclaim. RAWpermutationandclass-sharedtargets areuntrainedcounterfactuals.')
    write(run/'summary.json',result);m.update(status='completed_pending_audit',CPU_analysis_seconds=time.monotonic()-start,parent_hashes={str(p):sha(p) for p in parents},artifact_hashes={p:sha(run/p) for p in ['tasks.json','smoke.json','episodes.json','outputs.json','summary.json']});write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(run=str(run.relative_to(ROOT)),status=m['status'],CPU_analysis_seconds=m['CPU_analysis_seconds']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');args=p.parse_args()
    if args.smoke:print(smoke())
    else:analyze()
