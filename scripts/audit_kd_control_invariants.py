"""Independent scalar/exhaustive replay of target-control properties."""
import argparse
import itertools
import math
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer

P=list(itertools.permutations(range(4)))
D=[p for p in P if all(j!=p[j] for j in range(4))]


def build(q,orders):
    a=np.array(q,copy=True)
    for i in range(25):
        wrong=[j for j in range(5) if j!=i//5]
        for destination,origin in enumerate(orders[i]):a[i,wrong[destination]]=q[i,wrong[origin]]
    return a


def logprob(z):
    out=[]
    for row in z:
        maximum=max(row);logsum=math.log(sum(math.exp(float(v)-maximum) for v in row))
        out.append([float(v)-maximum-logsum for v in row])
    return np.array(out)


def measure(q,f,p,shared):
    ds={k:v-f for k,v in [('full',q),('per_image',p),('class_shared',shared)]}
    per_class=[]
    for c in range(5):
        coherence={};grams={};sl=slice(c*5,5*c+5)
        for k,d in ds.items():
            v=d[sl];g=np.array([[sum(float(a)*float(b) for a,b in zip(x,y)) for y in v] for x in v]);grams[k]=g
            energy=sum(g[j,j] for j in range(5));assert energy>1e-24
            off=sum(g[i,j] for i in range(5) for j in range(5) if i!=j);coherence[k]=float(off/(4*energy))
        original=grams['full'];den=math.sqrt(sum(float(v*v) for v in original.ravel()));diff=grams['per_image']-original
        per_class.append(dict(class_id=c,coherence=coherence,full_energy=float(np.trace(original)),
                              per_image_Gram_relative_change=math.sqrt(sum(float(v*v) for v in diff.ravel()))/den,
                              class_shared_Gram_max_error=float(np.max(abs(grams['class_shared']-original))),
                              expected_independent_derangement_coherence=coherence['full']/9))
    return dict(classes=per_class,coherence={k:sum(c['coherence'][k] for c in per_class)/5 for k in ds},
                mean_class_energy=sum(c['full_energy'] for c in per_class)/5,
                per_image_Gram_relative_change=sum(c['per_image_Gram_relative_change'] for c in per_class)/5)


def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];timer(cfg['budget']['CPU_audit_seconds'])
    assert m['status']=='completed_pending_audit' and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='2' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'])
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/'source'/p)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h
    rows=read(run/'episodes.json');outputs={r['task_id']:r for r in read(run/'outputs.json')};old=ROOT/cfg['target_run'];raw=ROOT/cfg['RAW_run']
    records={r['task_id']:r for r in read(old/'teacher_records.json')};maximum=lossmax=gradientmax=fdmax=0.;pairs=states_count=0;recalculated=[]
    with np.load(old/'teacher_targets.npz') as original,np.load(raw/'teacher_targets.npz') as raw_archive:
        for row in rows:
            tid=row['task_id'];entry=outputs[tid];assert sha(run/entry['path'])==entry['sha256'] and sha(entry['state_path'])==entry['state_sha256']
            states=read(entry['state_path'])['trajectory'];task_metrics={}
            with np.load(run/entry['path']) as z:
                orders=records[tid]['non_target_derangements'];np.testing.assert_array_equal(z['orders'],orders)
                for name in cfg['transforms']:
                    q=original[tid+'__Qwen'] if name=='NORM' else raw_archive[tid+'__RAW_full'];f=original[tid+'__Qwen_flat'] if name=='NORM' else raw_archive[tid+'__RAW_flat']
                    actual=build(q,orders);shared=build(q,[D[0]]*25)
                    if name=='NORM':np.testing.assert_array_equal(actual,original[tid+'__Qwen_permuted'])
                    np.testing.assert_array_equal(z[name+'__full'],q);np.testing.assert_array_equal(z[name+'__flat'],f)
                    np.testing.assert_array_equal(z[name+'__per_image'],actual);np.testing.assert_array_equal(z[name+'__class_shared'],shared)
                    for a in [actual,shared]:
                        for i in range(25):assert sorted(a[i])==sorted(q[i]) and a[i,i//5]==q[i,i//5]
                    nine=np.stack([build(q,[p]*25) for p in D]);all24=np.stack([build(q,[p]*25) for p in P])
                    mean9=nine.mean(0);mean24=all24.mean(0)
                    e9=float(np.max(abs(mean9-f+(q-f)/3)));e24=float(np.max(abs(mean24-f)));maximum=max(maximum,e9,e24);assert max(e9,e24)<1e-14
                    np.testing.assert_allclose(z[name+'__mean9'],mean9,atol=1e-15,rtol=0);np.testing.assert_allclose(z[name+'__mean24'],mean24,atol=1e-15,rtol=0)
                    metric=measure(q,f,actual,shared);reference=row['metrics'][name];task_metrics[name]=metric
                    for k in ['coherence','mean_class_energy','per_image_Gram_relative_change']:
                        if k=='coherence':
                            for a,b in metric[k].items():np.testing.assert_allclose(b,reference[k][a],atol=1e-12,rtol=0)
                        else:np.testing.assert_allclose(metric[k],reference[k],atol=1e-12,rtol=0)
                    for got,want in zip(metric['classes'],reference['classes']):
                        for k,v in got.items():
                            if k=='coherence':
                                for n,x in v.items():np.testing.assert_allclose(x,want[k][n],atol=1e-12,rtol=0)
                            else:np.testing.assert_allclose(v,want[k],atol=1e-12,rtol=0)
                    delta=q-f;samples=nine-f[None]
                    for c in range(5):
                        for i in range(5*c,5*c+5):
                            for j in range(i+1,5*c+5):
                                expected=float(np.mean(samples[:,i]@samples[:,j].T));wanted=float(delta[i]@delta[j]/9)
                                np.testing.assert_allclose(expected,wanted,atol=1e-14,rtol=0);pairs+=81
                    for step in [0,49,99]:
                        state=states[step];order=np.array(state['support_permutation']);assert sorted(order.tolist())==list(range(25));zz=np.array(state['training_logits'],float);ll=logprob(zz)
                        def contrast(a):return sum(-.5*sum(float(a[i,j]-f[i,j])*float(ll[k,j]) for j in range(5))/25 for k,i in enumerate(order))
                        full=contrast(q);der=sum(contrast(a) for a in nine)/9;flat_expected=sum(contrast(a) for a in all24)/24
                        lossmax=max(lossmax,abs(der+full/3),abs(flat_expected));assert max(abs(der+full/3),abs(flat_expected))<1e-13
                        g=-.5*(q[order]-f[order])/25;gp=-.5*(mean9[order]-f[order])/25;gradientmax=max(gradientmax,float(np.max(abs(gp+g/3))));assert np.max(abs(gp+g/3))<1e-14
                        i,j=np.unravel_index(np.argmax(abs(g)),g.shape);eps=1e-5
                        def point(a):
                            logits=np.array([a]);values=logprob(logits)[0];r=order[i];return -.5*sum(float(q[r,k]-f[r,k])*float(values[k]) for k in range(5))/25
                        plus=zz[i].copy();minus=zz[i].copy();plus[j]+=eps;minus[j]-=eps;error=abs((point(plus)-point(minus))/(2*eps)-g[i,j]);assert error<1e-9;fdmax=max(fdmax,error);states_count+=1
                    assert reference['finite_difference_max_error']<1e-9
            recalculated.append(dict(dataset=row['dataset'],metrics=task_metrics))
    summary=read(run/'summary.json');draw=np.random.default_rng(84101).integers(18,size=(8000,4,18))
    for name in cfg['transforms']:
        arrays={k:np.array([[r['metrics'][name]['coherence'][k] for r in recalculated if r['dataset']==d] for d in cfg['datasets']]) for k in ['full','per_image','class_shared']}
        arrays['full_minus_per_image']=arrays['full']-arrays['per_image']
        for field in ['mean_class_energy','per_image_Gram_relative_change']:arrays[field]=np.array([[r['metrics'][name][field] for r in recalculated if r['dataset']==d] for d in cfg['datasets']])
        for key,v in arrays.items():
            ref=summary['aggregates'][name][key];boot=sum(v[j][draw[:,j]].sum(1)/72 for j in range(4))
            np.testing.assert_allclose(ref['mean'],v.mean(),atol=1e-12,rtol=0);np.testing.assert_allclose(ref['CI95'],np.quantile(boot,[.025,.975]),atol=1e-12,rtol=0)
            for j,d in enumerate(cfg['datasets']):np.testing.assert_allclose(ref['by_dataset'][d],v[j].mean(),atol=1e-12,rtol=0)
    assert states_count==432 and pairs==583200
    seconds=time.monotonic()-start;total=seconds+m['CPU_analysis_seconds'];assert total<cfg['budget']['CPU_total_seconds']
    result=dict(status='passed',tasks=72,support_assignments=1800,transforms=2,independent_derangement_pair_evaluations=pairs,fixed_state_checks=states_count,
                max_expectation_identity_error=maximum,max_loss_identity_error=lossmax,max_output_gradient_identity_error=gradientmax,
                max_finite_difference_error=fdmax,class_shared_Gram_and_row_invariants=True,archived_NORM_corruption_exact=True,all_metrics_and_bootstrap_replayed=True,
                CPU_audit_seconds=seconds,CPU_total_seconds=total,GPU_seconds=0,new_training=0,query_rows_used=0,command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__),
                scope='Targetgeometryandfixed-stateidealsoftCEidentities,not a neuralparameter/update/queryutilitymeasurement. RAWpermutedandclass-sharedtargetsnottrained.')
    write(run/'audit.json',result);m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'metadata.json',m);summary.update(status='completed_audited',audit=result);write(run/'summary.json',summary);signal.setitimer(signal.ITIMER_REAL,0);print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args();audit(args.run.resolve())
