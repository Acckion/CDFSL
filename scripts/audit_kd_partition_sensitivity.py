"""Independent kernel eigensolve and scalar metric replay of support partitions."""
import argparse
import hashlib
import os
import signal
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha, timer


def independent_scores(features, partitions):
    x = np.array(features, dtype=float)
    x /= np.sqrt(np.einsum('ij,ij->i', x, x))[:, None]
    k = x @ x.T
    result = np.zeros((len(partitions),25,5))
    labels = np.repeat(np.arange(5),5)
    for repeat, partition in enumerate(partitions):
        for fold in range(5):
            held = [5*c+int(partition[c,fold]) for c in range(5)]
            train = [i for i in range(25) if i not in held]
            assert [int(np.sum(labels[train]==c)) for c in range(5)] == [4]*5
            kt = k[np.ix_(train,train)]
            column = kt.mean(0); grand = float(kt.mean())
            gram = kt-column[None,:]-column[:,None]+grand
            scale2 = float(np.trace(gram)/20)
            assert scale2 > 1e-24
            kh = k[np.ix_(held,train)]
            cross = kh-kh.mean(1)[:,None]-column[None,:]+grand
            eigen, vectors = np.linalg.eigh(gram)
            y = np.array([[float(labels[i]==c)-.2 for c in range(5)] for i in train])
            weights = vectors @ ((vectors.T@y)/(eigen[:,None]+.8*scale2))
            result[repeat,held] = cross@weights+.2
    return result


def probability(raw, name):
    result = np.empty_like(raw)
    for r in range(len(raw)):
        for i in range(25):
            z = raw[r,i]-sum(raw[r,i])/5
            if name == 'NORM4': z = z/np.sqrt(sum(z*z))
            z = 4*z; values=np.exp(z-max(z)); result[r,i]=values/sum(values)
    return result


def measure(p):
    values = []; wrong_disagreement=[]; wrong_unanimity=[]; top_disagreement=[]; top_unanimity=[]
    original_error=[]; half_error=[]; halves=[[],[]]; masses=[]; candidates=[]
    for i in range(25):
        y=i//5; other=[c for c in range(5) if c!=y]; mass=1-float(p[0,i,y]); masses.append(mass)
        r=np.array([row[i,other]/sum(row[i,other]) for row in p])
        d=mass*(r-.25); v=d[1:]; avg=np.mean(v,0)
        total=np.mean([np.dot(a,a) for a in v]); stable=np.dot(avg,avg)
        variation=np.mean([np.dot(a-avg,a-avg) for a in v]); values.append([total,stable,variation])
        wrong=r[1:].argmax(1); top=p[1:,i].argmax(1)
        wrong_disagreement.append(sum(int(wrong[a]!=wrong[b]) for a in range(16) for b in range(a+1,16))/120)
        top_disagreement.append(sum(int(top[a]!=top[b]) for a in range(16) for b in range(a+1,16))/120)
        wrong_unanimity.append(len(set(wrong.tolist()))==1); top_unanimity.append(len(set(top.tolist()))==1)
        original_error.append(float(np.dot(d[0]-avg,d[0]-avg)))
        diff=np.mean(v[:8],0)-np.mean(v[8:],0);half_error.append(float(np.dot(diff,diff)))
        for j, group in enumerate([v[:8],v[8:]]):
            mean=np.mean(group,0)
            halves[j].append([np.mean([np.dot(a-mean,a-mean) for a in group]),np.mean([np.dot(a,a) for a in group])])
        q=p[0,i].copy();q[other]=mass*np.mean(r[1:],0);assert q[y]==p[0,i,y];candidates.append(q)
    a=np.mean(values,0)
    result=dict(total_energy=float(a[0]),stable_energy=float(a[1]),variation_energy=float(a[2]),variation_fraction=float(a[2]/a[0]),
                wrong_class_pair_disagreement=float(np.mean(wrong_disagreement)),wrong_class_unanimity=float(np.mean(wrong_unanimity)),
                teacher_top1_pair_disagreement=float(np.mean(top_disagreement)),teacher_top1_unanimity=float(np.mean(top_unanimity)),
                original_to_random_mean_energy=float(np.mean(original_error)),half_mean_difference_energy=float(np.mean(half_error)),
                original_wrong_mass_mean=float(np.mean(masses)),half_variation_fraction=[])
    for half in halves:
        vals=np.mean(half,0);result['half_variation_fraction'].append(float(vals[0]/vals[1]))
    np.testing.assert_allclose(a[0],a[1]+a[2],atol=1e-14)
    return result,np.array(candidates)


def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];timer(cfg['budget']['CPU_audit_seconds'])
    assert m['status']=='completed_pending_audit'
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='2' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'])
    for p,h in m['source_hashes'].items(): assert sha(ROOT/p)==sha(run/'source'/p)==h
    for p,h in m['parent_hashes'].items(): assert sha(p)==h
    for p,h in {**m['artifact_hashes'],**m['records_sha256']}.items():assert sha(run/p)==h
    tasks=read(run/'tasks.json');rows=read(run/'episodes.json');inputs={(r['task_id'],r['bank']):r for r in read(run/'inputs.json')}
    outputs={r['task_id']:r for r in read(run/'outputs.json')};s=read(run/'summary.json')
    assert len(tasks)==len(rows)==72 and [r['task_id'] for r in rows]==[t['task_id'] for t in tasks]
    recomputed=[];maximum=0.;fits=0
    for task,row in zip(tasks,rows):
        tid=task['task_id'];record=outputs[tid];assert sha(run/record['path'])==record['sha256']
        assert task['episode_id'] in range(2,20) and len(set(task['image_keys'][:25]))==25
        metrics={}
        with np.load(run/record['path']) as z:
            ps=z['partitions'];assert ps.shape==(17,5,5)
            np.testing.assert_array_equal(ps[0],np.tile(np.arange(5),(5,1)))
            seed=int.from_bytes(hashlib.sha256(tid.encode()).digest()[:8],'little')
            rng=np.random.default_rng(np.random.SeedSequence([84090,seed]));generated=[ps[0].tolist()]
            while len(generated)<17:
                candidate=[list(range(5))]+[rng.permutation(5).tolist() for _ in range(4)]
                if candidate not in generated:generated.append(candidate)
            np.testing.assert_array_equal(ps,generated)
            for partition in ps:
                for part in partition:np.testing.assert_array_equal(np.sort(part),np.arange(5))
            for bank in cfg['banks']:
                entry=inputs[tid,bank]
                with np.load(entry['path']) as cache:x=cache[entry['key']][:25].copy()
                raw=independent_scores(x,ps);fits+=85
                err=float(np.max(np.abs(raw-z[bank+'__raw'])));maximum=max(maximum,err);assert err<3e-11
                metrics[bank]={}
                for name in cfg['transforms']:
                    p=probability(raw,name);np.testing.assert_allclose(p,z[bank+'__'+name],atol=3e-11,rtol=0)
                    mm,candidate=measure(p);metrics[bank][name]=mm
                    for k,v in mm.items():np.testing.assert_allclose(v,row['metrics'][bank][name][k],atol=3e-11,rtol=0,err_msg=tid+'/'+bank+'/'+name+'/'+k)
                    np.testing.assert_allclose(candidate,z[bank+'__'+name+'__mean_conditional_confidence_matched'],atol=3e-11,rtol=0)
        recomputed.append(dict(task_id=tid,dataset=task['dataset'],metrics=metrics))
    draw=np.random.default_rng(84092).integers(18,size=(8000,4,18))
    for bank in cfg['banks']:
        for name in cfg['transforms']:
            for metric,ref in s['aggregates'][bank][name].items():
                if metric=='half_variation_fraction_mean':
                    np.testing.assert_allclose(ref,np.mean([r['metrics'][bank][name]['half_variation_fraction'] for r in recomputed],0),atol=3e-11,rtol=0)
                    continue
                vals=np.array([[r['metrics'][bank][name][metric] for r in recomputed if r['dataset']==d] for d in cfg['datasets']])
                boot=np.zeros(8000)
                for j in range(4):boot+=vals[j][draw[:,j]].sum(1)/72
                np.testing.assert_allclose(ref['mean'],np.mean(vals),atol=3e-11,rtol=0)
                np.testing.assert_allclose(ref['CI95'],np.percentile(boot,[2.5,97.5]),atol=3e-11,rtol=0)
                for j,d in enumerate(cfg['datasets']):np.testing.assert_allclose(ref['by_dataset'][d],np.mean(vals[j]),atol=3e-11,rtol=0)
    assert fits==cfg['budget']['ridge_fits']==12240
    seconds=time.monotonic()-start
    total=seconds+m['CPU_prepare_seconds']+m['CPU_analysis_seconds'];assert total<cfg['budget']['CPU_total_seconds']
    result=dict(status='passed',tasks=72,support_assignments=1800,random_partitions_per_task=16,
                independently_replayed_ridge_fits=fits,kernel_eigen_replay=True,max_raw_score_error=maximum,
                metrics_and_bootstrap_replayed=True,confidence_and_class_mass_preserved=True,
                GPU_seconds=0,new_training=0,query_rows_used=0,CPU_audit_seconds=seconds,CPU_total_seconds=total,
                command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__),scope=s['interpretation'])
    write(run/'audit.json',result)
    m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'metadata.json',m)
    s['status']='completed_audited';s['audit']=result;write(run/'summary.json',s)
    print(result,flush=True);signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run');args=parser.parse_args();audit(ROOT/args.run)
