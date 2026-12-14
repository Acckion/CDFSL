"""Independent support-fold SVD/proper-score audit. No query labels or neural fit."""
import argparse
import json
import signal
import sys
import time

import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha


def reconstruct(raw):
    x=np.array(raw,dtype=np.float64); x/=np.sqrt(np.einsum('ij,ij->i',x,x))[:,None]
    out=np.empty((25,5))
    for fold in range(5):
        held=[5*c+fold for c in range(5)]; train=[j for j in range(25) if j not in held]
        a=x[train]; center=a.sum(0)/20; centered=a-center; rms=np.linalg.norm(centered)/np.sqrt(20)
        u,sv,vh=np.linalg.svd(centered/rms,full_matrices=False)
        beta=vh.T@((sv/(sv*sv+.8))[:,None]*(u.T@(np.eye(5)[np.array(train)//5]-.2)))
        out[held]=(x[held]-center)/rms@beta+.2
    return out


def audit(run):
    started=time.monotonic(); m=read(run/'metadata.json'); cfg=m['config']; assert m['status']=='completed_pending_audit'
    def stop(*_): raise TimeoutError('Fixed confidence audit cap')
    signal.signal(signal.SIGALRM,stop); signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_seconds'])
    for p,h in m['source_hashes'].items(): assert sha(ROOT/p)==sha(run/'source'/p)==h
    for p,h in m['parent_hashes'].items(): assert sha(p)==h
    for p,h in m['artifact_hashes'].items(): assert sha(run/p)==h
    assert sha(run/'records.json')==m['records_sha256']
    result=read(run/'summary.json'); tasks=read(run/'tasks.json'); inputs={(r['task_id'],r['bank']):r for r in read(run/'inputs.json')}; recs={r['task_id']:r for r in read(run/'records.json')}
    assert [r['task_id'] for r in result['episodes']]==[t['task_id'] for t in tasks] and len(tasks)==72
    assert all(sum(t['dataset']==d for t in tasks)==18 for d in cfg['datasets'])
    all_metrics={}; score_error=target_error=0.; fits=0
    source=ROOT/cfg['source_run']
    with np.load(source/'teacher_targets.npz') as old:
        for t,e in zip(tasks,result['episodes']):
            tid=t['task_id']; rec=recs[tid]; assert sha(run/rec['path'])==rec['sha256']; all_metrics[tid]={}
            with np.load(run/rec['path']) as saved:
                for bank in cfg['banks']:
                    entry=inputs[tid,bank]
                    assert entry['rows']==list(range(25)) and sha(entry['path'])==entry['sha256']
                    with np.load(entry['path']) as z: raw=reconstruct(z[entry['key']][:25])
                    fits+=5; score_error=max(score_error,float(np.max(abs(raw-saved[bank+'__raw'])))); assert score_error<1e-11
                    r=raw-raw.sum(1,keepdims=True)/5; strength=np.sqrt(np.einsum('ij,ij->i',r,r)); order=sorted(range(25),key=lambda i:(strength[i],i)); groups={'all':list(range(25)),'lowest6':order[:6],'highest6':order[-6:]}
                    np.testing.assert_allclose(strength,saved[bank+'__strength'],atol=1e-11,rtol=0)
                    all_metrics[tid][bank]={}; predictions=[]
                    for tr,z in [('NORM4',r*4/strength[:,None]),('RAW4',r*4)]:
                        maximum=z.max(1); denom=np.exp(z-maximum[:,None]).sum(1); lp=z-maximum[:,None]-np.log(denom)[:,None]; p=np.exp(lp)
                        np.testing.assert_allclose(p,saved[bank+'__'+tr],atol=1e-11,rtol=0); np.testing.assert_allclose(lp,saved[bank+'__'+tr+'__logprob'],atol=1e-10,rtol=0)
                        pred=np.argmax(p,axis=1); predictions.append(pred)
                        if tr=='NORM4': target_error=max(target_error,float(np.max(abs(p-old[tid+'__'+bank])))); assert target_error<1e-11
                        all_metrics[tid][bank][tr]={}
                        for group,idx in groups.items():
                            nll=[]; brier=[]; conf=[]; truep=[]; correct=[]; wrong_conf=[]; high=0
                            for i in idx:
                                y=i//5; c=int(pred[i]==y); pp=float(max(p[i])); nll.append(-float(lp[i,y])); brier.append(sum(float(p[i,j]-(j==y))**2 for j in range(5))); conf.append(pp); truep.append(float(p[i,y])); correct.append(c)
                                if not c: wrong_conf.append(pp); high+=int(pp>=.8)
                            mm=dict(n=len(idx),accuracy=sum(correct)/len(idx),NLL=sum(nll)/len(idx),Brier=sum(brier)/len(idx),mean_confidence=sum(conf)/len(idx),confidence_minus_accuracy=(sum(conf)-sum(correct))/len(idx),mean_true_probability=sum(truep)/len(idx),wrong_count=len(wrong_conf),wrong_confidence_sum=sum(wrong_conf),wrong_high_confidence_count=high)
                            for key,value in mm.items(): np.testing.assert_allclose(value,e['metrics'][bank][tr][group][key],atol=1e-10,rtol=0)
                            all_metrics[tid][bank][tr][group]=mm
                    np.testing.assert_array_equal(*predictions)
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(18,size=(8000,4,18))
    for bank,section in [('Qwen','primary'),('CLIP','CLIP_secondary')]:
        for metric in ['NLL','Brier']:
            v=np.array([[all_metrics[t['task_id']][bank]['NORM4']['all'][metric]-all_metrics[t['task_id']][bank]['RAW4']['all'][metric] for t in tasks if t['dataset']==ds] for ds in cfg['datasets']]); boot=np.array([np.take(v[i],draws[:,i]).mean(1) for i in range(4)]).mean(0); stored=result[section][metric]
            np.testing.assert_allclose(v.mean(),stored['mean'],atol=1e-10,rtol=0); np.testing.assert_allclose(np.percentile(boot,[1.25,98.75]),stored['CI97_5'],atol=1e-10,rtol=0); np.testing.assert_allclose(np.percentile(boot,[2.5,97.5]),stored['descriptive_CI95'],atol=1e-10,rtol=0)
            for i,ds in enumerate(cfg['datasets']): np.testing.assert_allclose(v[i].mean(),stored['by_dataset'][ds],atol=1e-10,rtol=0)
    for bank in cfg['banks']:
        for tr in ['NORM4','RAW4']:
            for group in ['all','lowest6','highest6']:
                for ds in ['macro']+cfg['datasets']:
                    mm=[all_metrics[t['task_id']][bank][tr][group] for t in tasks if ds=='macro' or t['dataset']==ds]; stored=result['aggregates'][bank][tr][group][ds]
                    for key in ['accuracy','NLL','Brier','mean_confidence','confidence_minus_accuracy','mean_true_probability']: np.testing.assert_allclose(np.mean([x[key] for x in mm]),stored[key],atol=1e-10,rtol=0)
                    for key in ['n','wrong_count','wrong_high_confidence_count']: assert sum(x[key] for x in mm)==stored[key]
                    wrong=sum(x['wrong_count'] for x in mm)
                    if wrong: np.testing.assert_allclose(sum(x['wrong_confidence_sum'] for x in mm)/wrong,stored['mean_confidence_on_wrong'],atol=1e-10,rtol=0)
                    else: assert stored['mean_confidence_on_wrong'] is None
    elapsed=time.monotonic()-started; total=m['CPU_prepare_seconds']+m['CPU_analysis_seconds']+elapsed; assert fits==720 and total<=cfg['budget']['CPU_total_seconds']
    report=dict(status='passed',independent_support_fold_SVDs=fits,max_raw_score_error=score_error,max_archived_target_error=target_error,probabilities_ranks_proper_scores_groups_and_intervals_replayed=True,query_labels_used=0,GPU_seconds=0,new_neural_fits=0,CPU_audit_seconds=elapsed,CPU_total_seconds=total,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],scope='Frozen held-out-support supervision confidence only; no student intervention or query-accuracy confirmation.')
    write(run/'audit.json',report); m.update(status='completed_audited',audit_sha256=sha(run/'audit.json')); write(run/'metadata.json',m); result['status']='completed_audited'; write(run/'summary.json',result); signal.setitimer(signal.ITIMER_REAL,0); print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--run',type=__import__('pathlib').Path,required=True); audit(parser.parse_args().run.resolve())
