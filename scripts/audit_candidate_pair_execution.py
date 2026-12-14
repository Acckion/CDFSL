"""Scalar policy/decomposition and independently accumulated bootstrap audit."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np
from run_kd_readout_replication import read,write,sha,timer


def normalized(row):
    mean=sum(float(v) for v in row)/5
    x=[float(v)-mean for v in row];norm=max(math.sqrt(sum(v*v for v in x)),1e-12)
    return [v/norm for v in x]


def scalar(native,second):
    a,b=sorted(range(5),key=lambda j:(-float(native[j]),j))[:2]
    nn,ss=normalized(native),normalized(second);f=[u+v for u,v in zip(nn,ss)]
    return [a,b],dict(full=max(range(5),key=lambda j:float(second[j])),
        pair=b if second[b]>second[a] else a,mean=max(range(5),key=lambda j:f[j]),mean_pair=b if f[b]>f[a] else a)


def audit(run):
    started=time.monotonic();timer(240);assert os.environ['CUDA_VISIBLE_DEVICES']==''
    from candidate_pair_execution import check
    m=read(run/'metadata.json');check(run,m)
    assert m['status']=='completed_pending_audit' and read(run/'smoke.json')['status']=='passed'
    assert sha(run/'summary.json')==m['summary_sha256'] and sha(run/'outputs.json')==m['outputs_sha256']
    summary=read(run/'summary.json');tasks=read(run/'tasks.json');inputs={r['task_id']:r for r in read(run/'inputs.json')}
    outs={r['task_id']:r for r in read(run/'outputs.json')};episodes={e['task_id']:e for e in summary['episodes']}
    task_counts=[];teacher_counts=[];coverages=[];policies_count=0
    for task in tasks:
        tid=task['task_id'];data={}
        for name,item in inputs[tid]['items'].items():
            assert sha(item['path'])==item['sha256']
            with np.load(item['path']) as z:data[name]=z[item['key']].astype(float)
        rec=outs[tid];assert sha(run/rec['path'])==rec['sha256']
        archive=np.load(run/rec['path']);e=episodes[tid]
        got={'native':[]};decomp={};group_actions={}
        for c in ['original','shuffle','confidence','seed']:
            for policy in ['full','pair','mean','mean_pair']:got[c+'__'+policy]=[]
            decomp[c]={k:0 for k in e['decomposition'][c]}
            group_actions[c]={str(g):dict(n=0,pair_flips_to_runnerup=0,flip_corrects_native=0,flip_breaks_native=0) for g in range(3)}
        teacher_by_policy={k:[] for k in ['full','pair','mean','mean_pair']};coverage=ties=0
        for i in range(75):
            y=i//15;native=data['native'][25+i]
            ab=sorted(range(5),key=lambda j:(-float(native[j]),j))[:2];a,b=ab
            assert archive['pair'][i].tolist()==ab;got['native'].append(a)
            coverage+=int(y in ab);ties+=int(native[a]==native[b])
            votes=[]
            for f in range(5):
                _,pred=scalar(native,data['teacher'][f,25+i]);votes.append(pred['pair']==b)
                assert archive['teacher_pair'][f,i]==pred['pair']
                for k,v in pred.items():
                    if len(teacher_by_policy[k])<5:teacher_by_policy[k].append(0)
                    teacher_by_policy[k][f]+=int(v==y)
            group=1 if all(votes) else 0 if not any(votes) else 2
            assert archive['teacher_vote_groups'][i]==group
            for c in ['original','shuffle','confidence','seed']:
                s=data[c][25+i];pair,pp=scalar(native,s);assert pair==ab
                for policy,pred in pp.items():
                    key=c+'__'+policy;got[key].append(pred);assert archive[key][i]==pred;policies_count+=1
                full,chosen=pp['full'],pp['pair'];d=decomp[c]
                if a==y and full!=y:
                    d['full_breaks']+=1
                    if full==b:d['runnerup_wins']+=1
                    elif chosen==a:
                        d['outside_pair_keeps_native']+=1
                        if s[full]>max(s[a],s[b]):d['strict_outside_pair_rescues']+=1
                        else:d['outside_pair_tie_rescues']+=1
                    else:d['outside_pair_selects_runnerup']+=1
                d['pair_rescues_full']+=int(chosen==y and full!=y)
                d['pair_breaks_full']+=int(full==y and chosen!=y)
                d['full_corrections_lost_outside_pair']+=int(a!=y and full==y and chosen!=y and y!=b)
                d['full_corrections_lost_pair_tie']+=int(a!=y and full==y and chosen!=y and y==b)
                d['pair_student_score_ties']+=int(s[a]==s[b])
                g=group_actions[c][str(group)];g['n']+=1
                g['pair_flips_to_runnerup']+=int(chosen==b)
                g['flip_corrects_native']+=int(chosen==b and y==b)
                g['flip_breaks_native']+=int(chosen==b and y==a)
        assert decomp==e['decomposition'] and group_actions==e['teacher_vote_student_actions']
        counts={k:sum(v==i//15 for i,v in enumerate(pred)) for k,pred in got.items()};assert counts==e['counts']
        expected={k:sum(v)/5 for k,v in teacher_by_policy.items()};assert expected==e['teacher_expected_by_policy']
        assert expected['pair']==e['teacher_expected_pair_correct'] and coverage==e['native_trueclass_in_pair'] and ties==e['native_top1_ties']
        task_counts.append(dict(dataset=task['dataset'],counts=counts));teacher_counts.append(dict(dataset=task['dataset'],counts=expected));coverages.append(dict(dataset=task['dataset'],n=coverage))
    cfg=m['config'];datasets=cfg['datasets'];draws=np.random.default_rng(cfg['statistics']['seed']).integers(2,size=(8000,4,2))
    def array(key):return np.array([[e['counts'][key] for e in task_counts if e['dataset']==d] for d in datasets],float)*100/75
    def verify(v,record):
        boot=[]
        for sample in draws:
            total=0.
            for domain in range(4):
                total+=v[domain,int(sample[domain,0])]+v[domain,int(sample[domain,1])]
            boot.append(total/8)
        np.testing.assert_allclose(record['mean_pp'],sum(float(x) for x in v.flat)/8,atol=1e-12,rtol=0)
        np.testing.assert_allclose(record['descriptive_CI95_pp'],np.quantile(boot,[.025,.975]),atol=1e-12,rtol=0)
        for j,d in enumerate(datasets):assert abs(record['by_dataset_pp'][d]-sum(v[j])/2)<1e-12
    for key,r in summary['accuracy'].items():verify(array(key),r)
    contrasts={'original_pair_minus_original_full_pp':array('original__pair')-array('original__full'),
        'original_pair_minus_native_pp':array('original__pair')-array('native'),
        'original_pair_minus_shuffle_pair_pp':array('original__pair')-array('shuffle__pair'),
        'original_pair_minus_seed_pair_pp':array('original__pair')-array('seed__pair')}
    for k,v in contrasts.items():verify(v,summary['primary'][k])
    for c in ['original','shuffle','confidence','seed']:
        a=array(c+'__pair')-array(c+'__full');b=array(c+'__mean_pair')-array(c+'__mean')
        for k,v in [('scope_second',a),('scope_after_fusion',b),('interaction',b-a)]:verify(v,summary['scope_fusion_factorial'][c][k])
    for key,r in summary['teacher_reference_by_policy'].items():
        v=np.array([[e['counts'][key] for e in teacher_counts if e['dataset']==d] for d in datasets])*100/75;verify(v,r)
    v=np.array([[e['n'] for e in coverages if e['dataset']==d] for d in datasets])*100/75;verify(v,summary['native_top2_oracle_coverage'])
    verify(np.array([[e['counts']['pair'] for e in teacher_counts if e['dataset']==d] for d in datasets])*100/75,summary['teacher_pair_reference'])
    result=dict(status='passed',tasks=8,query_assignments=600,scalar_student_policy_predictions_checked=policies_count,
        teacher_policy_predictions_checked=8*75*5*4,all_break_partitions_and_teacher_vote_actions_checked=True,
        strict_dominance_and_ties_separated=True,all_statistics_independently_accumulated=True,
        GPU_seconds=0,CPU_seconds=time.monotonic()-started,command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__))
    write(run/'audit.json',result);m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'metadata.json',m)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(audit=result,accuracy=summary['accuracy'],primary=summary['primary'],decomposition=summary['decomposition'],teacher_reference=summary['teacher_reference_by_policy']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);audit(p.parse_args().run.resolve())
