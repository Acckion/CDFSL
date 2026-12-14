"""Independent scalar reconstruction of privileged conditional-scope controls."""
import argparse
import itertools
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

import numpy as np
from run_kd_readout_replication import read,write,sha,timer


def normalize(row):
    center=sum(float(v) for v in row)/5
    v=[float(x)-center for x in row]
    length=max(math.sqrt(sum(x*x for x in v)),1e-12)
    return [x/length for x in v]


def audit(run):
    started=time.monotonic();timer(240)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    from conditional_information_scope import verify
    m=read(run/'metadata.json');verify(run,m)
    assert m['status']=='completed_pending_audit' and read(run/'smoke.json')['status']=='passed'
    assert sha(run/'summary.json')==m['summary_sha256'] and sha(run/'outputs.json')==m['outputs_sha256']
    summary=read(run/'summary.json');cfg=m['config']
    inputs={e['task_id']:e for e in read(run/'inputs.json')};outputs={e['task_id']:e for e in read(run/'outputs.json')}
    episodes={e['task_id']:e for e in summary['episodes']}
    reconstructed=[];predictions_checked=0;invariants_checked=0
    for task in read(run/'tasks.json'):
        tid=task['task_id'];item=inputs[tid];e=episodes[tid]
        with np.load(item['native']) as z:native=z['native_logits'][25:].astype(float)
        with np.load(item['teacher']) as z:teachers=z['folds4'][:,25:].astype(float)
        output=outputs[tid];assert sha(run/output['path'])==output['sha256']
        with np.load(run/output['path']) as z:archive={k:z[k] for k in z.files}
        counts={k:0 for k in e['correct120']};cohorts={str(g):dict(n120=0,REAL_fusion=0,GT_PERM_fusion=0,GT_NATIVE_RANK_fusion=0) for g in range(4)};ties=0
        counts['native']=sum(int(max(range(5),key=lambda j:float(native[i,j]))==i//15) for i in range(75))*120
        for f in range(5):
            for i in range(75):
                y=i//15;n=native[i];t=teachers[f,i];nn=normalize(n);tn=normalize(t)
                other=[j for j in range(5) if j!=y]
                a,b=sorted(range(5),key=lambda j:(-float(n[j]),j))[:2]
                target_correct=max(range(5),key=lambda j:float(t[j]))==y
                counts['teacher']+=int(target_correct)*24
                tie=t[y]==max(t[j] for j in other);ties+=int(tie)
                order=sorted(other,key=lambda j:(-float(n[j]),j))
                ranked=sorted(other,key=lambda j:(-float(t[j]),j))
                variants=[('REAL',0,list(t),list(tn),24)]
                raw=list(t);normal=list(tn)
                if not tie:
                    for dest,src in zip(order,ranked):raw[dest]=float(t[src]);normal[dest]=tn[src]
                variants.append(('GT_NATIVE_RANK',0,raw,normal,24))
                for k,p in enumerate(itertools.permutations(other)):
                    raw=list(t);normal=list(tn)
                    if not tie:
                        for dest,src in zip(other,p):raw[dest]=float(t[src]);normal[dest]=tn[src]
                    variants.append(('GT_PERM',k,raw,normal,1))
                group=2*int(a==y)+int(target_correct);cohorts[str(group)]['n120']+=24
                for c,k,raw,normal,weight in variants:
                    assert raw[y]==float(t[y]) and sorted(raw)==sorted(float(x) for x in t)
                    assert (max(range(5),key=lambda j:raw[j])==y)==target_correct
                    # Sorted probability values and fixed p_y imply identical NLL,Brier,entropy.
                    raw_den=sum(math.exp(4*(x-max(raw))) for x in raw)
                    old_den=sum(math.exp(4*(float(x)-max(t))) for x in t)
                    assert abs(math.exp(4*(raw[y]-max(raw)))/raw_den-math.exp(4*(float(t[y])-max(t)))/old_den)<3e-12
                    assert max(abs(u-v) for u,v in zip(normalize(raw),normal))<3e-12
                    mixed=[u+v for u,v in zip(nn,normal)]
                    pred=max(range(5),key=lambda j:mixed[j]);pair=b if mixed[b]>mixed[a] else a
                    for policy,value in [('fusion',pred),('pair',pair)]:
                        saved=archive[f'{f}_{c}_{policy}'];stored=int(saved[k,i] if c=='GT_PERM' else saved[i])
                        assert value==stored
                        counts[f'{c}_{policy}']+=weight*int(value==y);predictions_checked+=1
                    cohorts[str(group)][f'{c}_fusion']+=weight*int(pred==y);invariants_checked+=1
        assert counts==e['correct120'] and cohorts==e['cohort_counts120'] and ties==e['frozen_trueclass_boundary_ties']
        reconstructed.append(dict(dataset=task['dataset'],episode_id=task['episode_id'],counts=counts))
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(18,size=(8000,4,18))
    arrays={k:np.array([[e['counts'][k] for e in reconstructed if e['dataset']==d] for d in cfg['datasets']],float)*100/(75*120) for k in reconstructed[0]['counts']}
    def check(v,rec):
        boot=[]
        for sample in draws:
            boot.append(sum(sum(float(v[d,j]) for j in sample[d]) for d in range(4))/(4*18))
        np.testing.assert_allclose(float(v.mean()),rec['mean_pp'],rtol=0,atol=1e-11)
        np.testing.assert_allclose(np.quantile(boot,[.025,.975]),rec['descriptive_CI95_pp'],rtol=0,atol=1e-11)
        for d,name in enumerate(cfg['datasets']):assert abs(float(v[d].mean())-rec['by_dataset_pp'][name])<1e-11
    for k,v in arrays.items():check(v,summary['accuracy'][k])
    for pol in ['fusion','pair']:
        for c in ['GT_PERM','GT_NATIVE_RANK']:
            key=f'REAL_{pol}_minus_{c}_{pol}';check(arrays[f'REAL_{pol}']-arrays[f'{c}_{pol}'],summary['comparisons'][key])
    for d in cfg['datasets']:
        for k in arrays:
            v=np.mean([e['counts'][k] for e in reconstructed if e['dataset']==d and e['episode_id'] in [2,3]])*100/(75*120)
            assert abs(v-summary['nested8_descriptive_by_dataset_pp'][d][k])<1e-11
    gate=all(v['mean_pp']>=.5 and v['descriptive_CI95_pp'][0]>0 and sum(x>0 for x in v['by_dataset_pp'].values())>=2 for v in summary['primary'].values())
    assert gate==summary['conditional_component_opportunity_gate']
    report=dict(status='passed',tasks=72,query_assignments=5400,teacher_policy_predictions_checked=predictions_checked,
                scalar_counterfactual_invariants_checked=invariants_checked,per_episode_counts_and_cohorts_verified=True,
                independently_accumulated_intervals=True,query_label_dependence_declared=True,
                GPU_seconds=0,CPU_audit_seconds=time.monotonic()-started,
                peak_CPU_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
                command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__))
    assert report['peak_CPU_RSS_GiB']<=cfg['budget']['memory_GiB']
    write(run/'audit.json',report);m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'metadata.json',m)
    signal.setitimer(signal.ITIMER_REAL,0);print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
