"""Independent per-query reconstruction of the retrospective overlap diagnostic."""
import argparse
from pathlib import Path
import signal
import sys
import time

import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha, timer

GROUPS=['J_correct_T_correct','J_correct_T_wrong','J_wrong_T_correct','J_wrong_T_wrong']
FIELDS=['correct','rescued','broken','teacher_wrong_prediction','switch_to_teacher_wrong']


def rows(p):
    import json
    return [json.loads(s) for s in p.read_text().splitlines()]


def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];timer(cfg['budget']['CPU_audit_max_seconds'])
    assert m['status']=='completed_pending_audit'
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/'source'/p)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifacts'].items():assert sha(run/p)==h
    tasks=read(run/'tasks.json');rr=read(run/'records.json');out={r['task_id']:r for r in read(run/'outputs.json')}
    assert len(tasks)==len(rr)==72 and [t['task_id'] for t in tasks]==[r['task_id'] for r in rr]
    assert all(sum(t['dataset']==d for t in tasks)==18 for d in cfg['datasets'])
    cuts=read(run/'margin_cuts.json');summary=read(run/'summary.json')
    assert rr==summary['episodes'];preds={};maxerror=0.;by_dataset={d:[] for d in cfg['datasets']}
    kd,raw,teacher=[ROOT/cfg[k] for k in ['KD_run','RAW_run','teacher_run']]
    kr={(r['task_id'],r['condition']):r for r in rows(kd/'full_conditions.jsonl')}
    wr={(r['task_id'],r['condition']):r for r in rows(raw/'full_conditions.jsonl')}
    for t in tasks:
        tid=t['task_id'];o=out[tid];assert sha(run/o['path'])==o['sha256']
        with np.load(run/o['path']) as saved:
            zz={c:saved[c].copy() for c in cfg['conditions']};bins=saved['bins'].copy()
        with np.load(teacher/'scores'/(tid+'.npz')) as z:
            for c,k in [('joint','native'),('teacher','V_ridge'),('fusion','J_V_ridge')]:np.testing.assert_array_equal(zz[c],z[k])
        for c,k in cfg['archived_KD_conditions'].items():
            with np.load(kd/kr[tid,k]['output']) as z:np.testing.assert_array_equal(zz[c],z['logits'][25:])
        for c in ['RAW_full','RAW_flat']:
            with np.load(raw/wr[tid,c]['output']) as z:np.testing.assert_array_equal(zz[c],z['logits'][25:])
        with np.load(teacher/'features'/(tid+'.npz')) as z:x=z['V'].astype(float)
        x/=np.linalg.norm(x,axis=1,keepdims=True);mu=x[:25].mean(0);rms=np.linalg.norm(x[:25]-mu)/5
        a=(x[:25]-mu)/rms;u,s,v=np.linalg.svd(a,full_matrices=False)
        w=(v.T*(s/(s*s+1)))@u.T@(np.eye(5)[np.repeat(np.arange(5),5)]-.2)
        expected=(x[25:]-mu)/rms@w+.2
        err=float(np.max(np.abs(expected-zz['teacher'])));maxerror=max(maxerror,err)
        np.testing.assert_allclose(expected,zz['teacher'],atol=1e-11,rtol=0)
        def unit(z):
            z=np.asarray(z,dtype=np.float64)
            z=z-z.mean(1,keepdims=True)
            return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
        np.testing.assert_allclose(zz['fusion'],(unit(zz['joint'])+unit(zz['teacher']))/2,atol=1e-12,rtol=0)
        margins=np.sort(zz['joint'].astype(float),axis=1);margins=margins[:,-1]-margins[:,-2]
        by_dataset[t['dataset']].extend(margins)
        independent_bins=np.array([sum(value>=cut for cut in cuts[t['dataset']]) for value in margins])
        np.testing.assert_array_equal(bins,independent_bins)
        preds[tid]={c:np.argmax(zz[c],axis=1) for c in cfg['conditions']}
        preds[tid]['bins']=bins
    for d in cfg['datasets']:np.testing.assert_allclose(cuts[d],np.percentile(by_dataset[d],[25,50,75]),atol=0,rtol=0)
    kt=np.load(kd/'teacher_targets.npz');wt=np.load(raw/'teacher_targets.npz');y=np.repeat(np.arange(5),5)
    for t in tasks:
        tid=t['task_id']
        for values,left,right in [(kt,'Qwen','Qwen_flat'),(wt,'RAW_full','RAW_flat')]:
            p,f=values[tid+'__'+left],values[tid+'__'+right]
            np.testing.assert_array_equal(p[np.arange(25),y],f[np.arange(25),y])
            np.testing.assert_allclose((p*(1-np.eye(5)[y])).sum(1),(f*(1-np.eye(5)[y])).sum(1),atol=3e-16,rtol=0)
        np.testing.assert_array_equal(np.sort(kt[tid+'__Qwen'],axis=1),np.sort(kt[tid+'__Qwen_permuted'],axis=1))
    independent=[]
    for rec,t in zip(rr,tasks):
        tid=t['task_id'];pp=preds[tid]
        counts={g:dict(opportunities=0,methods={c:{f:0 for f in FIELDS} for c in cfg['conditions']}) for g in GROUPS}
        bins={(b,g):dict(opportunities=0,methods={c:{f:0 for f in FIELDS} for c in cfg['conditions']}) for b in range(4) for g in GROUPS[:2]}
        total={c:0 for c in cfg['conditions']}
        for i in range(75):
            truth=i//15;j,tgood=pp['joint'][i]==truth,pp['teacher'][i]==truth
            g=GROUPS[(0 if j else 2)+(0 if tgood else 1)]
            cells=[counts[g]]+([bins[int(pp['bins'][i]),g]] if j else [])
            for cell in cells:cell['opportunities']+=1
            for c in cfg['conditions']:
                good=pp[c][i]==truth;eqteacher=not tgood and pp[c][i]==pp['teacher'][i]
                vv=dict(correct=good,rescued=good and not j,broken=not good and j,teacher_wrong_prediction=eqteacher,
                        switch_to_teacher_wrong=eqteacher and pp[c][i]!=pp['joint'][i])
                for cell in cells:
                    for f,v in vv.items():cell['methods'][c][f]+=int(v)
                total[c]+=int(good)
        assert counts==rec['groups'] and total==rec['correct'] and sum(x['opportunities'] for x in counts.values())==75
        for s in rec['strata']:
            assert dict(opportunities=s['opportunities'],methods=s['methods'])==bins[s['bin'],s['group']]
        for c in cfg['conditions']:
            assert sum(counts[g]['methods'][c]['correct']-counts[g]['methods']['joint']['correct'] for g in GROUPS)==total[c]-total['joint']
        independent.append(dict(task_id=tid,dataset=t['dataset'],groups=counts,correct=total,bins=bins))
    ds=cfg['datasets'];draw=np.random.default_rng(cfg['statistics']['seed']).integers(0,18,size=(8000,4,18))
    expected_specs={('net__'+c+'__'+g):(c,'joint',g,'correct') for c in cfg['conditions'] for g in GROUPS}
    expected_specs.update({('teacher_error_switch__'+a+'__minus__'+b):(a,b,GROUPS[1],'switch_to_teacher_wrong') for a,b in cfg['statistics']['focus_contrasts']})
    assert set(summary['statistics'])==set(expected_specs)
    for key,(left,right,g,f) in expected_specs.items():
        v=np.array([[r['groups'][g]['methods'][left][f]-r['groups'][g]['methods'][right][f] for r in independent if r['dataset']==d] for d in ds],float)
        boot=np.array([np.take(v[j],draw[:,j]).mean(1) for j in range(4)]).mean(0)*100/75
        saved=summary['statistics'][key]
        np.testing.assert_allclose(saved['mean_pp'],np.mean(v)*100/75,atol=1e-12,rtol=0)
        np.testing.assert_allclose(saved['CI95_pp'],np.percentile(boot,[2.5,97.5]),atol=1e-12,rtol=0)
        for j,d in enumerate(ds):np.testing.assert_allclose(saved['by_dataset_pp'][d],v[j].mean()*100/75,atol=1e-12,rtol=0)
    for c in cfg['conditions']:
        np.testing.assert_allclose(summary['accuracy'][c],sum(r['correct'][c] for r in independent)/54,atol=1e-12,rtol=0)
    for d in ds:
        group=[r for r in independent if r['dataset']==d]
        for g in GROUPS:
            saved=summary['group_totals'][d][g];n=sum(r['groups'][g]['opportunities'] for r in group);assert saved['opportunities']==n
            for c in cfg['conditions']:
                vals={f:sum(r['groups'][g]['methods'][c][f] for r in group) for f in FIELDS}
                assert vals=={f:saved['methods'][c][f] for f in FIELDS}
                rate=100*(n-vals['correct'])/n if n else None
                assert rate==saved['methods'][c]['conditional_error_percent']
        n={(b,g):sum(r['bins'][b,g]['opportunities'] for r in group) for b in range(4) for g in GROUPS[:2]}
        valid=[b for b in range(4) if min(n[b,g] for g in GROUPS[:2])>=5]
        saved=summary['margin_standardized'][d];assert saved['eligible_bins']==valid
        assert saved['eligible_joint_correct_assignments']==sum(n[b,g] for b in valid for g in GROUPS[:2])
        assert saved['total_joint_correct_assignments']==sum(n.values())
        for left,right in cfg['statistics']['focus_contrasts']:
            values=[]
            for b in valid:
                rate={g:sum(r['bins'][b,g]['methods'][left]['broken']-r['bins'][b,g]['methods'][right]['broken'] for r in group)/n[b,g] for g in GROUPS[:2]}
                values.append(rate[GROUPS[1]]-rate[GROUPS[0]])
            expected=float(np.mean(values))*100 if values else None
            actual=saved['contrasts'][left+'__minus__'+right]
            if expected is None:assert actual is None
            else:np.testing.assert_allclose(expected,actual,atol=1e-12,rtol=0)
    elapsed=time.monotonic()-start;measured=elapsed+m['CPU_analysis_seconds']
    cpu=measured+m.get('failed_audit_seconds_upper_bound',0.)
    assert cpu<=cfg['budget']['CPU_total_seconds']
    report=dict(status='passed',tasks=72,query_assignments=5400,independent_teacher_SVDs=72,max_teacher_score_error=maxerror,
                source_scores_exact=True,rowwise_counts_and_additivity=True,margin_strata_replayed=True,matched_target_invariants=True,
                statistics_replayed=True,GPU_seconds=0,new_neural_fits=0,CPU_audit_seconds=elapsed,
                CPU_measured_analysis_and_successful_audit_seconds=measured,CPU_total_seconds_upper_bound=cpu,
                failed_audit_seconds_upper_bound=m.get('failed_audit_seconds_upper_bound',0.),
                command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__),
                scope='Retrospective outcome characterization on known development tasks,not a causal teacher-error injection,forgetting experiment or independent confirmation.')
    write(run/'audit.json',report);m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'metadata.json',m)
    summary['status']='completed_audited';write(run/'summary.json',summary);signal.setitimer(signal.ITIMER_REAL,0)
    import json
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);args=p.parse_args();audit(args.run.resolve())
