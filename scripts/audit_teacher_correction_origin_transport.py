"""Independent score reconstruction and scalar-event audit of cached origins."""
import argparse
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha, timer

METHODS=['initial','ridge','joint','teacher','joint_teacher','joint_initial','joint_ridge','initial_teacher','ridge_teacher','X13']
STRATA=['both_wrong','acquired','lost','retained']


def direction(x):
    a=(x-np.mean(x,axis=-1,keepdims=True)).astype(np.float64)
    return a/np.sqrt(np.einsum('ij,ij->i',a,a))[:,None]


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run;start=time.monotonic();timer(120)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    reg=read(run/'registration.json');cfg=reg['config'];result=read(run/'summary.json');tasks=read(run/'tasks.json')
    write(run/'audit_registration.json',dict(command=[sys.executable,*sys.argv],source_sha256=sha(__file__),summary_sha256=sha(run/'summary.json'),predictions_sha256=sha(run/'predictions.npz')))
    shutil.copy2(__file__,run/'source'/Path(__file__).name)
    for p,h in reg['source_hashes'].items():assert sha(p)==sha(run/'source'/Path(p).name)==h
    for p,h in reg['input_hashes'].items():assert sha(p)==h
    mark=read(run/'predictions_frozen_before_outcomes.json');assert mark['predictions_sha256']==sha(run/'predictions.npz') and mark['tasks_sha256']==sha(run/'tasks.json')
    source=ROOT/cfg['source_run'];feature=ROOT/cfg['target_feature_run'];profile=ROOT/cfg['target_profile_run'];riskrun=ROOT/cfg['target_risk_run']
    st={t['task_id']:t for t in read(source/'tasks.json')};tt={t['task_id']:t for t in read(feature/'tasks.json')}
    with np.load(source/'predictions.npz') as z:sb={k:z[k] for k in z.files}
    with np.load(profile/'profiles_and_scores.npz') as z:tb={k:z[k] for k in z.files}
    with np.load(riskrun/'predictions.npz') as z:rb={k:z[k] for k in z.files}
    with np.load(run/'predictions.npz') as z:bank={k:z[k] for k in z.files}
    independently_counted=[];assignments=0;cells=0
    for task,saved in zip(tasks,result['episodes']):
        k=task['key'];old=task['task_id'];n=task['nq'];assert saved['key']==k
        if task['source']:
            assert old in st and task['image_keys']==[f'miniImageNet:validation:{i}' for i in st[old]['array_ids'][25:]]
            scores={r:sb[old+'__'+r+'__logits'][25:] for r in ['initial','ridge','joint']};tp=sb[old+'__teacher'][25:];p3=sb[old+'__joint__X_class__risk'][25:]
        else:
            t=tt[old];assert task['image_keys']==t['image_keys'][25:] and task['cohort']==t['dataset']
            assert sha(t['cached']['output'])==t['cached']['output_sha256']
            with np.load(t['cached']['output']) as z:initial=z['initial_logits'][25:].copy();joint=z['native_logits'][25:].copy()
            np.testing.assert_array_equal(joint,tb[old+'__native_logits'][25:])
            scores=dict(initial=initial,joint=tb[old+'__native_logits'][25:],ridge=tb[old+'__frozen_full_logits'][25:])
            logits=tb[old+'__teacher_logits'][:,25:];e=np.exp(logits-np.max(logits,axis=2,keepdims=True));tp=np.mean(e/e.sum(axis=2,keepdims=True),axis=0)
            r,c=rb[old+'__target_joint__X_class'].T;p3=np.stack([1-r,r*c,r*(1-c)],axis=1)
        for name,score in scores.items():np.testing.assert_array_equal(score,bank[k+'__scores_'+name])
        np.testing.assert_allclose(tp,bank[k+'__teacher_probability'],atol=1e-14,rtol=0)
        np.testing.assert_allclose(p3,bank[k+'__risk'],atol=1e-14,rtol=0);np.testing.assert_allclose(p3.sum(1),1,atol=1e-14,rtol=0)
        dirs={name:direction(score) for name,score in scores.items()};dirs['teacher']=direction(np.log(tp))
        pred={name:score.argmax(1) for name,score in scores.items()};pred['teacher']=tp.argmax(1)
        for a,b in [('joint','teacher'),('joint','initial'),('joint','ridge'),('initial','teacher'),('ridge','teacher')]:pred[a+'_'+b]=(dirs[a]+dirs[b]).argmax(1)
        pred['X13']=np.where(p3[:,1]>p3[:,0],pred['joint_teacher'],pred['joint'])
        for name,value in pred.items():np.testing.assert_array_equal(value,bank[k+'__'+name]);cells+=1
        counts={name:0 for name in METHODS};strata={ref:{name:dict(n=0,teacher_changes=0,X13_Brier_sum=0.,predicted_rescue_sum=0.,predicted_break_sum=0.,methods={m:dict(rescues=0,breaks=0,accepted=0,correct=0) for m in ['joint_teacher','joint_initial','joint_ridge','X13']}) for name in STRATA} for ref in ['initial','ridge']}
        comp={name:0 for name in saved['complementary']}
        for i in range(n):
            y=i//(n//5);j=int(pred['joint'][i]);f=int(pred['joint_teacher'][i]);jc=j==y;fc=f==y
            for name in METHODS:counts[name]+=int(pred[name][i]==y)
            for ref in ['initial','ridge']:
                rc=int(pred[ref][i])==y;state=('retained' if jc else 'lost') if rc else ('acquired' if jc else 'both_wrong');v=strata[ref][state];v['n']+=1
                if j!=f:
                    v['teacher_changes']+=1;target=0 if jc else (1 if fc else 2)
                    v['X13_Brier_sum']+=sum((float(p3[i,q])-int(q==target))**2 for q in range(3))
                    v['predicted_rescue_sum']+=float(p3[i,1]);v['predicted_break_sum']+=float(p3[i,0])
                for method,m in v['methods'].items():
                    a=int(pred[method][i]);m['rescues']+=int((not jc) and a==y);m['breaks']+=int(jc and a!=y);m['accepted']+=int(a!=j);m['correct']+=int(a==y)
            rescue=(not jc) and fc;comp['teacher_rescues']+=int(rescue)
            comp['teacher_rescues_missed_by_both_individual_priors']+=int(rescue and pred['initial'][i]!=y and pred['ridge'][i]!=y)
            comp['teacher_rescues_missed_by_both_prior_fusions']+=int(rescue and pred['joint_initial'][i]!=y and pred['joint_ridge'][i]!=y)
            comp['joint_positive_flips']+=int(pred['initial'][i]!=y and jc);comp['joint_negative_flips']+=int(pred['initial'][i]==y and not jc)
        assert counts==saved['correct'] and comp==saved['complementary']
        for ref in strata:
            for name,v in strata[ref].items():
                oldv=saved['strata'][ref][name]
                for field in ['n','teacher_changes','X13_Brier_sum','predicted_rescue_sum','predicted_break_sum']:assert abs(v[field]-oldv[field])<1e-9
                assert v['methods']==oldv['methods']
        independently_counted.append(dict(**task,correct=counts,strata=strata,complementary=comp));assignments+=n
    assert len(tasks)==112 and assignments==6800 and cells==1120
    groups={}
    for name,g in result['aggregate'].items():
        rows=[r for r in independently_counted if (r['source'] if name=='source' else (not r['source'] if name=='target_all' else r['cohort']==name))];groups[name]=rows
        assert len(rows)==g['tasks'] and sum(r['nq'] for r in rows)==g['n'];assert len({q for r in rows for q in r['image_keys']})==g['unique_query_images']
        for method in METHODS:assert sum(r['correct'][method] for r in rows)==g['correct'][method]
        for ref in ['initial','ridge']:
            for state in STRATA:
                saved=g['strata'][ref][state]
                for field in ['n','teacher_changes','X13_Brier_sum','predicted_rescue_sum','predicted_break_sum']:assert abs(sum(r['strata'][ref][state][field] for r in rows)-saved[field])<1e-8
                for method,m in saved['methods'].items():
                    for field in ['rescues','breaks','accepted','correct']:assert sum(r['strata'][ref][state]['methods'][method][field] for r in rows)==m[field]
    # Independent resampling through cluster-count weights rather than direct indexed sums.
    generator=np.random.default_rng(20261023)
    for name,stats in result['statistics'].items():
        rows=groups[name]
        if name=='source':clusters=[[r for r in rows if r['focal_class']==i] for i in range(16)];ids=generator.integers(0,16,(4000,16))
        elif name=='target_all':
            rows=sorted(rows,key=lambda r:(cfg['datasets'].index(r['cohort']),r['task_id']));clusters=[[r] for r in rows]
            ids=np.concatenate([generator.integers(i*20,(i+1)*20,(4000,20)) for i in range(4)],1)
        else:clusters=[[r] for r in rows];ids=generator.integers(0,len(clusters),(4000,len(clusters)))
        weights=np.zeros((4000,len(clusters)),int)
        np.add.at(weights,(np.repeat(np.arange(4000),ids.shape[1]),ids.ravel()),1)
        n=np.array([sum(r['nq'] for r in c) for c in clusters]);bn=weights@n
        for method in ['joint_initial','joint_ridge']:
            v=np.array([sum(r['correct']['joint_teacher']-r['correct'][method] for r in c) for c in clusters]);delta=weights@v*100/bn
            np.testing.assert_allclose(stats['teacher_minus_'+method]['descriptive_CI95_pp'],np.quantile(delta,[.025,.975]),atol=1e-10,rtol=0)
        for ref in ['initial','ridge']:
            events={}
            for state in ['both_wrong','lost']:
                den=np.array([sum(r['strata'][ref][state]['n'] for r in c) for c in clusters]);num=np.array([sum(r['strata'][ref][state]['methods']['joint_teacher']['rescues'] for r in c) for c in clusters]);bd=weights@den;be=weights@num;valid=bd>0;events[state]=be
                sv=stats[ref][state];assert sv['n']==den.sum() and sv['rescues']==num.sum() and sv['undefined_draws']==int((~valid).sum())
                if valid.any():np.testing.assert_allclose(sv['descriptive_CI95'],np.quantile(be[valid]/bd[valid],[.025,.975]),atol=1e-10,rtol=0)
            bd=events['both_wrong']+events['lost'];valid=bd>0
            assert stats[ref]['restoration_share']['undefined_draws']==int((~valid).sum())
            np.testing.assert_allclose(stats[ref]['restoration_share']['descriptive_CI95'],np.quantile(events['lost'][valid]/bd[valid],[.025,.975]),atol=1e-10,rtol=0)
    source_rows=groups['source'];clusters=[[r for r in source_rows if r['focal_class']==c] for c in range(16)];ids=np.random.default_rng(20261023).integers(0,16,(4000,16));weights=np.zeros((4000,16),int);np.add.at(weights,(np.repeat(np.arange(4000),16),ids.ravel()),1)
    for name,transport in result['opportunity_standardization'].items():
        for ref,methods in transport.items():
            for method,record in methods.items():
                expected={}
                for state in STRATA:
                    kind='rescues' if state in ['both_wrong','lost'] else 'breaks';den=sum(r['strata'][ref][state]['n'] for r in source_rows);num=sum(r['strata'][ref][state]['methods'][method][kind] for r in source_rows);target_n=sum(r['strata'][ref][state]['n'] for r in groups[name])
                    expected[state]=num/den*target_n if den else None
                    if den:assert abs(expected[state]-record['expected_by_stratum'][state])<1e-9
                    else:assert record['expected_by_stratum'][state] is None
                net=expected['both_wrong']+expected['lost']-expected['acquired']-expected['retained'];assert abs(net-record['expected_net'])<1e-8
            rate={}
            for state in ['both_wrong','lost']:
                den=np.array([sum(r['strata'][ref][state]['n'] for r in c) for c in clusters]);num=np.array([sum(r['strata'][ref][state]['methods']['joint_teacher']['rescues'] for r in c) for c in clusters]);bd=weights@den;be=weights@num
                rate[state]=np.divide(be,bd,out=np.full(4000,np.nan),where=bd!=0)*sum(r['strata'][ref][state]['n'] for r in groups[name])
            den=rate['both_wrong']+rate['lost'];valid=np.isfinite(den)&(den>0);sv=methods['joint_teacher']['source_rate_bootstrap_expected_restoration_share'];assert sv['undefined_draws']==int((~valid).sum())
            np.testing.assert_allclose(sv['descriptive_CI95'],np.quantile(rate['lost'][valid]/den[valid],[.025,.975]),atol=1e-10,rtol=0)
    assert result['aggregate']['source']['strata']['initial']['lost']['methods']['joint_teacher']['rescues']==22
    from teacher_reference_span import hwm
    assert hwm()<768*1024**2
    write(run/'audit.json',dict(status='passed',input_hashes=len(reg['input_hashes']),source_hashes=len(reg['source_hashes']),functions=112,method_predictions=1120,scalar_query_assignments=6800,
        reference_stratum_task_cells=896,all_declared_bootstraps_recomputed=True,standardization_paths=40,source22of24_replayed=True,
        historical_target3964_4090_4058_replayed=True,CPU_audit_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm(),GPU_seconds=0,new_fits=0,confirmation=False,goal_complete=False))
    print(read(run/'audit.json'))


if __name__=='__main__':main()
