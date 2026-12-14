"""Independent fixed-readout/SVD,source-target records,and primary interval audit."""
import argparse
import time
import numpy as np
from source_visual_relation_kd import ROOT,read,write,sha,timer
from source_task_direction_kd import check


def primal(raw,shots=5):
    ns=5*shots;x=np.array(raw,dtype=np.float64,copy=True);x/=np.sqrt(np.sum(x*x,1))[:,None]
    x-=np.sum(x[:ns],0)/ns;x/=np.sqrt(np.sum(x[:ns]*x[:ns])/ns)
    y=np.full((ns,5),-.2)
    for i in range(ns):y[i,i//shots]=.8
    u,s,vt=np.linalg.svd(x[:ns],full_matrices=False)
    beta=vt.T@((s/(1+s*s))[:,None]*(u.T@y))
    return x[ns:]@beta+.2


def direction(z):
    z=z-z.mean(1,keepdims=True);return z/np.sqrt(np.sum(z*z,1))[:,None]


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run
    cfg=check(run,full=True)['config'];timer(cfg['budget']['CPU_audit_seconds']);start=time.monotonic();a=read(run/'analysis.json')
    process=read(run/'process.json');assert process['status']=='completed' and process['exit_code']==0
    state=read(run/'state.json');assert state['status']=='gpu_complete' and state['source_conditions_completed']==cfg['source']['conditions'] and state['target_fits_completed']==240
    assert process['wall_seconds']<=cfg['budget']['GPU_total_seconds'] and process['peak_child_RSS_bytes']<=cfg['budget']['host_RSS_GiB']*1024**3
    smoke=read(run/'gpu_smoke.json');assert smoke['status']=='passed' and len(smoke['baseline_replays'])==4 and smoke['checkpoint']['status']=='passed'
    sources={};parent=ROOT/cfg['parent_run'];old=read(parent/'registration.json')['config']
    with np.load(ROOT/old['source_run']/'source_features.npz') as z:sources['baseline']={sp:z[sp+'_X'].copy() for sp in ['train','validation']}
    with np.load(ROOT/cfg['source_teacher_run']/'source_qwen_features.npz') as z:sources['Qwen']={sp:z[sp+'_V'].copy() for sp in ['train','validation']}
    for c in cfg['source']['conditions']:
        r=read(run/f'source_{c}_record.json');assert r['steps']==512 and r['frozen_parameters_exact'] and r['merged_feature_bitexact']
        for f,h in r['output_hashes'].items():assert sha(run/f)==h
        assert np.isfinite(r['losses']).all() and np.isfinite(r['gradient_norms']).all() and len(r['losses'])==512
        assert r['peak_reserved_bytes']<=cfg['budget']['GPU_memory_GiB']*1024**3
        with np.load(run/f'source_{c}_features.npz') as z:sources[c]={sp:z[sp].copy() for sp in ['train','validation']}
    with np.load(run/'source_schedule.npz') as z:sch={k:z[k].copy() for k in z.files}
    maximum=0.;teacher=sources['Qwen']['train']
    for ids,perm,target,cl in zip(sch['indices'],sch['permutations'],sch['teacher_directions'],sch['classes']):
        assert len(set(ids))==50 and np.all(perm!=np.arange(25)) and np.array_equal(perm//5,np.arange(25)//5)
        assert len(set(cl))==5 and np.array_equal(ids[:25]//32,np.repeat(cl,5)) and np.array_equal(ids[25:]//32,np.repeat(cl,5))
        score=direction(primal(teacher[ids]));maximum=max(maximum,float(np.max(abs(score-target))))
        for c in range(5):assert set(perm[5*c:5*c+5])==set(range(5*c,5*c+5))
    assert maximum<2e-7
    sr={r['task_id']:r for r in a['source_rows']};truth=np.repeat(np.arange(5),5);svds=512
    with np.load(run/'source_task_scores.npz') as z:cache={k:z[k].copy() for k in z.files}
    for task in read(ROOT/cfg['source_teacher_run']/'tasks.json'):
        rr=sr[task['task_id']];scores={k:primal(v[task['split']][task['assignments']['rows']]) for k,v in sources.items()};svds+=len(scores)
        good=scores['baseline'].argmax(1)==truth;tc=scores['Qwen'].argmax(1)==truth
        assert int((~good&tc).sum())==rr['teacher_exclusive_count']
        for k,v in scores.items():
            assert np.array_equal(v.argmax(1),cache[task['task_id']+'__'+k].argmax(1))
            assert float(np.max(abs(v-cache[task['task_id']+'__'+k])))<1e-9
            assert int((v.argmax(1)==truth).sum())==rr['counts'][k]
            assert abs(float(np.square(direction(v)-direction(scores['Qwen'])).mean())-rr['direction_MSE'][k])<1e-10
            assert int((~good&tc&(v.argmax(1)==truth)).sum())==rr['teacher_exclusive_correct'][k]
            assert int((~good&(v.argmax(1)==truth)).sum())==rr['corrects_baseline'][k]
            assert int((good&(v.argmax(1)!=truth)).sum())==rr['breaks_baseline'][k]
    for sp,value in a['source'].items():
        rows=[r for r in a['source_rows'] if r['split']==sp]
        assert sum(r['nquery'] for r in rows)==value['nquery'] and sum(r['teacher_exclusive_count'] for r in rows)==value['teacher_exclusive_count']
        for k in sources:
            for key in ['corrects_baseline','breaks_baseline','teacher_exclusive_correct']:assert sum(r[key][k] for r in rows)==value[key][k]
            assert sum(r['counts'][k] for r in rows)==value['correct'][k]
            assert abs(np.mean([r['direction_MSE'][k] for r in rows])-value['mean_direction_MSE'][k])<1e-12
    records=read(run/'target_records.json');tasks=read(run/'tasks.json');assert len(records)==240
    assert [(r['task_id'],r['condition']) for r in records]==[(t['task_id'],c) for t in tasks for c in cfg['source']['conditions']]
    rr={r['task_id']:r for r in a['target_rows']};truth=np.repeat(np.arange(5),15)
    with np.load(run/'analysis_predictions.npz') as z:pred={k:z[k].copy() for k in z.files}
    for task in tasks:
        tid=task['task_id'];assert sha(task['cached']['output'])==task['cached']['output_sha256']
        with np.load(task['cached']['output']) as z:
            pp={'baseline_joint_text':z['native_logits'][25:].argmax(1),'baseline_initial_text':z['initial_logits'][25:].argmax(1),
                'baseline_frozen_ridge':primal(z['frozen_F']).argmax(1),'baseline_joint_ridge':primal(z['adapted_F']).argmax(1)};svds+=2
        for c in cfg['source']['conditions']:
            rec=next(r for r in records if r['task_id']==tid and r['condition']==c)
            for key,hkey in [('output','output_sha256'),('adapters','adapters_sha256')]:assert sha(run/rec[key])==rec[hkey]
            assert rec['steps']==100 and rec['frozen_parameters_exact'] and rec['initial_adapters_sha256']==task['cached']['initial_adapters_sha256']
            assert rec['options']['use_sdr'] is False and rec['query_labels_passed'] is False and rec['teacher_at_query'] is False
            assert rec['peak_reserved_bytes']<=cfg['budget']['GPU_memory_GiB']*1024**3
            with np.load(run/rec['output']) as z:
                pp.update({c+'_joint_text':z['joint_logits'][25:].argmax(1),c+'_initial_text':z['initial_logits'][25:].argmax(1),
                           c+'_frozen_ridge':primal(z['frozen_features']).argmax(1),c+'_joint_ridge':primal(z['joint_features']).argmax(1)});svds+=2
        good=pp['baseline_joint_text']==truth
        for k,v in pp.items():
            assert np.array_equal(v,pred[tid+'__'+k]);assert int((v==truth).sum())==rr[tid]['counts'][k]
            assert int((~good&(v==truth)).sum())==rr[tid]['transitions_vs_native'][k]['corrected']
            assert int((good&(v!=truth)).sum())==rr[tid]['transitions_vs_native'][k]['broken']
            assert int((v!=pp['baseline_joint_text']).sum())==rr[tid]['transitions_vs_native'][k]['changed']
    for k,value in a['target_counts'].items():assert sum(r['counts'][k] for r in a['target_rows'])==value
    draws=np.random.default_rng(20261031).integers(0,20,(4000,4,20));replayed={}
    for name,right in [('teacher_minus_native','baseline_joint_text'),('teacher_minus_labels','labels_joint_text'),('teacher_minus_within_class_shuffle','within_class_shuffle_joint_text')]:
        dif=[[r['counts']['teacher_joint_text']-r['counts'][right] for r in a['target_rows'] if r['dataset']==d] for d in cfg['datasets']]
        samples=[sum(dif[d][int(i)] for d in range(4) for i in draws[j,d])*100/6000 for j in range(4000)]
        got=a['target_primary'][name];assert abs(sum(map(sum,dif))*100/6000-got['mean_pp'])<1e-12
        q=np.quantile(samples,[.05/6,1-.05/6]);np.testing.assert_allclose(q,got['descriptive_CI_pp'],atol=1e-12,rtol=0);replayed[name]=True
    audit=dict(status='passed_independent_primal_scores_bindings_records_and_primary_intervals',source_teacher_target_direction_max_error=maximum,
               primal_SVD_solutions=svds,source_tasks=224,target_tasks=80,source_fits=3,target_fits=240,
               source_backward_parity='GPU smoke,not independently replayed here',visual_forward_replayed_in_audit=False,
               primary_intervals_replayed=replayed,CPU_seconds=time.monotonic()-start,GPU_seconds=0,
               script_sha256=sha(__file__),analysis_sha256=sha(run/'analysis.json'),goal_complete=False)
    write(run/'audit.json',audit)
    curated={k:v for k,v in a.items() if k not in ['source_rows','target_rows']};curated.update(status='completed_independently_audited_development_comparison',run=str(run.relative_to(ROOT)),audit_sha256=sha(run/'audit.json'))
    write(ROOT/'experiments/results/source_task_direction_kd_20261023.json',curated)
    print({'status':audit['status'],'source_validation':a['source']['validation'],'primary':a['target_primary'],'CPU_seconds':audit['CPU_seconds']},flush=True)


if __name__=='__main__':main()
