"""Audit restore provenance and independently replay native4/query accounting."""
from pathlib import Path
import os,sys,time,json
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer


def norm(x):
    x=np.asarray(x,float);a=x-x.mean(-1,keepdims=True);return a/np.sqrt(np.sum(a*a,axis=-1,keepdims=True))


def main():
    start=time.monotonic();timer(120);assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    run=ROOT/sys.argv[1];reg=read(run/'registration.json');cfg=reg['config'];s=read(run/'summary.json');state=read(run/'state.json');ar=read(run/'analysis_registration.json')
    assert state['status']=='completed' and state['completed']==40 and state['GPU_wall_seconds']<600
    assert state['peak_reserved_bytes']<2*1024**3 and state['peak_host_RSS_bytes']<4*1024**3
    assert state['new_training_steps']==0 and state['new_checkpoints']==0
    for pins in [reg['input_hashes'],ar['input_hashes']]:assert pins=={p:sha(Path(p)) for p in pins}
    assert sha(ROOT/cfg['weights'])==cfg['weights_sha256']
    for p,h in reg['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    for p,h in reg['source_hashes'].items():assert sha(run/'source'/Path(p).name)==h
    nr=ROOT/cfg['native_fold_run'];ob=ROOT/cfg['score_run'];tasks=read(nr/'tasks.json');fs=[json.loads(x) for x in (nr/'full_conditions.jsonl').read_text().splitlines()];records=read(run/'records.json')
    write(run/'audit_registration.json',dict(command=[sys.executable,*sys.argv],script_sha256=sha(Path(__file__)),summary_sha256=sha(run/'summary.json'),independent_query_reforward=False,new_training_steps=0))
    verified=0;paths=0;case_by_task={}
    with np.load(ob/'profiles_and_scores.npz') as bank,np.load(run/'analysis_predictions.npz') as saved:
        for task in tasks:
            tid=task['task_id'];q=bank[tid+'__teacher_logits'];q4=[];s4=np.zeros((25,5))
            for f in range(5):
                r=next(r for r in records if r['task_id']==tid and r['fold']==f);parent=next(v for v in fs if v['task_id']==tid and v['fold']==f)
                assert r['trained_parameters_hash']==parent['trained_adapters_sha256'] and r['parent_adapters_sha256']==parent['adapters_sha256']
                assert sha(run/r['output'])==r['output_sha256']
                with np.load(run/r['output']) as out,np.load(nr/parent['output']) as old:
                    np.testing.assert_array_equal(out['held_logits'],old['J4_held_scores']);query=np.array(out['query_logits'],float)
                    assert query.shape==(75,5) and np.isfinite(query).all();q4.append(query);s4[parent['held_support_indices']]=out['held_logits']
                verified+=1
            q4=np.array(q4);n5=np.array(bank[tid+'__native_logits'][25:],float);j=np.arange(25)
            def soft(x):
                a=np.exp(x-x.max(-1,keepdims=True));return a/a.sum(-1,keepdims=True)
            t_single=norm(np.log(soft(q[:,25:])));t_mean=norm(np.log(soft(q[:,25:]).mean(0)));ts=norm(np.log(soft(q[j%5,j])))
            expected={'support_N4_Tsingle':(s4.argmax(1),(norm(s4)+ts).argmax(1))}
            for name,native in [('N4',q4),('N5',np.broadcast_to(n5,(5,75,5)))]:
                for tag,teacher in [('Tsingle',t_single),('Tmean',np.broadcast_to(t_mean,(5,75,5)))]:expected['query_'+name+'_'+tag]=(native.argmax(-1).ravel(),(norm(native)+teacher).argmax(-1).ravel())
            rr={r['path']:r for r in s['paths'] if r['task_id']==tid};case_by_task[tid]=rr
            for path,(a,b) in expected.items():
                key=tid+'__'+path;np.testing.assert_array_equal(a,saved[key+'__A']);np.testing.assert_array_equal(b,saved[key+'__B'])
                y=np.arange(25)//5 if path.startswith('support') else np.tile(np.arange(75)//15,5);r=rr[path];ch=a!=b
                assert len(y)==r['n'] and int((a==y).sum())==r['base_correct'] and int(ch.sum())==r['changes']
                for method,p in [('native',a),('point_fusion',b)]:
                    h=int(np.sum((a!=y)&(p==y)));w=int(np.sum((a==y)&(p!=y)));selected=0 if method=='native' else int(ch.sum())
                    for k,v in dict(correct=int((p==y).sum()),rescues=h,breaks=w,accepted=selected,selection_excess=0.).items():np.testing.assert_allclose(r['methods'][method][k],v,atol=1e-12,rtol=0)
                    paths+=1
            for c in range(5):
                row=next(r for r in s['class_records'] if r['task_id']==tid and r['class_position']==c)
                sp=np.arange(c*5,(c+1)*5);qy=np.tile(np.arange(75)//15,5);ix=np.flatnonzero(qy==c)
                assert row['native4_support_correct']==int((expected['support_N4_Tsingle'][0][sp]==c).sum())
                assert row['native4_query_correct']==int((expected['query_N4_Tsingle'][0][ix]==c).sum())
                assert row['native5_query_correct']==int((expected['query_N5_Tsingle'][0][ix]==c).sum())
    for e in s['episodes']:
        rr=case_by_task[e['task_id']]
        gains={k:100*(v['methods']['point_fusion']['correct']-v['base_correct'])/v['n'] for k,v in rr.items()}
        for k,v in gains.items():np.testing.assert_allclose(v,e['fusion_gains_pp'][k],atol=1e-12,rtol=0)
        d=e['decomposition'];gen=gains['query_N4_Tsingle']-gains['support_N4_Tsingle'];a=gains['query_N5_Tsingle']-gains['query_N4_Tsingle'];b=gains['query_N5_Tmean']-gains['query_N5_Tsingle']
        np.testing.assert_allclose([gen,a,b,gen+a+b],[d['same_N4_single_support_to_query_pp'],d['receiver_change_at_single_pp'],d['teacher_change_at_N5_pp'],d['total_support_to_deployed_gain_delta_pp']],atol=1e-12,rtol=0)
        np.testing.assert_allclose(gen+d['teacher_change_at_N4_pp']+d['receiver_change_at_mean_pp'],gen+a+b,atol=1e-12,rtol=0)
    intervals=0;ordered=sorted(s['episodes'],key=lambda e:(cfg['datasets'].index(e['dataset']),e['episode_id']));dr=np.random.default_rng(20261023).integers(0,2,(4000,4,2));draw=(dr+np.arange(4)[None,:,None]*2).reshape(4000,8)
    for key,c in s['contrasts'].items():
        metric,teacher=key.split('__');vals=[]
        for e in ordered:
            if metric=='native_accuracy':v=100*(e['query_native4_accuracy']-e['query_native5_accuracy'])
            else:v=e['fusion_gains_pp']['query_N4_'+teacher]-e['fusion_gains_pp']['query_N5_'+teacher]
            vals.append(v)
        vals=np.array(vals);np.testing.assert_allclose(vals.mean(),c['native4_minus_native5_pp'],atol=1e-12,rtol=0);np.testing.assert_allclose(np.percentile(vals[draw].mean(1),[2.5,97.5]),c['descriptive_CI95_pp'],atol=1e-12,rtol=0);intervals+=1
    assert state['all_held_scores_bitexact'] and state['held_score_max_error']==0
    write(run/'audit.json',dict(status='passed',native_checkpoint_provenance_verified=verified,held_predictions_bitexact=200,new_query_head_assignments=3000,unique_query_assignments=600,
        outcome_paths_replayed=paths,class_records_replayed=40,decomposition_tasks_replayed=8,planned_intervals_replayed=intervals,
        independent_query_reforward=False,query_forward_evidence='Archived checkpoint and raw-image hashes, exact trained-parameter loading, unchanged imported implementation, and all200 held-support logits reproduced bit-exactly. CPU analysis replayed every query decision; no second GPU query pass.',
        CPU_wall_seconds=time.monotonic()-start,new_training_steps=0,GPU_seconds_in_this_audit=0))
    print(read(run/'audit.json'))


if __name__=='__main__':main()
