"""Change only the archived teacher readout; never fit or forward a network."""
from datetime import datetime, timezone
from pathlib import Path
import os,shutil,subprocess,sys,time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer
from reference_conditional_value import roles
from teacher_reference_span import probability,hwm
from native_receiver_context import metrics,aggregate,score

CONFIG=ROOT/'experiments/configs/teacher_readout_transport.json';RUN_PATH=None
PROGRAMS=['single_head_expectation','probability_mean','logit_mean']


def features(base,tp,q):
    x,a,b=roles(base,tp);j=np.arange(25);hit=q[j%5,j].argmax(1)==j//5
    k=hit.reshape(5,5).sum(1)
    return np.c_[x,np.full(len(a),hit.mean()),np.log((k[b]+.5)/(5-k[a]+.5))],a,b


def summarize(rows,cfg):
    ans={}
    for cohort in ['target_frozen','target_joint']:
        for subset in ['core80','native8']:
            key=cohort+'__'+subset;ans[key]={}
            for program in PROGRAMS:
                rr=[r for r in rows if r['cohort']==cohort and r['program']==program and (subset=='core80' or r['native8'])]
                # X14 is available only for native8; all omissions here are explicit.
                rr=[dict(r,methods={k:v for k,v in r['methods'].items() if subset=='native8' or k!='X14'}) for r in rr]
                ans[key][program]=aggregate(rr)
    return ans


def contrasts(rows,cfg):
    out={}
    for cohort in ['target_frozen','target_joint']:
        for subset,count in [('core80',20),('native8',2)]:
            rr=[r for r in rows if r['cohort']==cohort and (subset=='core80' or r['native8'])]
            ids=sorted({r['task_id'] for r in rr},key=lambda t:(cfg['datasets'].index(next(r['dataset'] for r in rr if r['task_id']==t)),next(r['episode_id'] for r in rr if r['task_id']==t)))
            assert len(ids)==4*count
            rng=np.random.default_rng(20261023);dr=rng.integers(0,count,(4000,4,count));draw=(dr+np.arange(4)[None,:,None]*count).reshape(4000,-1)
            lookup={(r['task_id'],r['program']):r for r in rr};group=out.setdefault(cohort+'__'+subset,{})
            for program in ['single_head_expectation','logit_mean']:
                entry=group.setdefault(program+' minus probability_mean',{})
                for method in ['point_fusion','X13',*(['X14'] if subset=='native8' else [])]:
                    delta=np.array([100*(lookup[t,program]['methods'][method]['correct']/lookup[t,program]['n']-lookup[t,'probability_mean']['methods'][method]['correct']/lookup[t,'probability_mean']['n']) for t in ids])
                    entry[method]=dict(accuracy_delta_pp=float(delta.mean()),descriptive_CI95_pp=np.quantile(delta[draw].mean(1),[.025,.975]).tolist())
                delta=np.array([100*((lookup[t,program]['methods']['X13']['correct']-lookup[t,program]['methods']['point_fusion']['correct'])/lookup[t,program]['n']-(lookup[t,'probability_mean']['methods']['X13']['correct']-lookup[t,'probability_mean']['methods']['point_fusion']['correct'])/lookup[t,'probability_mean']['n']) for t in ids])
                entry['X13_minus_fusion_effect']=dict(delta_pp=float(delta.mean()),descriptive_CI95_pp=np.quantile(delta[draw].mean(1),[.025,.975]).tolist())
    return out


def main():
    global RUN_PATH
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_wall_seconds']);assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    sr,tc,ob,nt,pt=[ROOT/cfg[k] for k in ['source_risk_run','target_cache_run','score_run','receiver_context_run','target_transfer_run']]
    for p in [sr,tc,ob,nt,pt]:assert read(p/'audit.json')['status']=='passed'
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_teacher_readout_transport');run.mkdir();RUN_PATH=run;(run/'source').mkdir()
    sources=[Path(__file__),CONFIG,ROOT/cfg['literature'],ROOT/'scripts/reference_conditional_value.py',ROOT/'scripts/teacher_reference_span.py',ROOT/'scripts/native_receiver_context.py',ROOT/'scripts/source_context_value.py',ROOT/'scripts/run_kd_readout_replication.py',ROOT/'scripts/audit_teacher_readout_transport.py',ROOT/'docs/EXPERIMENT_RULES.md']
    for p in sources:shutil.copy2(p,run/'source'/p.name)
    inputs=[sr/'models.npz',sr/'audit.json',tc/'prediction_descriptors.json',tc/'predictions.npz',ob/'profiles_and_scores.npz',ob/'audit.json',nt/'models.npz',nt/'support_profiles.json',nt/'summary.json',nt/'audit.json',pt/'summary.json']
    pins={str(p):sha(p) for p in inputs}
    write(run/'registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),config=cfg,input_hashes=pins,source_hashes={str(p):sha(p) for p in sources},
        command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,
        threads={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},target_query_labels_used_for_fit=False))
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    with np.load(sr/'models.npz') as z:sm={k:z[k] for k in z.files}
    with np.load(nt/'models.npz') as z:nm={k:z[k] for k in z.files}
    profile=read(nt/'support_profiles.json');desc=[d for d in read(tc/'prediction_descriptors.json') if d['cohort'].startswith('target_')];assert len(desc)==160
    predictions={};descriptors=[];feature_error=0.;pathcache={}
    with np.load(ob/'profiles_and_scores.npz') as bank,np.load(tc/'predictions.npz') as old:
        for d in desc:
            tid=d['task_id'];q=bank[tid+'__teacher_logits'];base=bank[tid+('__native_logits' if d['cohort']=='target_joint' else '__frozen_full_logits')][25:]
            tq=probability(q[:,25:]);probs={'single_head_expectation':tq,'probability_mean':tq.mean(0)[None], 'logit_mean':probability(q[:,25:].mean(0))[None]}
            for program,tp in probs.items():
                copies=len(tp);x,a,b=features(np.tile(base,(copies,1)),tp.reshape(-1,5),q);key=d['key']+'__'+program
                predictions[key+'__A']=a;predictions[key+'__B']=b;predictions[key+'__X']=x
                predictions[key+'__X13']=score(x,sm['mean'],sm['std'],sm['X_class__beta0'],sm['X_class__beta1'])
                if tid in profile:
                    value=profile[tid]['native'] if d['cohort']=='target_joint' else profile[tid]['frozen']
                    predictions[key+'__X14']=score(np.c_[x,np.full(len(x),value)],nm['mean'],nm['std'],nm['beta0'],nm['beta1'])
                if program=='probability_mean':
                    np.testing.assert_array_equal(a,old[d['key']+'__A']);np.testing.assert_array_equal(b,old[d['key']+'__B'])
                    feature_error=max(feature_error,float(np.abs(x-old[d['key']+'__X'][:,:13]).max()));assert feature_error<1e-12
                descriptors.append(dict(task_id=tid,dataset=d['dataset'],episode_id=d['episode_id'],cohort=d['cohort'],key=key,program=program,draws=copies,n=75*copies,native8=tid in profile))
                pathcache[(d['key'],program)]=key
    write(run/'smoke.json',dict(status='passed',all160_original_candidate_paths_exact=True,original_feature_max_error=feature_error,all_predictions_finite=all(np.isfinite(v).all() for v in predictions.values()),new_fits=0))
    np.savez_compressed(run/'predictions.npz',**predictions);write(run/'descriptors.json',descriptors)
    write(run/'predictions_frozen_before_truth_join.json',dict(predictions_sha256=sha(run/'predictions.npz'),profile_sha256=sha(nt/'support_profiles.json'),all_models_preexisting=True))
    y=np.repeat(np.arange(5),15);rows=[];decomposition=[]
    for d in descriptors:
        key=d['key'];yy=np.tile(y,d['draws']);p={m:predictions[key+'__'+m] for m in ['X13',*(['X14'] if d['native8'] else [])]}
        result=metrics(predictions[key+'__A'],predictions[key+'__B'],yy,p)
        rows.append(dict(**{k:v for k,v in d.items() if k!='n'},**result))
    for d in desc:
        sk=pathcache[(d['key'],'single_head_expectation')];sa=predictions[sk+'__A'].reshape(5,75);sb=predictions[sk+'__B'].reshape(5,75)
        for program in ['probability_mean','logit_mean']:
            ek=pathcache[(d['key'],program)];ea=np.broadcast_to(predictions[ek+'__A'],(5,75));eb=np.broadcast_to(predictions[ek+'__B'],(5,75));same=sb==eb
            entry=dict(task_id=d['task_id'],dataset=d['dataset'],cohort=d['cohort'],program=program,raw_head_image_assignments=375,unchanged_candidate_records=int(same.sum()),methods={})
            for name in ['point_fusion','X13',*(['X14'] if d['task_id'] in profile else [])]:
                if name=='point_fusion':sp,ep=sb,eb
                else:
                    r,c=predictions[sk+'__'+name].T;sp=np.where((r*c+r-1>0).reshape(5,75),sb,sa)
                    r,c=predictions[ek+'__'+name].T;ep=np.where(np.broadcast_to(r*c+r-1>0,(5,75)),eb,ea)
                delta=(ep==y).astype(int)-(sp==y).astype(int)
                entry['methods'][name]=dict(unchanged_candidate_correct_delta=float(delta[same].sum()/5),changed_candidate_correct_delta=float(delta[~same].sum()/5),total_expected_correct_delta=float(delta.sum()/5))
            decomposition.append(entry)
    agg=summarize(rows,cfg)
    for cohort,expected in [('target_frozen',3914),('target_joint',4058)]:assert agg[cohort+'__core80']['probability_mean']['methods']['X13']['correct']==expected
    assert agg['target_joint__native8']['probability_mean']['methods']['X14']['correct']==424
    case=[r for r in rows if r['task_id']=='ISIC_ep01' and r['cohort']=='target_joint'];sing=next(r for r in case if r['program']=='single_head_expectation');sk=sing['key'];perhead=[]
    for fold in range(5):
        ix=slice(fold*75,(fold+1)*75);ps={m:predictions[sk+'__'+m][ix] for m in ['X13','X14']}
        perhead.append(dict(fold=fold,**metrics(predictions[sk+'__A'][ix],predictions[sk+'__B'][ix],y,ps)))
    illustrative=dict(task_id='ISIC_ep01',honest_fourshot_support=profile['ISIC_ep01']['support_fusion']['native'],query_single_heads=perhead,query_readouts=case)
    assert pins=={p:sha(Path(p)) for p in pins};assert hwm()<512*1024**2
    write(run/'summary.json',dict(status='completed_checked',aggregate=agg,episodes=rows,contrasts=contrasts(rows,cfg),candidate_decomposition=decomposition,illustrative_case=illustrative,
        original_feature_max_error=feature_error,predictions_sha256=sha(run/'predictions.npz'),resources=dict(CPU_wall_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm(),GPU_seconds=0,new_fits=0,new_neural_fits=0,new_visual_forwards=0),
        target_labels_for_fitting=False,confirmation=False,new_method_claim=False,goal_complete=False))
    print(str(run.relative_to(ROOT)));print({c:{p:{m:round(v['accuracy']*100,4) if 'accuracy' in v else v['correct']/a['n']*100 for m,v in a['methods'].items()} for p,a in pro.items()} for c,pro in agg.items()})


if __name__=='__main__':
    try:main()
    except BaseException as e:
        if RUN_PATH is not None:write(RUN_PATH/'technical_failure.json',dict(type=type(e).__name__,message=str(e)))
        raise
