"""Cache-only source/target correction origins with two fixed prior references."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha, timer
from teacher_reference_span import probability, unit_logit, hwm

CONFIG=ROOT/'experiments/configs/teacher_correction_origin_transport.json'
METHODS=['initial','ridge','joint','teacher','joint_teacher','joint_initial','joint_ridge','initial_teacher','ridge_teacher','X13']
STRATA=['both_wrong','acquired','lost','retained']


def prepare():
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_seconds']);assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    paths={k:ROOT/cfg[k] for k in ['source_run','target_feature_run','target_profile_run','target_risk_run']}
    for p in paths.values():assert read(p/'audit.json')['status']=='passed'
    inputs=[p/'audit.json' for p in paths.values()]+[paths['source_run']/x for x in ['tasks.json','predictions.npz','registration.json','summary.json']]
    inputs += [paths['target_feature_run']/x for x in ['tasks.json','feature_records.json','metadata.json']]
    inputs += [paths['target_profile_run']/x for x in ['profiles_and_scores.npz','registration.json','summary.json']]
    inputs += [paths['target_risk_run']/x for x in ['predictions.npz','descriptors.json','summary.json']]
    source_tasks=read(paths['source_run']/'tasks.json');target_tasks=read(paths['target_feature_run']/'tasks.json')
    assert len(source_tasks)==32 and len(target_tasks)==80
    inputs += [Path(t['cached']['output']) for t in target_tasks]
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_teacher_correction_origin_transport');run.mkdir();(run/'source').mkdir()
    files=[Path(__file__),CONFIG,ROOT/cfg['literature'],ROOT/'scripts/run_kd_readout_replication.py',ROOT/'scripts/teacher_reference_span.py',ROOT/'docs/EXPERIMENT_RULES.md']
    for p in files:shutil.copy2(p,run/'source'/p.name)
    reg=dict(status='registered_before_new_controls',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,source_hashes={str(p):sha(p) for p in files},
        input_hashes={str(p):sha(p) for p in inputs},command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        python=sys.version,numpy=np.__version__,threads={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},source_and_target_old_development=True)
    write(run/'registration.json',reg);(run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    toy=np.random.default_rng(20261023).normal(size=(12,5));u=unit_logit(toy)
    np.testing.assert_array_equal((u+u).argmax(1),toy.argmax(1))
    np.testing.assert_allclose(unit_logit(np.log(probability(toy))),u,rtol=0,atol=1e-12)
    write(run/'smoke.json',dict(status='passed',duplicate_prediction_invariant=True,teacher_log_probability_direction=True,GPU_seconds=0))
    with np.load(paths['source_run']/'predictions.npz') as z:src={k:z[k] for k in z.files}
    with np.load(paths['target_profile_run']/'profiles_and_scores.npz') as z:tgt={k:z[k] for k in z.files}
    with np.load(paths['target_risk_run']/'predictions.npz') as z:risk={k:z[k] for k in z.files}
    tasks=[];bank={};replays=[]
    for source,records in [(True,source_tasks),(False,target_tasks)]:
        for t in records:
            old=t['task_id'];key=('source__' if source else 'target__')+old
            if source:
                scores={r:src[old+'__'+r+'__logits'] for r in ['initial','ridge','joint']};tp=src[old+'__teacher']
                rp=src[old+'__joint__X_class__risk'];legacy=src[old+'__joint__X_class__decision'];nq=25
            else:
                assert sha(t['cached']['output'])==t['cached']['output_sha256']
                with np.load(t['cached']['output']) as z:
                    initial=z['initial_logits'].copy();native=z['native_logits'].copy()
                np.testing.assert_array_equal(native,tgt[old+'__native_logits'])
                scores=dict(initial=initial,ridge=tgt[old+'__frozen_full_logits'],joint=tgt[old+'__native_logits'])
                tp=probability(tgt[old+'__teacher_logits']).mean(0)
                r,c=risk[old+'__target_joint__X_class'].T;rp=np.column_stack([1-r,r*c,r*(1-c)]);legacy=None;nq=75
            assert len(tp)==25+nq
            directions={k:unit_logit(v) for k,v in scores.items()};directions['teacher']=unit_logit(np.log(tp))
            predictions={k:v.argmax(-1) for k,v in scores.items()};predictions['teacher']=tp.argmax(-1)
            for a,b in [('joint','teacher'),('joint','initial'),('joint','ridge'),('initial','teacher'),('ridge','teacher')]:
                predictions[a+'_'+b]=(directions[a]+directions[b]).argmax(-1)
            a=predictions['joint'];b=predictions['joint_teacher'];qmask=slice(25,None);riskq=rp[25:] if source else rp
            predictions['X13']=np.where((riskq[:,1]>riskq[:,0])&(a[qmask]!=b[qmask]),b[qmask],a[qmask])
            if source:
                np.testing.assert_array_equal(b,src[old+'__joint__B']);np.testing.assert_array_equal(predictions['X13'],legacy[25:])
            for m,v in predictions.items():bank[key+'__'+m]=v if m=='X13' else v[qmask]
            bank[key+'__risk']=riskq
            for m,v in scores.items():bank[key+'__scores_'+m]=v[qmask]
            bank[key+'__teacher_probability']=tp[qmask]
            tasks.append(dict(key=key,task_id=old,cohort='source' if source else t['dataset'],source=source,nq=nq,
                focal_class=t['focal_class'] if source else None,mode=t['mode'] if source else None,
                image_keys=[f"miniImageNet:validation:{i}" for i in t['array_ids'][25:]] if source else t['image_keys'][25:]))
            replays.append(dict(key=key,legacy_source_joint_teacher=source,legacy_source_X13=source))
    np.savez_compressed(run/'predictions.npz',**bank);write(run/'tasks.json',tasks)
    write(run/'predictions_frozen_before_outcomes.json',dict(UTC=datetime.now(timezone.utc).isoformat(),predictions_sha256=sha(run/'predictions.npz'),tasks_sha256=sha(run/'tasks.json'),
        all112functions_finite=True,source_legacy_actions_exact=True,query_truth_for_fitting=False,new_fits=0,GPU_seconds=0,CPU_prepare_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm()))
    assert hwm()<cfg['budget']['host_memory_MiB']*1024**2
    assert reg['input_hashes']=={p:sha(p) for p in reg['input_hashes']};signal.setitimer(signal.ITIMER_REAL,0);print(str(run.relative_to(ROOT)))


def task_counts(t,bank):
    k=t['key'];n=t['nq'];y=np.repeat(np.arange(5),n//5);pred={m:bank[k+'__'+m] for m in METHODS};j=pred['joint'];f=pred['joint_teacher'];p=bank[k+'__risk'];changed=j!=f
    row=dict(**t,correct={m:int((v==y).sum()) for m,v in pred.items()},strata={})
    for ref in ['initial','ridge']:
        code=2*(pred[ref]==y)+(j==y);group={}
        for i,name in enumerate(STRATA):
            mask=code==i;v=dict(n=int(mask.sum()),teacher_changes=int((mask&changed).sum()),methods={})
            target=np.where(j==y,0,np.where(f==y,1,2));error=((p-np.eye(3)[target])**2).sum(1)
            v.update(X13_Brier_sum=float(error[mask&changed].sum()),predicted_rescue_sum=float(p[mask&changed,1].sum()),predicted_break_sum=float(p[mask&changed,0].sum()))
            for method in ['joint_teacher','joint_initial','joint_ridge','X13']:
                a=pred[method];v['methods'][method]=dict(rescues=int((mask&(j!=y)&(a==y)).sum()),breaks=int((mask&(j==y)&(a!=y)).sum()),
                    accepted=int((mask&(a!=j)).sum()),correct=int((mask&(a==y)).sum()))
            group[name]=v
        row['strata'][ref]=group
    rescue=(j!=y)&(f==y)
    row['complementary']=dict(teacher_rescues=int(rescue.sum()),teacher_rescues_missed_by_both_individual_priors=int((rescue&(pred['initial']!=y)&(pred['ridge']!=y)).sum()),
        teacher_rescues_missed_by_both_prior_fusions=int((rescue&(pred['joint_initial']!=y)&(pred['joint_ridge']!=y)).sum()),
        joint_positive_flips=int(((pred['initial']!=y)&(j==y)).sum()),joint_negative_flips=int(((pred['initial']==y)&(j!=y)).sum()))
    return row


def aggregate(rows):
    n=sum(r['nq'] for r in rows);a=dict(tasks=len(rows),n=n,unique_query_images=len({x for r in rows for x in r['image_keys']}),
        correct={m:sum(r['correct'][m] for r in rows) for m in METHODS},strata={},complementary={})
    a['accuracy_pct']={m:v*100/n for m,v in a['correct'].items()}
    for ref in ['initial','ridge']:
        a['strata'][ref]={}
        for name in STRATA:
            gg=[r['strata'][ref][name] for r in rows];v={k:sum(g[k] for g in gg) for k in ['n','teacher_changes','X13_Brier_sum','predicted_rescue_sum','predicted_break_sum']};v['methods']={}
            for method in ['joint_teacher','joint_initial','joint_ridge','X13']:
                z={field:sum(g['methods'][method][field] for g in gg) for field in ['rescues','breaks','accepted','correct']}
                z['rescue_rate']=z['rescues']/v['n'] if v['n'] else None;z['break_rate']=z['breaks']/v['n'] if v['n'] else None
                v['methods'][method]=z
            v['X13_conditional_Brier']=v['X13_Brier_sum']/v['teacher_changes'] if v['teacher_changes'] else None
            a['strata'][ref][name]=v
    a['complementary']={k:sum(r['complementary'][k] for r in rows) for k in rows[0]['complementary']}
    return a


def standardized(source,target):
    out={}
    for ref in ['initial','ridge']:
        record={};ss=source['strata'][ref];tt=target['strata'][ref]
        for method in ['joint_teacher','joint_initial','joint_ridge','X13']:
            expected={};actual={}
            for name in STRATA:
                kind='rescues' if name in ['both_wrong','lost'] else 'breaks';den=ss[name]['n']
                expected[name]=ss[name]['methods'][method][kind]/den*tt[name]['n'] if den else None
                actual[name]=tt[name]['methods'][method][kind]
            er=None if any(expected[s] is None for s in ['both_wrong','lost']) else expected['both_wrong']+expected['lost']
            hr=None if any(expected[s] is None for s in ['acquired','retained']) else expected['acquired']+expected['retained']
            record[method]=dict(expected_by_stratum=expected,observed_by_stratum=actual,
                expected_restoration_share=expected['lost']/er if er else None,observed_restoration_share=actual['lost']/(actual['lost']+actual['both_wrong']) if actual['lost']+actual['both_wrong'] else None,
                expected_net=er-hr if er is not None and hr is not None else None,observed_net=actual['both_wrong']+actual['lost']-actual['acquired']-actual['retained'])
        out[ref]=record
    return out


def statistics(rows,cfg):
    out={};rng=np.random.default_rng(20261023)
    for name in ['source',*cfg['datasets'],'target_all']:
        rr=[r for r in rows if (r['source'] if name=='source' else (not r['source'] if name=='target_all' else r['cohort']==name))]
        clusters=[[r for r in rr if r['focal_class']==i] for i in range(16)] if name=='source' else ([[r] for r in rr])
        if name=='target_all':
            ind=np.concatenate([rng.integers(i*20,(i+1)*20,(4000,20)) for i in range(4)],1)
            rr=sorted(rr,key=lambda r:(cfg['datasets'].index(r['cohort']),r['task_id']));clusters=[[r] for r in rr]
        else:ind=rng.integers(0,len(clusters),(4000,len(clusters)))
        raw=[]
        for c in clusters:
            v=[sum(r['nq'] for r in c)]
            v += [sum(r['correct']['joint_teacher']-r['correct'][m] for r in c) for m in ['joint_initial','joint_ridge']]
            for ref in ['initial','ridge']:
                for s in ['both_wrong','lost']:
                    v += [sum(r['strata'][ref][s][field] if field=='n' else r['strata'][ref][s]['methods']['joint_teacher']['rescues'] for r in c) for field in ['n','rescues']]
            raw.append(v)
        raw=np.array(raw,float);boot=raw[ind].sum(1);total=raw.sum(0);result={}
        for j,m in enumerate(['joint_initial','joint_ridge'],1):result['teacher_minus_'+m]=dict(mean_pp=float(total[j]*100/total[0]),descriptive_CI95_pp=np.quantile(boot[:,j]*100/boot[:,0],[.025,.975]).tolist())
        for ri,ref in enumerate(['initial','ridge']):
            start=3+ri*4;part={}
            for si,s in enumerate(['both_wrong','lost']):
                den=start+si*2;num=den+1;valid=boot[:,den]>0
                part[s]=dict(n=int(total[den]),rescues=int(total[num]),rate=float(total[num]/total[den]) if total[den] else None,
                    descriptive_CI95=np.quantile(boot[valid,num]/boot[valid,den],[.025,.975]).tolist() if valid.any() else None,undefined_draws=int((~valid).sum()))
            denom=boot[:,start+1]+boot[:,start+3];valid=denom>0
            part['restoration_share']=dict(share=float(total[start+3]/(total[start+1]+total[start+3])) if total[start+1]+total[start+3] else None,
                descriptive_CI95=np.quantile(boot[valid,start+3]/denom[valid],[.025,.975]).tolist() if valid.any() else None,undefined_draws=int((~valid).sum()))
            result[ref]=part
        out[name]=result
    return out


def analyze(run):
    start=time.monotonic();timer(120);reg=read(run/'registration.json');marker=read(run/'predictions_frozen_before_outcomes.json')
    assert marker['predictions_sha256']==sha(run/'predictions.npz') and marker['tasks_sha256']==sha(run/'tasks.json')
    with np.load(run/'predictions.npz') as z:bank={k:z[k] for k in z.files}
    tasks=read(run/'tasks.json');rows=[task_counts(t,bank) for t in tasks];cfg=reg['config'];groups={}
    for name in ['source',*cfg['datasets'],'target_all']:
        rr=[r for r in rows if (r['source'] if name=='source' else (not r['source'] if name=='target_all' else r['cohort']==name))];groups[name]=aggregate(rr)
    assert groups['source']['correct']['joint']==755 and groups['source']['correct']['joint_teacher']==776
    assert groups['target_all']['correct']['joint']==3964 and groups['target_all']['correct']['joint_teacher']==4090 and groups['target_all']['correct']['X13']==4058
    # Bootstrap arithmetic standardization using only source focal-pair resamples.
    rng=np.random.default_rng(20261023);draws=rng.integers(0,16,(4000,16));sr=[r for r in rows if r['source']]
    source_clusters=[[r for r in sr if r['focal_class']==i] for i in range(16)];transport={}
    for name in [*cfg['datasets'],'target_all']:
        v=standardized(groups['source'],groups[name]);transport[name]=v
        for ref in ['initial','ridge']:
            rates={}
            for state in STRATA:
                kind='rescues' if state in ['both_wrong','lost'] else 'breaks'
                raw=np.array([[sum(r['strata'][ref][state][f] if f=='n' else r['strata'][ref][state]['methods']['joint_teacher'][kind] for r in c) for f in ['n','event']] for c in source_clusters],float)
                b=raw[draws].sum(1);valid=b[:,0]>0;rate=np.full(4000,np.nan);rate[valid]=b[valid,1]/b[valid,0];rates[state]=rate
            rescue_new=rates['both_wrong']*groups[name]['strata'][ref]['both_wrong']['n'];rescue_lost=rates['lost']*groups[name]['strata'][ref]['lost']['n'];den=rescue_new+rescue_lost
            valid=np.isfinite(den)&(den>0);share=rescue_lost[valid]/den[valid]
            v[ref]['joint_teacher']['source_rate_bootstrap_expected_restoration_share']=dict(descriptive_CI95=np.quantile(share,[.025,.975]).tolist() if valid.any() else None,undefined_draws=int((~valid).sum()),draws=4000)
    result=dict(status='completed_pending_independent_audit',aggregate=groups,episodes=rows,statistics=statistics(rows,cfg),opportunity_standardization=transport,
        GPU_seconds=0,new_fits=0,new_visual_forwards=0,CPU_analysis_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm(),confirmation=False,new_method_claim=False,goal_complete=False)
    assert hwm()<cfg['budget']['host_memory_MiB']*1024**2
    write(run/'summary.json',result);signal.setitimer(signal.ITIMER_REAL,0)
    print({name:dict(correct=g['correct'],complementary=g['complementary']) for name,g in groups.items()})


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','analyze']);p.add_argument('--run');args=p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if args.stage=='prepare':prepare()
    else:analyze(ROOT/args.run)


if __name__=='__main__':main()
