"""Independent SVD, cohort, outcome and paired-statistics audit of source crossing."""
from pathlib import Path
import sys,time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer
from teacher_reference_span import hwm


def normalize(x):
    x=x-x.mean(-1,keepdims=True);return x/np.linalg.norm(x,axis=-1,keepdims=True)


def primal(x,idx):
    x=np.asarray(x,float);x=x/np.linalg.norm(x,axis=1,keepdims=True);mu=x[idx].mean(0);c=x[idx]-mu
    u,s,vh=np.linalg.svd(c,full_matrices=False);lam=.8*np.mean(np.einsum('ij,ij->i',c,c))
    weights=vh.T@((s/(s*s+lam))[:,None]*(u.T@(np.eye(5)[idx//5]-.2)))
    return .8+4*(x-mu)@weights


def counts(a,b,y,saved):
    yy=np.broadcast_to(y,a.shape);h=(a!=yy)&(b==yy);bad=(a==yy)&(b!=yy)
    v=dict(scored_records=a.size,base_correct=int((a==yy).sum()),fusion_correct=int((b==yy).sum()),changes=int((a!=b).sum()),
        rescues=int(h.sum()),breaks=int(bad.sum()),outside_pair=int(((a!=b)&(a!=yy)&(b!=yy)).sum()))
    assert all(saved[k]==n for k,n in v.items())
    assert abs(saved['gain']-(v['rescues']-v['breaks'])/a.size)<1e-12


def effect(r,k):
    c=r['full'];gain={s:(v['fusion_correct']-v['base_correct'])/125 for s,v in c.items()}
    return {
        'teacher_query_T4_minus_T1':(r['teacher_correct']['T4']-r['teacher_correct']['T1'])/125,
        'teacher_OOF_T4_minus_T1':(r['OOF']['T4']-r['OOF']['T1'])/25,
        'receiver_query_R4_minus_R1':(r['receiver_correct']['R4']-r['receiver_correct']['R1'])/125,
        'teacher_effect_at_R1':gain['T4R1']-gain['T1R1'],'teacher_effect_at_R4':gain['T4R4']-gain['T1R4'],
        'receiver_effect_at_T1':gain['T1R4']-gain['T1R1'],'receiver_effect_at_T4':gain['T4R4']-gain['T4R1'],
        'interaction':gain['T4R4']-gain['T1R4']-gain['T4R1']+gain['T1R1']}[k]


def main():
    start=time.monotonic();run=Path(sys.argv[1]).resolve();reg=read(run/'registration.json');cfg=reg['config'];timer(cfg['budget']['CPU_audit_seconds'])
    summary=read(run/'summary.json');write(run/'audit_registration.json',dict(command=[sys.executable,*sys.argv],source_sha256=sha(__file__),summary_sha256=sha(run/'summary.json')))
    for p,h in reg['source_hashes'].items():assert sha(p)==sha(run/'source'/Path(p).name)==h
    for p,h in reg['input_hashes'].items():assert sha(p)==h
    assert read(run/'smoke.json')['status']=='passed'
    freeze=read(run/'predictions_frozen_before_query_outcome_accounting.json');assert sha(run/'scores_and_predictions.npz')==summary['predictions_sha256']==freeze['predictions_sha256']
    pp=read(ROOT/cfg['parent_result']);pr=ROOT/pp['run'];pc=read(pr/'registration.json')['config'];tasks=read(ROOT/pc['paired_tasks_run']/'tasks.json')
    with np.load(run/'scores_and_predictions.npz',allow_pickle=False) as z:bank={k:z[k] for k in z.files}
    with np.load(pr/'scores.npz',allow_pickle=False) as z:old={k:z[k] for k in z.files}
    with np.load(ROOT/pc['qwen_run']/'source_qwen_features.npz',allow_pickle=False) as z:tv={k:z[k] for k in z.files}
    with np.load(ROOT/pc['source_features_run']/'source_features.npz',allow_pickle=False) as z:rv={k:z[k] for k in ['train_X','validation_X']}
    selected=[t for split in ['train','validation'] for t in [t for t in tasks if t['split']==split][:2]]
    maxerr=0.;svds=0
    for t in selected:
        for mode in ['uniform','similar']:
            key=t['task_id']+'__'+mode;rows=np.array(t[mode]['rows'])
            for name,mat in [('T',tv[t['split']+'_V'][rows]),('R',rv[t['split']+'_X'][rows])]:
                for fold in range(5):
                    for shot in [1,4]:
                        idx=(np.arange(5)*5+(fold+1)%5) if shot==1 else np.array([j for j in range(25) if j%5!=fold])
                        e=float(np.max(abs(primal(mat,idx)-bank[key+'__'+name+str(shot)][fold])));assert e<1e-10
                        maxerr=max(maxerr,e);svds+=1
    assert svds==160
    records={(r['task_id'],r['mode']):r for r in summary['episodes']};paths=0
    for t in tasks:
        assert t['uniform']['focal_local']==t['similar']['focal_local'];f=t['uniform']['focal_local']
        assert t['uniform']['support'][f]==t['similar']['support'][f] and t['uniform']['query'][f]==t['similar']['query'][f]
        for mode in ['uniform','similar']:
            key=t['task_id']+'__'+mode;r=records[(t['task_id'],mode)];y=np.repeat(np.arange(5),5);focal=np.arange(f*5,f*5+5)
            for name,oldname in [('T4','teacher'),('R4','frozen'),('fullR','full')]:np.testing.assert_array_equal(bank[key+'__'+name],old[key+'__'+oldname])
            for name in ['T1','T4','R1','R4']:
                q=bank[key+'__'+name];idx=np.arange(25);held=np.stack([q[i%5,i] for i in idx])
                assert r['OOF'][name]==int((held.argmax(1)==idx//5).sum())
                correct=int((q[:,25:].argmax(-1)==y).sum())
                assert r['teacher_correct' if name.startswith('T') else 'receiver_correct'][name]==correct
            assert r['focal_teacher_correct']==int((bank[key+'__T4'][:,25+focal].argmax(-1)==f).sum())
            actual={}
            for ts in [1,4]:
                for rs in [1,4]:
                    cell=f'T{ts}R{rs}';q=bank[key+f'__T{ts}'][:,25:];base=bank[key+f'__R{rs}'][:,25:]
                    a=base.argmax(-1);b=(normalize(base)+normalize(q)).argmax(-1)
                    np.testing.assert_array_equal(a,bank[key+'__'+cell+'__A']);np.testing.assert_array_equal(b,bank[key+'__'+cell+'__B'])
                    counts(a,b,y,r['full'][cell]);counts(a[:,focal],b[:,focal],np.full(5,f),r['focal'][cell]);actual[cell]=(a,b);paths+=1
            for rs in ['R1','R4']:
                a,b1=actual['T1'+rs];a4,b4=actual['T4'+rs];np.testing.assert_array_equal(a,a4)
                wrong=a!=y;common=(a!=b1)&(a!=b4);use=common&wrong
                c=dict(base_wrong=int(wrong.sum()),common_changes=int(common.sum()),common_base_wrong=int(use.sum()),
                    all_Awrong_rescue_T1=int(((b1==y)&wrong).sum()),all_Awrong_rescue_T4=int(((b4==y)&wrong).sum()),
                    common_rescue_T1=int(((b1==y)&use).sum()),common_rescue_T4=int(((b4==y)&use).sum()),
                    naive_changed_Awrong_T1=int(((b1!=a)&wrong).sum()),naive_changed_Awrong_T4=int(((b4!=a)&wrong).sum()))
                assert c==r['fixed_cohorts'][rs]
            q=bank[key+'__T4'];prob=np.exp(q-q.max(-1,keepdims=True));prob/=prob.sum(-1,keepdims=True);mean=prob.mean(0)
            base=bank[key+'__fullR'];counts(base[25:].argmax(-1),(normalize(base)+normalize(np.log(mean)))[25:].argmax(-1),y,r['deployment_reference'])
    assert paths==1792
    for split,nc in [('train',64),('validation',16)]:
        draws=np.random.default_rng(np.random.SeedSequence([20261023,nc])).integers(0,nc,(4000,nc))
        for mode in ['uniform','similar']:
            rr=[r for r in records.values() if r['split']==split and r['mode']==mode];a=summary['aggregate'][split][mode]
            for cell,z in a['cells'].items():
                for k in ['scored_records','base_correct','fusion_correct','changes','rescues','breaks','outside_pair']:assert z[k]==sum(r['full'][cell][k] for r in rr)
            for name,saved in summary['contrasts'][split][mode].items():
                if '__' not in name:
                    z=np.array([sum(effect(r,name) for r in rr if r['focal_class']==c)/(2 if split=='train' else 6) for c in range(nc)])
                    boot=np.take(z,draws).mean(1)*100;actual=z.mean()*100
                    assert abs(saved['mean_pp']-actual)<1e-10
                    np.testing.assert_allclose(saved['descriptive_CI95_pp'],np.quantile(boot,[.025,.975]),rtol=0,atol=1e-10)
                else:
                    receiver,cohort=name.split('__');den='base_wrong' if cohort=='all_fixed_Awrong' else 'common_base_wrong'
                    pfx='all_Awrong' if cohort=='all_fixed_Awrong' else 'common'
                    vals=np.array([[sum(r['fixed_cohorts'][receiver][k] for r in rr if r['focal_class']==c) for k in [den,pfx+'_rescue_T1',pfx+'_rescue_T4']] for c in range(nc)])
                    total=vals.sum(0);np.testing.assert_array_equal(total,[saved['denominator'],saved['rescue_T1'],saved['rescue_T4']])
                    boot=vals[draws].sum(1);valid=boot[:,0]>0;assert saved['undefined_bootstrap_draws']==int((~valid).sum())
                    if valid.any():np.testing.assert_allclose(saved['descriptive_CI95_pp'],np.quantile((boot[valid,2]-boot[valid,1])*100/boot[valid,0],[.025,.975]),rtol=0,atol=1e-10)
                    else:assert saved['descriptive_CI95_pp'] is None
        for name,saved in summary['contrasts'][split]['same_focal_mode_contrast_T4R4'].items():
            z=[]
            for c in range(nc):
                mm=[]
                for tid in sorted(set(r['task_id'] for r in records.values() if r['split']==split and r['focal_class']==c)):
                    pair=[records[(tid,mode)] for mode in ['uniform','similar']]
                    def val(r):
                        if name=='teacher_accuracy':return r['focal_teacher_correct']/25
                        f=r['focal']['T4R4'];return f['base_correct']/25 if name=='receiver_accuracy' else (f['fusion_correct']-f['base_correct'])/25
                    mm.append(val(pair[1])-val(pair[0]))
                z.append(np.mean(mm))
            z=np.array(z);assert abs(saved['similar_minus_uniform_pp']-z.mean()*100)<1e-10
            np.testing.assert_allclose(saved['descriptive_CI95_pp'],np.quantile(np.take(z,draws).mean(1)*100,[.025,.975]),rtol=0,atol=1e-10)
    assert not summary['target_query_outcomes_read'] and reg['input_hashes']=={p:sha(p) for p in reg['input_hashes']}
    write(run/'audit.json',dict(status='passed',real_SVD_checks=svds,SVD_max_error=maxerr,factorial_outcome_paths_replayed=paths,
        support_profiles_replayed=1792,original_deployment_paths_replayed=448,all_declared_statistics_replayed=True,
        CPU_wall_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm(),GPU_seconds=0,new_risk_fits=0))
    print(read(run/'audit.json'))


if __name__=='__main__':main()
