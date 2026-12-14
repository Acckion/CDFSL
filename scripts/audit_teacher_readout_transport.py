"""Replay teacher programs, all features/decisions, contrasts and case accounting."""
from pathlib import Path
import os,sys,time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer
from teacher_reference_span import hwm


def softmax(x):
    a=np.exp(x-x.max(axis=-1,keepdims=True));return a/a.sum(axis=-1,keepdims=True)


def normalized(x):
    a=x-x.mean(axis=-1,keepdims=True);return a/np.sqrt((a*a).sum(axis=-1,keepdims=True))


def main():
    start=time.monotonic();timer(120);assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    run=ROOT/sys.argv[1];s=read(run/'summary.json');reg=read(run/'registration.json');cfg=reg['config'];pins=reg['input_hashes']
    assert pins=={p:sha(Path(p)) for p in pins}
    write(run/'audit_registration.json',dict(command=[sys.executable,*sys.argv],script_sha256=sha(Path(__file__)),summary_sha256=sha(run/'summary.json')))
    with np.load(ROOT/cfg['source_risk_run']/'models.npz') as z:m13={k:z[k] for k in z.files}
    with np.load(ROOT/cfg['receiver_context_run']/'models.npz') as z:m14={k:z[k] for k in z.files}
    profiles=read(ROOT/cfg['receiver_context_run']/'support_profiles.json');rows={r['key']:r for r in s['episodes']}
    desc=read(run/'descriptors.json');proberr=0.;featerr=0.;paths=0;final={};candidates={}
    with np.load(ROOT/cfg['score_run']/'profiles_and_scores.npz') as bank,np.load(run/'predictions.npz') as saved:
        for d in desc:
            tid,key=d['task_id'],d['key'];q=bank[tid+'__teacher_logits'];base=bank[tid+('__native_logits' if d['cohort']=='target_joint' else '__frozen_full_logits')][25:]
            if d['program']=='single_head_expectation':tp=softmax(q[:,25:]).reshape(-1,5)
            elif d['program']=='probability_mean':tp=softmax(q[:,25:]).mean(axis=0)
            else:assert d['program']=='logit_mean';tp=softmax(q[:,25:].mean(axis=0))
            n=normalized(np.tile(base,(d['draws'],1)));t=normalized(np.log(tp));a=n.argmax(axis=1);b=(n+t).argmax(axis=1);top=tp.argmax(axis=1)
            bp=softmax(4*n);i=np.arange(len(a));ss=np.sort(bp,axis=1);ts=np.sort(tp,axis=1)
            correct=np.array([q[j%5,j].argmax()==j//5 for j in range(25)]);c=correct.reshape(5,5).sum(axis=1)
            x=np.stack([bp[i,a],bp[i,b],tp[i,a],tp[i,b],tp[i,top],bp[i,top],ss[:,-1]-ss[:,-2],ts[:,-1]-ts[:,-2],
                -(bp*np.log(bp)).sum(1)/np.log(5),-(tp*np.log(tp)).sum(1)/np.log(5),(top==b).astype(float),np.full(len(a),correct.mean()),np.log((c[b]+.5)/(5-c[a]+.5))],axis=1)
            np.testing.assert_array_equal(a,saved[key+'__A']);np.testing.assert_array_equal(b,saved[key+'__B']);featerr=max(featerr,float(np.abs(x-saved[key+'__X']).max()))
            y=np.tile(np.arange(75)//15,d['draws']);row=rows[key];change=a!=b;assert row['n']==len(y) and row['base_correct']==int((a==y).sum()) and row['changes']==int(change.sum())
            final[key]={};candidates[key]=b
            for name in row['methods']:
                if name=='native':selection=np.zeros(len(y),bool)
                elif name=='point_fusion':selection=change
                else:
                    model=m13 if name=='X13' else m14
                    if name=='X13':xx=x;b0,b1=model['X_class__beta0'],model['X_class__beta1']
                    else:
                        value=profiles[tid]['native'] if d['cohort']=='target_joint' else profiles[tid]['frozen'];xx=np.c_[x,np.full(len(y),value)];b0,b1=model['beta0'],model['beta1']
                    z=np.c_[np.ones(len(y)),(xx-model['mean'])/model['std']];r=1/(1+np.exp(-(z@b0)));c=1/(1+np.exp(-(z@b1)))
                    proberr=max(proberr,float(np.max(np.abs(np.c_[r,c]-saved[key+'__'+name]))));selection=change&(r*c+r-1>0)
                p=np.where(selection,b,a);final[key][name]=p
                h=int(np.sum(selection&(b==y)));w=int(np.sum(selection&(a==y)));k=int(selection.sum())
                actual=dict(correct=int((p==y).sum()),rescues=h,breaks=w,accepted=k,selection_excess=h-w-(k/change.sum()*int(np.sum(change&(b==y))-np.sum(change&(a==y))) if change.any() else 0.))
                if name in ['X13','X14']:
                    ps=np.c_[1-r,r*c,r-r*c][change];labels=np.where(a[change]==y[change],0,np.where(b[change]==y[change],1,2))
                    actual.update(Brier_sum=float(np.square(ps-np.eye(3)[labels]).sum()),NLL_sum=float(-np.log(np.clip(ps[np.arange(len(ps)),labels],1e-12,1)).sum()),predicted_gain_sum=float((r*c+r-1)[change].sum()))
                for k,v in actual.items():np.testing.assert_allclose(v,row['methods'][name][k],atol=2e-9,rtol=1e-10)
                paths+=1
    intervals=0
    for cohort in ['target_frozen','target_joint']:
        for subset,count in [('core80',20),('native8',2)]:
            rr=[r for r in s['episodes'] if r['cohort']==cohort and (subset=='core80' or r['native8'])]
            ids=sorted({r['task_id'] for r in rr},key=lambda tid:(cfg['datasets'].index(next(r['dataset'] for r in rr if r['task_id']==tid)),next(r['episode_id'] for r in rr if r['task_id']==tid)))
            lookup={(r['task_id'],r['program']):r for r in rr};dr=np.random.default_rng(20261023).integers(0,count,(4000,4,count));draw=(dr+np.arange(4)[None,:,None]*count).reshape(4000,-1)
            for program in ['single_head_expectation','logit_mean']:
                declared=s['contrasts'][cohort+'__'+subset][program+' minus probability_mean']
                for name,value in declared.items():
                    delta=[]
                    for tid in ids:
                        a=lookup[tid,program];b=lookup[tid,'probability_mean']
                        if name=='X13_minus_fusion_effect':
                            z=(a['methods']['X13']['correct']-a['methods']['point_fusion']['correct'])/a['n']-(b['methods']['X13']['correct']-b['methods']['point_fusion']['correct'])/b['n']
                        else:z=a['methods'][name]['correct']/a['n']-b['methods'][name]['correct']/b['n']
                        delta.append(100*z)
                    delta=np.array(delta);field='delta_pp' if name=='X13_minus_fusion_effect' else 'accuracy_delta_pp'
                    np.testing.assert_allclose(delta.mean(),value[field],atol=1e-12,rtol=0);np.testing.assert_allclose(np.percentile(delta[draw].mean(axis=1),[2.5,97.5]),value['descriptive_CI95_pp'],atol=1e-12,rtol=0);intervals+=1
    checks=0
    for e in s['candidate_decomposition']:
        stem=e['task_id']+'__'+e['cohort'];sk=stem+'__single_head_expectation';ek=stem+'__'+e['program'];same=candidates[sk].reshape(5,75)==np.broadcast_to(candidates[ek],(5,75));assert e['unchanged_candidate_records']==int(same.sum())
        for name,m in e['methods'].items():
            a=final[sk][name].reshape(5,75);b=np.broadcast_to(final[ek][name],(5,75));y=np.arange(75)//15;delta=(b==y).astype(int)-(a==y).astype(int)
            for k,v in [('unchanged_candidate_correct_delta',delta[same].sum()/5),('changed_candidate_correct_delta',delta[~same].sum()/5),('total_expected_correct_delta',delta.sum()/5)]:np.testing.assert_allclose(v,m[k],atol=1e-12,rtol=0)
            checks+=1
    assert proberr<1e-12 and featerr<1e-12;assert pins=={p:sha(Path(p)) for p in pins}
    write(run/'audit.json',dict(status='passed',readout_programs_replayed=len(desc),outcome_paths_replayed=paths,feature_max_error=featerr,probability_max_error=proberr,
        planned_intervals_replayed=intervals,candidate_decomposition_functions_replayed=checks,CPU_wall_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm(),new_fits=0,GPU_seconds=0))
    print(read(run/'audit.json'))


if __name__=='__main__':main()
