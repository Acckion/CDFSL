"""Independently replay honest receiver contexts and the fixed risk decisions."""
from pathlib import Path
import os, sys, time
import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha, timer
from teacher_reference_span import hwm


def prob(x, mu, sd, b0, b1):
    z=np.c_[np.ones(len(x)),(x-mu)/sd]
    return np.c_[1/(1+np.exp(-(z@b0))),1/(1+np.exp(-(z@b1)))]


def check_counts(a,b,y,pred,row):
    ch=a!=b;assert int(ch.sum())==row['changes'];den=int(ch.sum())
    for name,m in row['methods'].items():
        if name=='native':mask=np.zeros(len(a),bool)
        elif name=='point_fusion':mask=ch
        else:
            r,c=pred[name].T;mask=ch&((r*c+r-1)>0)
        helpful=int(np.sum(mask&(b==y)));harmful=int(np.sum(mask&(a==y)));n=int(mask.sum())
        expected=dict(rescues=helpful,breaks=harmful,accepted=n,correct=row['base_correct']+helpful-harmful,
            selection_excess=helpful-harmful-(n/den*int(np.sum(ch&(b==y))-np.sum(ch&(a==y))) if den else 0.))
        if name in pred:
            r,c=pred[name][ch].T
            pp=np.stack((1-r,r*c,r-r*c),axis=1)
            labels=np.where(a[ch]==y[ch],0,np.where(b[ch]==y[ch],1,2))
            expected.update(Brier_sum=float(np.square(pp-np.eye(3)[labels]).sum()),
                NLL_sum=float(-np.log(np.maximum(pp[np.arange(len(pp)),labels],1e-12)).sum()),
                predicted_gain_sum=float((r*c+r-1).sum()))
        for k,v in expected.items():np.testing.assert_allclose(v,m[k],atol=1e-9,rtol=1e-10,err_msg=name+' '+k)
    return len(row['methods'])


def main():
    start=time.monotonic();timer(120);assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    run=ROOT/sys.argv[1];s=read(run/'summary.json');reg=read(run/'registration.json');cfg=reg['config']
    sr,fr,tc,nr,ob=[ROOT/cfg[k] for k in ['source_run','factorial_run','target_cache_run','native_fold_run','observability_run']]
    pins=read(run/'final_input_hashes.json');assert pins=={p:sha(Path(p)) for p in pins}
    write(run/'audit_registration.json',dict(command=[sys.executable,*sys.argv],script_sha256=sha(Path(__file__)),summary_sha256=sha(run/'summary.json'),model_sha256=sha(run/'models.npz')))
    with np.load(sr/'training.npz') as z:tr={k:z[k] for k in z.files}
    with np.load(sr/'validation.npz') as z:va={k:z[k] for k in z.files}
    with np.load(sr/'models.npz') as z:old={k:z[k] for k in z.files}
    with np.load(run/'models.npz') as z:m={k:z[k] for k in z.files}
    with np.load(run/'predictions.npz') as z:pred={k:z[k] for k in z.files}
    with np.load(run/'source_receiver_profile.npz') as z:profiles={k:z[k] for k in z.files}
    parent=read(fr/'summary.json');train_rows=[r for r in parent['episodes'] if r['split']=='train']
    assert len(train_rows)==256
    expected=np.array([[[r['OOF']['R1']/25,r['OOF']['R4']/25,r['OOF']['R1']/25,r['OOF']['R4']/25]]*125 for r in train_rows]).reshape(-1)
    np.testing.assert_array_equal(expected,profiles['train']);np.testing.assert_array_equal(expected,tr['metadata'][:,3])
    desc=read(sr/'descriptors.json');vp=np.zeros(len(va['A']));cells=['T1R1','T1R4','T4R1','T4R4']
    with np.load(fr/'scores_and_predictions.npz') as bank:
        for gi,d in enumerate(desc):
            for ci,cell in enumerate(cells):
                scores=bank[d['task_id']+'__'+d['mode']+'__R'+cell[3]];good=[]
                for c in range(5):
                    for j in range(5):good.append(int(scores[j,5*c+j].argmax()==c))
                vp[(va['metadata'][:,0]==gi)&(va['metadata'][:,1]==ci)]=sum(good)/25
    np.testing.assert_array_equal(vp,profiles['validation'])
    xx=np.c_[tr['X'],expected];xv=np.c_[va['X'],vp];eligible=tr['A']!=tr['B'];w0=tr['C_weight']*eligible
    mu=np.r_[old['mean'],np.sum(w0*expected)/w0.sum()]
    sd=np.r_[old['std'],np.sqrt(np.sum(w0*(expected-mu[-1])**2)/w0.sum())]
    np.testing.assert_allclose(mu,m['mean'],atol=1e-15,rtol=0);np.testing.assert_allclose(sd,m['std'],atol=1e-15,rtol=0)
    np.testing.assert_array_equal(m['mean'][:13],old['mean']);np.testing.assert_array_equal(m['std'][:13],old['std'])
    design=np.c_[np.ones(len(xx)),(xx-m['mean'])/m['std']];penalty=np.r_[0.,np.ones(14)]
    use=(tr['X_weight']>0)&eligible;wrong=tr['A']!=tr['Y'];gradients=[]
    for mask,y,mass,beta in [(use,wrong,82,m['beta0']),(use&wrong,tr['B']==tr['Y'],65,m['beta1'])]:
        w=tr['X_weight'][mask];w=w*mass/w.sum();z=design[mask];q=1/(1+np.exp(-(z@beta)))
        grad=z.T@(w*(q-y[mask]))+penalty*beta;gradients.append(float(np.abs(grad).max()));assert gradients[-1]<1e-5
    err=0.
    for name,x,b0,b1 in [('X13',va['X'],old['X_class__beta0'],old['X_class__beta1']),('X14_actual',xv,m['beta0'],m['beta1']),('X14_neutral',np.c_[va['X'],np.full(len(xv),m['mean'][-1])],m['beta0'],m['beta1'])]:
        useold=name=='X13';p=prob(x,old['mean'] if useold else m['mean'],old['std'] if useold else m['std'],b0,b1)
        err=max(err,float(np.max(np.abs(p-pred['source__'+name]))))
    native_tasks=read(nr/'tasks.json');fs=[__import__('json').loads(v) for v in (nr/'full_conditions.jsonl').read_text().splitlines()]
    table=read(run/'support_profiles.json');verified=0
    with np.load(ob/'profiles_and_scores.npz') as z,np.load(run/'support_scores.npz') as saved:
        for t in native_tasks:
            tid=t['task_id'];sc=np.zeros((25,5));count=np.zeros(25,int)
            for f in fs:
                if f['task_id']!=tid:continue
                held=f['held_support_indices'];train=f['training_support_indices'];assert not set(held)&set(train)
                assert sorted(held+train)==list(range(25)) and len(train)==20 and len(held)==5
                assert f['fresh_model_and_optimizers'] and not f['excluded_labels_passed_to_model']
                p=nr/f['output'];assert sha(p)==f['output_sha256']
                with np.load(p) as q:sc[held]=q['J4_held_scores'];count[held]+=1
                verified+=1
            assert (count==1).all();np.testing.assert_array_equal(sc,saved[tid+'__native'])
            y=np.repeat(np.arange(5),5)
            for role,scores in [('native',sc),('frozen',z[tid+'__held_frozen']),('teacher',z[tid+'__held_teacher'])]:
                np.testing.assert_array_equal(scores,saved[tid+'__'+role]);assert (scores.argmax(1)==y).mean()==table[tid][role]
            with np.load(nr/t['cache']) as q:np.testing.assert_array_equal(q['J5'],z[tid+'__native_logits'])
    targetdesc=read(run/'target_descriptors.json');targetpaths=0
    with np.load(tc/'predictions.npz') as bank:
        for d in targetdesc:
            k=d['key'];xx=bank[k+'__X'][:,:13];p=table[d['task_id']];actual=p['native'] if d['cohort']=='target_joint' else p['frozen']
            for arm,value in [('X14_actual',actual),('X14_frozen',p['frozen']),('X14_neutral',float(m['mean'][-1]))]:
                rc=prob(np.c_[xx,np.full(75,value)],m['mean'],m['std'],m['beta0'],m['beta1'])
                err=max(err,float(np.max(np.abs(rc-pred[k+'__'+arm]))))
            rc=prob(xx,old['mean'],old['std'],old['X_class__beta0'],old['X_class__beta1'])
            err=max(err,float(np.max(np.abs(rc-pred[k+'__X13']))))
            row=next(r for r in s['target_episodes'] if r['task_id']==d['task_id'] and r['cohort']==d['cohort'])
            a,b=bank[k+'__A'],bank[k+'__B'];y=np.repeat(np.arange(5),15);assert row['base_correct']==int(np.sum(a==y))
            targetpaths+=check_counts(a,b,y,{n:pred[k+'__'+n] for n in ['X13','X14_actual','X14_frozen','X14_neutral']},row)
    sourcepaths=0
    for row in s['source_episodes']:
        gi=next(i for i,d in enumerate(desc) if d['task_id']==row['task_id'] and d['mode']==row['mode']);ci=cells.index(row['cell'])
        mask=(va['metadata'][:,0]==gi)&(va['metadata'][:,1]==ci)
        sourcepaths+=check_counts(va['A'][mask],va['B'][mask],va['Y'][mask],{n:pred['source__'+n][mask] for n in ['X13','X14_actual','X14_neutral']},row)
    assert err<1e-12 and pins=={p:sha(Path(p)) for p in pins}
    assert hwm()<768*1024**2
    write(run/'audit.json',dict(status='passed',source_training_profiles_replayed=len(expected),source_validation_profiles_replayed=len(vp),
        real_native_fold_files_replayed=verified,native_complete_model_parity_tasks=8,risk_heads_checked=2,objective_gradient_max=max(gradients),
        probability_max_error=err,source_outcome_paths_replayed=sourcepaths,target_outcome_paths_replayed=targetpaths,
        CPU_wall_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm(),new_fits=0,GPU_seconds=0))
    print(read(run/'audit.json'))


if __name__=='__main__':main()
