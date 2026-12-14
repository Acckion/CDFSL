"""Posthoc decision accounting plus independent bootstrap/support-outcome checks."""
import json
from pathlib import Path
import shutil,sys,time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer


def main():
    start=time.monotonic();timer(120);run=ROOT/sys.argv[1];s=read(run/'summary.json');cfg=read(run/'registration.json')['config']
    assert read(run/'audit.json')['status']=='passed'
    shutil.copy2(Path(__file__),run/'posthoc_accounting_source.py')
    write(run/'posthoc_accounting_registration.json',dict(script_sha256=sha(Path(__file__)),summary_sha256=sha(run/'summary.json'),
        command=[sys.executable,*sys.argv],posthoc=True,new_fits=0,GPU_seconds=0))
    intervals=0
    for source in [True,False]:
        rows=s['source_episodes'] if source else s['target_episodes']
        groups=list(s['source_contrasts'] if source else s['target_contrasts'])
        for group in groups:
            if source:
                mode,cell=group.split('__');rr=[r for r in rows if r['mode']==mode and r['cell']==cell]
                classes=range(16);buckets=[[r for r in rr if r['focal_class']==i] for i in classes]
                draw=np.random.default_rng(20261023).integers(0,16,(4000,16))
            else:
                rr=sorted([r for r in rows if r['cohort']==group],key=lambda r:(cfg['datasets'].index(r['dataset']),r['episode_id']))
                buckets=[[r] for r in rr];q=np.random.default_rng(20261023).integers(0,2,(4000,4,2));draw=(q+np.arange(4)[None,:,None]*2).reshape(4000,8)
            expected=(s['source_contrasts'] if source else s['target_contrasts'])[group]
            for contrast,declared in expected.items():
                arm,control=contrast.split(' minus ');den=sum(r['n'] for r in rr)
                counts=np.array([sum(r['methods'][arm]['correct']-r['methods'][control]['correct'] for r in b) for b in buckets])
                np.testing.assert_allclose(counts.sum()*100/den,declared['accuracy_delta_pp'],atol=1e-12,rtol=0)
                ci=np.percentile(counts[draw].sum(axis=1)*100/den,[2.5,97.5])
                np.testing.assert_allclose(ci,declared['descriptive_CI95_pp'],atol=1e-12,rtol=0);intervals+=1
    profiles=read(run/'support_profiles.json');checks=0
    with np.load(run/'support_scores.npz') as bank:
        for tid,p in profiles.items():
            def norm(x):
                c=x-x.mean(axis=1,keepdims=True);length=np.linalg.norm(c,axis=1,keepdims=True)
                return np.divide(c,length,out=np.zeros_like(c),where=length>1e-15)
            teacher=norm(bank[tid+'__teacher']);y=np.arange(25)//5
            for role in ['native','frozen']:
                x=bank[tid+'__'+role];a=x.argmax(axis=1);b=(norm(x)+teacher).argmax(axis=1);ch=a!=b
                h=int(np.count_nonzero(ch&(b==y)));w=int(np.count_nonzero(ch&(a==y)))
                z=p['support_fusion'][role]
                for k,v in dict(scored_records=25,base_correct=int((a==y).sum()),fusion_correct=int((b==y).sum()),changes=int(ch.sum()),rescues=h,breaks=w,outside_pair=int(np.count_nonzero(ch&(a!=y)&(b!=y))),gain=(h-w)/25).items():
                    np.testing.assert_allclose(z[k],v,atol=1e-12,rtol=0)
                checks+=1
    tc=ROOT/cfg['target_cache_run'];detail=[]
    with np.load(run/'predictions.npz') as pred,np.load(tc/'predictions.npz') as old:
        for r in s['target_episodes']:
            if r['cohort']!='target_joint':continue
            tid=r['task_id'];k=tid+'__target_joint';a=old[k+'__A'];b=old[k+'__B'];y=np.arange(75)//15
            selected={};choices={}
            for name in ['X14_actual','X14_frozen']:
                rr,cc=pred[k+'__'+name].T;selected[name]=(a!=b)&(rr*cc+rr-1>0);choices[name]=np.where(selected[name],b,a)
            p,q=choices['X14_actual'],choices['X14_frozen'];diff=p!=q
            z=dict(task_id=tid,dataset=r['dataset'],honest_native_fourshot_accuracy=profiles[tid]['native'],honest_frozen_fourshot_accuracy=profiles[tid]['frozen'],
                full_native_fiveshot_query_accuracy=float((a==y).mean()),changed_decisions=int(diff.sum()),
                gained_correct=int(np.count_nonzero(diff&(p==y))),lost_correct=int(np.count_nonzero(diff&(q==y))),both_wrong=int(np.count_nonzero(diff&(p!=y)&(q!=y))),
                changed_image_rows=(np.flatnonzero(diff)+25).tolist())
            assert z['gained_correct']-z['lost_correct']==r['methods']['X14_actual']['correct']-r['methods']['X14_frozen']['correct'];detail.append(z)
    recovery=read(run/'technical_recovery.json');parent=ROOT/recovery['parent_run']
    assert read(parent/'registration.json')['config']==cfg
    with np.load(parent/'models.npz') as a,np.load(run/'models.npz') as b:
        assert set(a.files)==set(b.files)
        for key in a.files:np.testing.assert_array_equal(a[key],b[key])
    parent_hashes={str(p.relative_to(ROOT)):sha(p) for p in [parent/'registration.json',parent/'models.npz',parent/'models_frozen_before_query_recount.json',parent/'technical_failure.json']}
    result=dict(status='passed',planned_intervals_reproduced=intervals,support_fusion_functions_reproduced=checks,
        technical_recovery_parameters_bitexact=True,recovery_input_hashes=parent_hashes,
        target_joint_context_decisions=detail,net_context_changes=dict(gained_correct=sum(r['gained_correct'] for r in detail),lost_correct=sum(r['lost_correct'] for r in detail),
            total_changed_decisions=sum(r['changed_decisions'] for r in detail)),
        interpretation='Posthoc cases explain fixed context-input effects. Honest four-shot OOF and full five-shot query functions differ; sampling uncertainty and training-family changes remain distinct possible causes.',
        CPU_wall_seconds=time.monotonic()-start,new_fits=0,GPU_seconds=0)
    write(run/'posthoc_accounting_audit.json',result);print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
