"""Independent transfer probabilities, decisions, proper scores and paired intervals."""
from pathlib import Path
import sys,time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer


def main():
    start=time.monotonic();run=Path(sys.argv[1]).resolve();reg=read(run/'registration.json');cfg=reg['config'];timer(120)
    result=read(run/'summary.json');write(run/'audit_registration.json',dict(command=[sys.executable,*sys.argv],source_sha256=sha(__file__),summary_sha256=sha(run/'summary.json')))
    for p,h in reg['source_hashes'].items():assert sha(p)==sha(run/'source'/Path(p).name)==h
    for p,h in reg['input_hashes'].items():assert sha(p)==h
    sr=ROOT/cfg['source_run'];tr=ROOT/cfg['target_cache_run'];assert read(sr/'audit.json')['status']==read(tr/'audit.json')['status']=='passed'
    with np.load(sr/'models.npz') as z:m={k:z[k] for k in z.files}
    with np.load(run/'predictions.npz') as z:pred={k:z[k] for k in z.files}
    desc=read(run/'descriptors.json');keys=[d['key'] for d in desc]
    with np.load(tr/'predictions.npz') as z:b={k:z[k] for key in keys for k in [key+'__X',key+'__A',key+'__B']}
    records={r['key']:r for r in result['episodes']};maxerr=0.;n=0
    for d in desc:
        key=d['key'];x=b[key+'__X'][:,:13];a=b[key+'__A'];bb=b[key+'__B'];y=np.repeat(np.arange(5),15);ch=a!=bb
        h=ch&(bb==y);bad=ch&(a==y);typ=np.where(a[ch]==y[ch],0,np.where(bb[ch]==y[ch],1,2));row=records[key]
        assert row['changes']==ch.sum()
        for name in ['native','point_fusion',*cfg['arms']]:
            if name=='native':sel=np.zeros(75,bool)
            elif name=='point_fusion':sel=ch
            else:
                cols=m[name+'__columns'];z=np.column_stack([np.ones(75),(x[:,cols]-m['mean'][cols])/m['std'][cols]])
                calc=np.column_stack([1/(1+np.exp(-(z@m[name+'__beta0']))),1/(1+np.exp(-(z@m[name+'__beta1'])))])
                error=float(np.max(abs(calc-pred[key+'__'+name])));assert error<1e-12;maxerr=max(maxerr,error)
                r,c=pred[key+'__'+name].T;sel=ch&(r*c>(1-r));p=np.column_stack([1-r,r*c,r*(1-c)])[ch]
                assert abs(row['methods'][name]['Brier_sum']-((p-np.eye(3)[typ])**2).sum())<1e-10
                assert abs(row['methods'][name]['NLL_sum']+np.log(np.clip(p[np.arange(len(typ)),typ],1e-12,1)).sum())<1e-9
            s=row['methods'][name];hh=int((sel&h).sum());ww=int((sel&bad).sum());ac=int(sel.sum())
            assert s['correct']==int((np.where(sel,bb,a)==y).sum()) and s['rescues']==hh and s['breaks']==ww and s['accepted']==ac
            random=ac/ch.sum()*int(h.sum()-bad.sum()) if ch.any() else 0.
            assert abs(s['selection_excess']-(hh-ww-random))<1e-10;n+=1
    for cohort,agg in result['aggregate'].items():
        rr=[r for r in records.values() if r['cohort']==cohort];assert agg['n']==6000 and agg['changes']==sum(r['changes'] for r in rr)
        for name,model in agg['methods'].items():
            for field in rr[0]['methods'][name]:assert abs(model[field]-sum(r['methods'][name][field] for r in rr))<1e-8
    draw=np.random.default_rng(20261023).integers(0,20,(4000,4,20))
    for cohort,groups in result['contrasts'].items():
        rr=sorted([r for r in records.values() if r['cohort']==cohort],key=lambda r:(cfg['datasets'].index(r['dataset']),r['episode_id']))
        den=np.array([r['changes'] for r in rr]).reshape(4,20);bd=np.stack([den[i][draw[:,i]] for i in range(4)],1).sum((1,2))
        for title,metrics in groups.items():
            arm,ctrl=title.split(' minus ')
            for metric,saved in metrics.items():
                field={'accuracy_pp':'correct','Brier':'Brier_sum','selection_excess_pp':'selection_excess'}[metric]
                z=np.array([r['methods'][arm][field]-r['methods'][ctrl][field] for r in rr]).reshape(4,20);boot=np.stack([z[i][draw[:,i]] for i in range(4)],1).sum((1,2))
                boot=boot/bd if metric=='Brier' else boot*100/6000
                np.testing.assert_allclose(saved['descriptive_CI95'],np.quantile(boot,[.025,.975]),rtol=0,atol=1e-10)
    assert result['aggregate']['target_frozen']['methods']['native']['correct']==3669 and result['aggregate']['target_frozen']['methods']['point_fusion']['correct']==3935
    assert not result['target_labels_for_fitting']
    write(run/'audit.json',dict(status='passed',independent_probability_max_error=maxerr,outcome_method_paths_replayed=n,paired_contrasts_replayed=4,
        frozen_target_original_endpoints_verified=True,CPU_wall_seconds=time.monotonic()-start,new_fits=0,GPU_seconds=0))
    print(read(run/'audit.json'))


if __name__=='__main__':main()
