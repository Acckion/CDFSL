"""Apply fixed source risk controls to the original archived target functions."""
from datetime import datetime,timezone
from pathlib import Path
import os,shutil,subprocess,sys,time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer
from source_context_value import sig,contrasts
from teacher_reference_span import hwm

CONFIG=ROOT/'experiments/configs/source_population_target_transfer.json';RUN_PATH=None


def summarize(rows,names):
    n=sum(r['n'] for r in rows);ch=sum(r['changes'] for r in rows);out=dict(n=n,changes=ch,methods={})
    for name in ['native','point_fusion',*names]:
        a={k:sum(r['methods'][name][k] for r in rows) for k in rows[0]['methods'][name]};a['accuracy']=a['correct']/n
        if name in names:
            a['mean_Brier']=a['Brier_sum']/ch;a['mean_NLL']=a['NLL_sum']/ch
        out['methods'][name]=a
    return out


def main():
    global RUN_PATH
    start=time.monotonic();cfg=read(CONFIG);timer(120);assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    sr=ROOT/cfg['source_run'];tr=ROOT/cfg['target_cache_run'];assert read(sr/'audit.json')['status']==read(tr/'audit.json')['status']=='passed'
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_population_target_transfer');run.mkdir();RUN_PATH=run;(run/'source').mkdir()
    files=[Path(__file__),CONFIG,ROOT/'scripts/source_context_value.py',ROOT/'scripts/teacher_reference_span.py',ROOT/'scripts/run_kd_readout_replication.py',ROOT/'scripts/audit_source_population_target_transfer.py',ROOT/'docs/EXPERIMENT_RULES.md']
    for p in files:shutil.copy2(p,run/'source'/p.name)
    pins={str(p):sha(p) for p in [sr/'models.npz',sr/'registration.json',sr/'summary.json',sr/'audit.json',tr/'predictions.npz',tr/'prediction_descriptors.json',tr/'summary.json',tr/'audit.json']}
    write(run/'registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),config=cfg,input_hashes=pins,source_hashes={str(p):sha(p) for p in files},
        command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,
        threads={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},all_source_models_already_frozen=True,old_target_tasks_development=True,target_labels_for_fitting=False))
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    desc=[d for d in read(tr/'prediction_descriptors.json') if d['cohort'].startswith('target_')];assert len(desc)==160
    with np.load(sr/'models.npz') as z:m={k:z[k] for k in z.files}
    with np.load(tr/'predictions.npz') as z:b={k:z[k] for d in desc for k in [d['key']+'__X',d['key']+'__A',d['key']+'__B']}
    pred={};names=cfg['arms']
    for d in desc:
        key=d['key'];x=b[key+'__X'][:,:13]
        for name in names:
            cols=m[name+'__columns'];z=np.column_stack([np.ones(len(x)),(x[:,cols]-m['mean'][cols])/m['std'][cols]])
            pred[key+'__'+name]=np.column_stack([sig(z@m[name+'__beta0']),sig(z@m[name+'__beta1'])])
    np.savez_compressed(run/'predictions.npz',**pred);write(run/'descriptors.json',desc)
    write(run/'predictions_frozen_before_target_truth_join.json',dict(predictions_sha256=sha(run/'predictions.npz'),source_model_sha256=sha(sr/'models.npz'),target_labels_used_for_selection=False))
    records=[];y=np.repeat(np.arange(5),15)
    for d in desc:
        key=d['key'];a=b[key+'__A'];bb=b[key+'__B'];ch=a!=bb;h=ch&(bb==y);bad=ch&(a==y);typ=np.where(a[ch]==y[ch],0,np.where(bb[ch]==y[ch],1,2))
        row=dict(d);row.update(n=75,changes=int(ch.sum()),methods={})
        for name in ['native','point_fusion',*names]:
            if name=='native':sel=np.zeros(75,bool)
            elif name=='point_fusion':sel=ch
            else:
                r,c=pred[key+'__'+name].T;g=r*c-(1-r);sel=ch&(g>0)
            hh=int((sel&h).sum());ww=int((sel&bad).sum());ac=int(sel.sum());random=ac/ch.sum()*int(h.sum()-bad.sum()) if ch.any() else 0.
            z=dict(correct=int((np.where(sel,bb,a)==y).sum()),accepted=ac,rescues=hh,breaks=ww,selection_excess=float(hh-ww-random))
            if name in names:
                p=np.column_stack([1-r,r*c,r*(1-c)])[ch]
                z.update(Brier_sum=float(((p-np.eye(3)[typ])**2).sum()),NLL_sum=float(-np.log(np.clip(p[np.arange(len(typ)),typ],1e-12,1)).sum()))
            row['methods'][name]=z
        records.append(row)
    agg={c:summarize([r for r in records if r['cohort']==c],names) for c in ['target_frozen','target_joint']}
    assert agg['target_joint']['methods']['native']['correct']==3964 and agg['target_joint']['methods']['point_fusion']['correct']==4090
    bydomain={c:{d:summarize([r for r in records if r['cohort']==c and r['dataset']==d],names) for d in cfg['datasets']} for c in agg}
    assert pins=={p:sha(p) for p in pins};assert hwm()<512*1024**2
    write(run/'summary.json',dict(status='completed_checked',aggregate=agg,by_dataset=bydomain,episodes=records,contrasts=contrasts(records,cfg),
        predictions_sha256=sha(run/'predictions.npz'),resources=dict(CPU_wall_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm(),GPU_seconds=0,new_fits=0,new_neural_fits=0),
        target_labels_for_fitting=False,confirmation=False,new_method_claim=False,goal_complete=False))
    print(str(run.relative_to(ROOT)));print({c:{n:v['correct'] for n,v in a['methods'].items()} for c,a in agg.items()})


if __name__=='__main__':
    try:main()
    except BaseException as e:
        if RUN_PATH is not None:write(RUN_PATH/'technical_failure.json',dict(type=type(e).__name__,message=str(e)))
        raise
