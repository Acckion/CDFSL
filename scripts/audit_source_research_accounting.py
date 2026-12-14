"""Reproduce posthoc cohort accounting, strength ranges and cached native CV inventory."""
from pathlib import Path
import sys,time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer


def main():
    start=time.monotonic();timer(120)
    cr=ROOT/'experiments/runs/20261022T210654_405982Z_source_coupling_refit'
    pr=ROOT/'experiments/runs/20261022T211344_795960Z_source_population_coupling'
    tr=ROOT/'experiments/runs/20261022T211907_145961Z_source_population_target_transfer'
    support=ROOT/'experiments/runs/20261022T195436_687513Z_support_value_observability'
    native=ROOT/'experiments/runs/20261016T123409_403476Z_frozen_evidence_audit'
    write(tr/'posthoc_accounting_registration.json',dict(command=[sys.executable,*sys.argv],source_sha256=sha(__file__),posthoc=True,
        scope='Common-selectionoutcomepopulations,sourceandfrozen-targetsupport-strengthobservations,eightoldhonest-nativecachecompatibility. No fits.'))
    (tr/'posthoc_accounting_source.py').write_bytes(Path(__file__).read_bytes())
    with np.load(cr/'training.npz') as z:train={k:z[k] for k in z.files}
    with np.load(cr/'validation.npz') as z:val={k:z[k] for k in z.files}
    rows=[]
    for label,d,common in [('train_common',train,True),('validation_common',val,True),('validation_outside_common',val,False),('validation_all_changed',val,None)]:
        for ci,cell in enumerate(['T1R1','T1R4','T4R1','T4R4']):
            use=d['metadata'][:,1]==ci
            if label.startswith('validation') and common is not None:use&=d['metadata'][:,4]==int(common)
            a,b,y=[d[k][use] for k in ['A','B','Y']];aw=a!=y;h=b==y;bad=a==y;n=len(a)
            rows.append(dict(cohort=label,cell=cell,n=n,A_wrong=int(aw.sum()),rescues=int(h.sum()),breaks=int(bad.sum()),bothwrong=int((aw&~h).sum()),mean_action_value=float((h.sum()-bad.sum())/n) if n else None))
    assert rows==read(cr/'posthoc_training_cohort_accounting.json')['rows']
    with np.load(pr/'training.npz') as z:meta=z['metadata'];use=z['A']!=z['B']
    strength=meta[use,2:4];lo=strength.min(0);hi=strength.max(0);delta=strength[:,0]-strength[:,1]
    profiles=read(support/'support_profiles.json');ranges={}
    for d in ['CropDiseases','EuroSAT RGB','ISIC 2018 Task 3','ChestX']:
        pts=np.array([[r['profiles']['teacher_accuracy'],r['profiles']['frozen_accuracy']] for r in profiles.values() if r['dataset']==d]);t=pts[:,0]<lo[0]-1e-12;r=pts[:,1]<lo[1]-1e-12
        ranges[d]=dict(tasks=len(pts),teacher_below_source_min=int(t.sum()),frozen_receiver_below_source_min=int(r.sum()),both_below_source_min=int((t&r).sum()),teacher_minus_frozen_profile_outside_source_range=int(((pts[:,0]-pts[:,1]<delta.min()-1e-12)|(pts[:,0]-pts[:,1]>delta.max()+1e-12)).sum()))
    assert ranges==read(pr/'posthoc_strength_range_accounting.json')['target_frozen_profiles']
    assert read(native/'audit.json')['status']=='passed'
    ntasks=read(native/'tasks.json');conditions=[__import__('json').loads(s) for s in (native/'full_conditions.jsonl').read_text().splitlines()]
    source_tasks=read(ROOT/read(support/'registration.json')['config']['feature_run']/'tasks.json');source_tasks={t['task_id']:t for t in source_tasks}
    with np.load(support/'profiles_and_scores.npz') as z:current={t['task_id']:z[t['task_id']+'__native_logits'] for t in ntasks}
    inventory=[];verified_files=0
    for task in ntasks:
        tid=task['task_id'];assert task['assignments']==source_tasks[tid]['assignments']
        with np.load(native/task['cache']) as z:j5=z['J5']
        bitexact=np.array_equal(j5,current[tid]);error=float(np.max(abs(j5-current[tid])))
        cc=sorted([r for r in conditions if r['task_id']==tid],key=lambda r:r['fold']);assert len(cc)==5
        correct=0
        for row in cc:
            f=row['fold'];held=np.array(row['held_support_indices']);fitted=np.array(row['training_support_indices'])
            np.testing.assert_array_equal(held,np.arange(5)*5+f);assert len(fitted)==20 and not set(held)&set(fitted)
            assert set(held)|set(fitted)==set(range(25))
            fp=native/row['output'];assert sha(fp)==row['output_sha256']
            with np.load(fp) as z:scores=z['J4_held_scores']
            correct+=int((scores.argmax(1)==np.arange(5)).sum());verified_files+=1
        inventory.append(dict(task_id=tid,dataset=task['dataset'],current_full_model_bitexact=bitexact,current_full_model_max_error=error,
            honest_J4_OOF_accuracy=correct/25,current_manifest_identical=True,folds=5))
    write(tr/'posthoc_accounting_audit.json',dict(status='passed',cohort_rows_reproduced=len(rows),cohort_accounting_sha256=sha(cr/'posthoc_training_cohort_accounting.json'),
        strength_range_accounting_sha256=sha(pr/'posthoc_strength_range_accounting.json'),source_strength_min=lo.tolist(),source_strength_max=hi.tolist(),target_frozen_strength=ranges,
        native_fold_cache_inventory=inventory,verified_native_fold_files=verified_files,current_full_native_bitexact_tasks=sum(r['current_full_model_bitexact'] for r in inventory),
        native_inventory_scope='Onlyeightoldepisode0/1tasks. Proper4shotheldsupportvalidationoforiginaladaptation;doesnotvalidatefull5shotwithouttransferassumption orall80tasks.',
        CPU_wall_seconds=time.monotonic()-start,new_fits=0,GPU_seconds=0,target_query_labels_for_fitting=False))
    print(read(tr/'posthoc_accounting_audit.json'))


if __name__=='__main__':main()
