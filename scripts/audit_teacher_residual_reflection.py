"""Independent QR/lstsq replay of a frozen geometric counterfactual, CPU only."""
import argparse
import os
import sys
import time
from pathlib import Path
import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha, timer


def audit(run):
    start=time.monotonic();registration=read(run/'registration.json');cfg=registration['config'];timer(cfg['budget']['CPU_audit_seconds'])
    for category in ['input_hashes','source_hashes']:
        for p,h in registration[category].items():assert sha(Path(p))==h,p
    frozen=read(run/'predictions_frozen_before_outcomes.json');assert sha(run/'predictions.npz')==frozen['predictions_sha256']
    assert sha(run/'tasks.json')==frozen['tasks_sha256']
    summary=read(run/'summary.json');tasks=read(run/'tasks.json');rows={r['key']:r for r in summary['episodes']}
    totals={};maxerr=0.;matrices=0;action_predictions=0
    with np.load(run/'predictions.npz') as z:
        for t in tasks:
            k=t['key'];a=z[k+'__original_predictions'];b=z[k+'__reflected_predictions'];n=len(a)
            y=np.tile(np.repeat(np.arange(5),5),2) if t['pool']=='target_BC' else np.repeat(np.arange(5),n//5)
            row=rows[k];native=z[k+'__native_predictions'];pooled=z[k+'__pooled_predictions']
            for i in range(n):
                # Independent least-squares removal of anchor components.
                anchors=np.column_stack([np.ones(5)/np.sqrt(5),z[k+'__n'][i],z[k+'__p'][i],z[k+'__m'][i]/np.linalg.norm(z[k+'__m'][i])])
                hh=z[k+'__h'][:,i]
                coeff=np.linalg.lstsq(anchors,hh.T,rcond=cfg['rank_relative_tolerance'])[0]
                expected=2*(anchors@coeff).T-hh
                err=float(np.max(abs(expected-z[k+'__reflected'][:,i])));maxerr=max(maxerr,err)
                assert err<cfg['invariant_absolute_tolerance']
                np.testing.assert_array_equal((z[k+'__n'][i]+expected).argmax(-1),b[i])
                # Native, pooled, head mean and every pairwise dot product remain fixed.
                np.testing.assert_allclose(expected@expected.T,hh@hh.T,atol=cfg['invariant_absolute_tolerance'],rtol=0)
                np.testing.assert_allclose(expected.mean(0),hh.mean(0),atol=cfg['invariant_absolute_tolerance'],rtol=0)
                matrices+=1;action_predictions+=10
            for name,pred in [('original',a),('reflected',b)]:
                counts={f:0 for f in ['head_correct','any_head_correct','extra_opportunities','rescues_from_native','breaks_native']};hist=[0]*6
                for i in range(n):
                    c=0
                    for j in range(5):
                        yes=pred[i,j]==y[i];c+=int(yes);counts['head_correct']+=int(yes)
                        counts['rescues_from_native']+=int(native[i]!=y[i] and yes)
                        counts['breaks_native']+=int(native[i]==y[i] and not yes)
                    hist[c]+=1;counts['any_head_correct']+=int(c>0)
                    counts['extra_opportunities']+=int(native[i]!=y[i] and pooled[i]!=y[i] and c>0)
                assert counts=={f:row[name][f] for f in counts};assert hist==row[name]['correct_head_histogram']
            for dataset in ['all',t['dataset']]:
                group=t['pool']+'__'+dataset
                if group not in totals:totals[group]=[]
                totals[group].append(row)
        for key,rr in totals.items():
            aggregate=summary['aggregate'][key]
            for field in ['n','native_correct','pooled_correct','fixed_joint_errors','changed_head_predictions','changed_images','recomputed_probability_pool_changes']:
                assert aggregate[field]==sum(r[field] for r in rr),(key,field)
            for name in ['original','reflected']:
                for field in ['head_correct','any_head_correct','extra_opportunities','rescues_from_native','breaks_native']:
                    assert aggregate[name][field]==sum(r[name][field] for r in rr),(key,name,field)
            for field in ['both','original_only','reflected_only']:
                assert aggregate['opportunity_overlap'][field]==sum(r['opportunity_overlap'][field] for r in rr)
    assert summary['aggregate']['target_Q__all']['original']['extra_opportunities']==241
    assert summary['GPU_seconds']==0 and summary['new_fits']==0 and summary['new_visual_forwards']==0
    assert summary['p_value'] is None and not summary['query_labels_for_fitting'] and not summary['goal_complete']
    write(run/'audit.json',dict(status='passed',functions_or_tasks=len(tasks),image_assignment_transforms=matrices,
         original_and_reflected_head_predictions=action_predictions,max_independent_lstsq_error=maxerr,
         all_registered_invariants_replayed=True,all_task_and_group_counts_replayed=True,
         original_241_opportunity_replay=True,summary_sha256=sha(run/'summary.json'),
         registration_sha256=sha(run/'registration.json'),auditor_sha256=sha(Path(__file__)),
         command=[sys.executable,*sys.argv],CPU_seconds=time.monotonic()-start,GPU_seconds=0,new_fits=0,new_visual_forwards=0,
         deterministic_reference_not_significance_test=True,goal_complete=False))
    print(dict(status='passed',transforms=matrices,max_error=maxerr))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);args=parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';audit(ROOT/args.run)
