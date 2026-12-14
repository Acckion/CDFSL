"""Exhaustive posthoc accounting of fixed, already audited classification actions."""
import argparse
from datetime import datetime,timezone
from itertools import product
import numpy as np

from source_visual_relation_kd import ROOT,read,write,sha,timer

CONFIG=ROOT/'experiments/configs/source_kd_correction_retention.json'
NAMES={'B':'baseline_joint_text','F':'baseline_frozen_visual_ridge','K':'real_frozen_visual_ridge',
       'A':'real_joint_text','V':'real_joint_visual_ridge','SF':'shuffle_frozen_visual_ridge','SA':'shuffle_joint_text'}


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['register','analyze']);args=p.parse_args();cfg=read(CONFIG);run=ROOT/cfg['parent_run'];timer(cfg['CPU_seconds'])
    assert read(run/'aggregate_audit.json')['status']=='passed'
    inputs=[run/'analysis_predictions.npz',run/'analysis.json',run/'tasks.json']
    if args.stage=='register':
        write(run/'correction_retention_registration.json',dict(status='registered_before_cohort_outputs',UTC=datetime.now(timezone.utc).isoformat(),
              config=cfg,source_hashes={str(p):sha(p) for p in [CONFIG,__file__]},input_hashes={str(p):sha(p) for p in inputs},
              aggregate_accuracy_already_opened=True,cohort_outputs_not_yet_computed=True,new_prediction_selection=False))
        print('posthoc fixed-prediction accounting registered');return
    registration=read(run/'correction_retention_registration.json')
    for path,h in {**registration['source_hashes'],**registration['input_hashes']}.items():assert sha(path)==h
    with np.load(inputs[0]) as z:pred={k:z[k].copy() for k in z.files}
    tasks=read(inputs[2]);domains=read(run/'registration.json')['config']['datasets'];truth=np.repeat(np.arange(5),15)
    rows=[]
    for task in tasks:
        correct={key:pred[task['task_id']+'__'+name]==truth for key,name in NAMES.items()}
        for b,f,k in product([0,1],repeat=3):
            mask=(correct['B']==b)&(correct['F']==f)&(correct['K']==k);cell=f'B{b}_F{f}_K{k}'
            row=dict(task_id=task['task_id'],dataset=task['dataset'],cell=cell,count=int(mask.sum()),
                     correct={name:int((mask&value).sum()) for name,value in correct.items()},
                     AV={f'A{a}_V{v}':int((mask&(correct['A']==a)&(correct['V']==v)).sum()) for a,v in product([0,1],repeat=2)})
            # Independent scalar replay;do not reuse vector masks to verify the cells.
            indices=[i for i in range(75) if tuple(int(correct[x][i]) for x in ['B','F','K'])==(b,f,k)]
            assert len(indices)==row['count']
            for name in NAMES:assert sum(int(correct[name][i]) for i in indices)==row['correct'][name]
            for a,v in product([0,1],repeat=2):assert sum(int(correct['A'][i])==a and int(correct['V'][i])==v for i in indices)==row['AV'][f'A{a}_V{v}']
            rows.append(row)
    def aggregate(domain=None):
        selected=[r for r in rows if domain is None or r['dataset']==domain];out={}
        for b,f,k in product([0,1],repeat=3):
            cell=f'B{b}_F{f}_K{k}';part=[r for r in selected if r['cell']==cell]
            out[cell]=dict(count=sum(r['count'] for r in part),correct={n:sum(r['correct'][n] for r in part) for n in NAMES},
                           AV={f'A{a}_V{v}':sum(r['AV'][f'A{a}_V{v}'] for r in part) for a,v in product([0,1],repeat=2)})
        return out
    total=aggregate();assert sum(v['count'] for v in total.values())==6000
    analysis=read(inputs[1]);counts={n:sum(v['correct'][n] for v in total.values()) for n in NAMES}
    assert counts=={n:analysis['target_counts'][method] for n,method in NAMES.items()}
    frozen_gain_by_B={str(b):total[f'B{b}_F0_K1']['count']-total[f'B{b}_F1_K0']['count'] for b in [0,1]}
    rescued=sum(v['correct']['A'] for key,v in total.items() if key.startswith('B0'))
    broken=sum(v['count']-v['correct']['A'] for key,v in total.items() if key.startswith('B1'))
    assert sum(frozen_gain_by_B.values())==counts['K']-counts['F']==88
    assert rescued-broken==counts['A']-counts['B']==-87
    result=dict(status='completed_with_independent_scalar_replay',date='2026-10-23',config=cfg,total=total,
                by_dataset={d:aggregate(d) for d in domains},per_task_rows=rows,correct_counts=counts,
                frozen_correct_gain_split_by_native_correctness=frozen_gain_by_B,
                real_joint_vs_native=dict(corrected=rescued,broken=broken,net_correct=rescued-broken),
                scope='Exhaustive oracle-conditioned description of fixed old-development predictions,not a learned gate,causal effect,or claim of irreversible information loss.',
                new_neural_fits=0,new_classifier_fits=0,GPU_seconds=0,registration_sha256=sha(run/'correction_retention_registration.json'),goal_complete=False)
    write(run/'correction_retention.json',result);write(ROOT/'experiments/results/source_kd_correction_retention_20261023.json',result)
    print({k:result[k] for k in ['total','correct_counts','frozen_correct_gain_split_by_native_correctness','real_joint_vs_native']})


if __name__=='__main__':main()
