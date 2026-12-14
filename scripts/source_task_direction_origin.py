"""Pre-target-registered descriptive teacher-origin cohorts for the three-arm run."""
import argparse
from datetime import datetime,timezone
from itertools import product
import time
import numpy as np
from source_visual_relation_kd import ROOT,read,write,sha,timer


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['register','analyze']);p.add_argument('--run',required=True);args=p.parse_args()
    run=ROOT/args.run;cfg=read(run/'registration.json')['config'];parent=ROOT/cfg['parent_run'];old=read(parent/'registration.json')['config']
    target=ROOT/old['target_run'];timer(180);regpath=run/'teacher_origin_registration.json';tasks=read(run/'tasks.json')
    paths=[run/'registration.json',run/'tasks.json',parent/'teacher_origin.json',target/'tasks.json',target/'metadata.json',target/'audit.json']
    prior={t['task_id']:t for t in read(target/'tasks.json')}
    for t in tasks:
        for k in ['assignments','image_keys','dataset','episode_id']:assert t[k]==prior[t['task_id']][k]
        paths.append(target/'scores'/f"{t['task_id']}.npz")
    if args.stage=='register':
        state=read(run/'state.json');assert state['target_fits_completed']==0 and state['status'] in ['registered','smoke_running','source_running']
        assert not regpath.exists() and not (run/'target_records.json').exists()
        write(regpath,dict(status='registered_before_any_new_target_fit',UTC=datetime.now(timezone.utc).isoformat(),
              script_sha256=sha(__file__),input_hashes={str(x):sha(x) for x in paths},
              state_observed=state,baseline_smoke_outputs_excluded=True,
              future_predictions='All16prespecified baseline/condition readouts;no chosen variant.',
              cohorts='All8crosses of archived nativejoint text,archived frozenCLIP ridge,and same rawQwen full5shot ridge correctness.',
              query_labels='Diagnostic conditioning only;no gate,selection,hyperparameter or training change.',
              source_validation_cohorts='Already in the fixed core analysis;this addendum only adds target teacher-origin accounting.',
              new_GPU_seconds=0,new_neural_fits=0,new_method_claim=False,goal_complete=False))
        print('Teacher-origin cohort addendum registered before target fits.');return
    reg=read(regpath);assert reg['script_sha256']==sha(__file__)
    for f,h in reg['input_hashes'].items():assert sha(f)==h,f
    assert read(run/'audit.json')['status'].startswith('passed_');start=time.monotonic()
    a=read(run/'analysis.json');prior={r['task_id']:r for r in read(parent/'teacher_origin.json')['target_rows']}
    with np.load(run/'analysis_predictions.npz') as z:pred={k:z[k].copy() for k in z.files}
    rows=[];truth=np.repeat(np.arange(5),15)
    for t in tasks:
        tid=t['task_id'];methods={k:pred[tid+'__'+k] for k in a['target_counts']}
        with np.load(target/'scores'/f'{tid}.npz') as z:teacher=z['V_ridge'].argmax(1)
        B=methods['baseline_joint_text']==truth;F=methods['baseline_frozen_ridge']==truth;T=teacher==truth;cells={}
        for bits in product([0,1],repeat=3):
            name='_'.join(k+str(b) for k,b in zip(['B','F','T'],bits));mask=(B==bits[0])&(F==bits[1])&(T==bits[2])
            count=int(mask.sum());assert count==prior[tid]['cells'][name]['count']
            good={k:int((mask&(v==truth)).sum()) for k,v in methods.items()}
            # Scalar replay of every selected outcome,independent of Boolean count vectorization.
            selected=[i for i in range(75) if (int(B[i]),int(F[i]),int(T[i]))==bits]
            assert len(selected)==count
            for k,v in methods.items():assert good[k]==sum(int(v[i]==truth[i]) for i in selected)
            cells[name]=dict(count=count,correct=good)
        rows.append(dict(task_id=tid,dataset=t['dataset'],cells=cells))
    def agg(rr):
        return {k:dict(count=sum(r['cells'][k]['count'] for r in rr),correct={m:sum(r['cells'][k]['correct'][m] for r in rr) for m in a['target_counts']}) for k in rows[0]['cells']}
    result=dict(status='completed_with_scalar_replay',target=agg(rows),by_dataset={d:agg([r for r in rows if r['dataset']==d]) for d in cfg['datasets']},rows=rows,
                config_registration_sha256=sha(run/'registration.json'),addendum_registration_sha256=sha(regpath),main_audit_sha256=sha(run/'audit.json'),
                CPU_seconds=time.monotonic()-start,GPU_seconds=0,new_neural_fits=0,independent_confirmation=False,new_method_claim=False,goal_complete=False)
    write(run/'teacher_origin.json',result)
    write(ROOT/'experiments/results/source_task_direction_origin_20261023.json',{k:v for k,v in result.items() if k!='rows'})
    print({'status':result['status'],'exclusive':result['target']['B0_F0_T1']})


if __name__=='__main__':main()
