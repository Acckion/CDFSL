"""Complete the preregistered cohort exports for the frozen four-corner study."""
from datetime import datetime,timezone
from itertools import product
import os
from pathlib import Path
import sys
import time
import numpy as np
from source_visual_relation_kd import ROOT,read,write,sha

RUN=ROOT/'experiments/runs/20261024T083330_256324Z_source_target_bundle_crossing'
PARENT=ROOT/'experiments/runs/20261024T060733_351499Z_source_shared_label_kd'
TEACHER=ROOT/'experiments/runs/20261019T131000_870729Z_frozen_visual_replication'
CORNERS=['S0_A0','S0_A1','S1_A0','S1_A1']
HEADS=['joint_text','joint_ridge']
DOMAINS=['CropDiseases','EuroSAT RGB','ISIC 2018 Task 3','ChestX']


def aggregate(rows):
    cells={name:dict(n=sum(r['cells'][name]['n'] for r in rows),
        correct={k:sum(r['cells'][name]['correct'][k] for r in rows)
                 for k in rows[0]['cells'][name]['correct']}) for name in rows[0]['cells']}
    flips={name:{k:sum(r['flips'][name][k] for r in rows)
                 for k in rows[0]['flips'][name]} for name in rows[0]['flips']}
    return dict(cells=cells,flips=flips)


def main():
    start=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    analysis=read(RUN/'analysis.json');receipt=read(RUN/'resume_process.json')
    assert receipt['status']=='completed_fixed_analysis' and receipt['all_preserved_records_exact']
    assert analysis['all_diagonal_counts_reconciled'] and analysis['three_intervals_scalar_replayed']
    tasks=read(RUN/'tasks.json');assert tasks==read(PARENT/'tasks.json')
    paths=[Path(__file__),RUN/'analysis.json',RUN/'predictions.npz',RUN/'registration.json',
           RUN/'resume_process.json',PARENT/'target_predictions.npz',PARENT/'correction_survival.json']
    paths += [TEACHER/'scores'/f"{t['task_id']}.npz" for t in tasks]
    pins={str(p):sha(p) for p in paths}
    registration=RUN/'cohort_export_registration.json';assert not registration.exists()
    write(registration,dict(status='fixed_scope_export_after_primary_analysis_before_cohort_counts',
        UTC=datetime.now(timezone.utc).isoformat(),input_hashes=pins,
        design='All8registered native-joint/frozen/raw-Qwen origin groups,allfour corners,bothheads,allfour domains;'
               'corrected/broken versus native and proper teacher combination;all diagonal cohort counts reconciled.',
        command=[sys.executable,*sys.argv],CPU_seconds_cap=120,new_GPU_seconds=0,new_fits=0,
        independent_confirmation=False,new_method_claim=False,goal_complete=False))
    truth=np.repeat(np.arange(5),15);prior={r['task_id']:r for r in read(PARENT/'correction_survival.json')['rows']}
    rows=[]
    with np.load(RUN/'predictions.npz') as bank,np.load(PARENT/'target_predictions.npz') as old:
        for task in tasks:
            tid=task['task_id'];B=old[tid+'__baseline_joint_text']==truth
            F=old[tid+'__baseline_frozen_ridge']==truth
            with np.load(TEACHER/'scores'/f'{tid}.npz') as teacher:T=teacher['V_ridge'].argmax(1)==truth
            good={c+'_'+h:bank[tid+'__'+c+'_'+h]==truth for c in CORNERS for h in HEADS}
            cells={}
            for bits in product([0,1],repeat=3):
                name='_'.join(k+str(b) for k,b in zip(['B','F','T'],bits))
                m=(B==bits[0])&(F==bits[1])&(T==bits[2]);n=int(m.sum())
                assert n==prior[tid]['origin_cells'][name]['n']
                values={k:int((v&m).sum()) for k,v in good.items()}
                for k,v in good.items():
                    assert values[k]==sum(int(m[i] and v[i]) for i in range(75))
                for c,method in [('S0_A0','baseline'),('S1_A1','shared_label_teacher')]:
                    for h in HEADS:assert values[c+'_'+h]==prior[tid]['origin_cells'][name]['correct'][method+'_'+h]
                cells[name]=dict(n=n,correct=values)
            flips={}
            for key,v in good.items():
                for reference in ['S0_A0_joint_text','S1_A1_joint_text']:
                    ref=good[reference];name=key+'__vs__'+reference
                    flips[name]=dict(corrected=int((v&~ref).sum()),broken=int((~v&ref).sum()))
            rows.append(dict(task_id=tid,dataset=task['dataset'],cells=cells,flips=flips))
    pooled=aggregate(rows);by_dataset={d:aggregate([r for r in rows if r['dataset']==d]) for d in DOMAINS}
    for key,value in analysis['counts'].items():assert sum(c['correct'][key] for c in pooled['cells'].values())==value
    for name,flip in pooled['flips'].items():
        left,right=name.split('__vs__');assert flip['corrected']-flip['broken']==analysis['counts'][left]-analysis['counts'][right]
    for p,h in pins.items():assert sha(Path(p))==h,p
    assert time.monotonic()-start<120
    result=dict(status='completed_allregistered_origin_groups_and_transition_exports',UTC=datetime.now(timezone.utc).isoformat(),
        pooled=pooled,by_dataset=by_dataset,rows=rows,registration_sha256=sha(registration),CPU_seconds=time.monotonic()-start,
        new_GPU_seconds=0,new_fits=0,primary_contrasts_changed=False,independent_confirmation=False,new_method_claim=False,goal_complete=False)
    write(RUN/'cohort_export.json',result)
    write(ROOT/'experiments/results/source_target_bundle_crossing_cohorts_20261024.json',{k:v for k,v in result.items() if k!='rows'})
    print(dict(status=result['status'],teacher_opportunity=pooled['cells']['B0_F0_T1'],CPU_seconds=result['CPU_seconds']))


if __name__=='__main__':main()
