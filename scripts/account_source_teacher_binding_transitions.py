"""Complete registered paired retention accounting in every fixed B/L/T cell."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(p.read_text())


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def create(p,v):
    assert not p.exists(),p
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')


def main():
    pa=argparse.ArgumentParser();pa.add_argument('--run',required=True);args=pa.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    begin=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('60s CPU cap')))
    signal.alarm(60);r=(ROOT/args.run).resolve();reg=read(r/'registration.json');a=read(r/'analysis.json')
    ev=ROOT/reg['config']['evaluation_run'];old=read(ev/'analysis.json');tasks=read(ev/'tasks.json')
    names=list(old['summary']['uniform']['focal']['correct'])+reg['config']['source']['conditions']
    pairs=[(left,right) for left in reg['config']['source']['conditions']
           for right in ['ce_kd_real','ce_kd_shuffle','ce_kd_self','ce_labels']]
    labels=['both_correct','right_correct_left_wrong','right_wrong_left_correct','both_wrong']
    create(r/'transition_accounting_registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        purpose='Paired retention/loss,not just differences of marginal cell counts. Complete the already registered secondary cohorts;alloutcomes already exposed. No new primary,CI,method,gate or threshold.',
        pairs=pairs,all8fixed_cells=True,contexts=['uniform','similar'],query_scope='focal',
        CPU_seconds_cap=60,GPU_seconds=0,new_fits=0,
        script_sha256=sha(Path(__file__).resolve()),score_sha256=sha(r/'scores.npz'),
        previous_score_sha256=sha(ev/'scores.npz'),command=[sys.executable,*sys.argv],
        python=sys.version,numpy=np.__version__,goal_complete=False))
    assert sha(r/'scores.npz')==read(r/'scores_frozen_before_correctness_join.json')['sha256']
    assert sha(ev/'scores.npz')==read(ev/'scores_frozen_before_correctness_join.json')['sha256']
    counts=np.zeros((2,len(pairs),8,4,16,224),dtype=np.uint8)
    with np.load(ev/'scores.npz') as oldz,np.load(r/'scores.npz') as newz:
        for task in tasks:
            mi=['uniform','similar'].index(task['mode']);c=task['focal_class'];f=task['focal_local']
            sl=slice(224*f,224*(f+1));good=[]
            for m in names:
                key=task['task_id']+'__'+task['mode']+'__'+m
                z=newz if m in reg['config']['source']['conditions'] else oldz
                good.append(z[key][sl].argmax(1)==f)
            good=np.array(good);B,L,T=[good[names.index(m)] for m in ['baseline','ce_labels','Qwen']]
            cell=4*B.astype(int)+2*L.astype(int)+T.astype(int)
            for pi,(left,right) in enumerate(pairs):
                g,h=[good[names.index(m)] for m in [left,right]]
                status=[g&h,~g&h,g&~h,~g&~h]
                for ci in range(8):
                    for si,m in enumerate(status):counts[mi,pi,ci,si,c]+=(cell==ci)&m
    with np.load(ev/'per_unique_query_image_counts.npz') as z:
        membership=z['cell_membership']
    for pi in range(len(pairs)):
        np.testing.assert_array_equal(counts[:,pi].sum(2).transpose(0,2,3,1),membership)
    summary={}
    for mi,mode in enumerate(['uniform','similar']):
        summary[mode]={}
        for pi,(left,right) in enumerate(pairs):
            cells={}
            for ci in range(8):
                x=counts[mi,pi,ci];tot=x.sum((1,2));key=f'B{ci//4}_L{ci//2%2}_T{ci%2}'
                ref=a['summary'][mode]['focal']['cells'][key]
                assert int(tot.sum())==ref['n']
                assert int(tot[0]+tot[1])==ref['correct'][right]
                assert int(tot[0]+tot[2])==ref['correct'][left]
                cells[key]=dict(n_allocations=int(tot.sum()),
                    paired_allocations={label:int(tot[i]) for i,label in enumerate(labels)},
                    unique_images_in_any_context={label:int((x[i]>0).sum()) for i,label in enumerate(labels)})
            global_tot=counts[mi,pi].sum((0,2,3)).astype(np.int64)
            key=left+'_minus_'+right
            assert int(global_tot[2]-global_tot[1])==a['summary'][mode]['focal']['correct'][left]-a['summary'][mode]['focal']['correct'][right]
            if key in a['summary'][mode]['paired_hybrid_focal']:
                known=a['summary'][mode]['paired_hybrid_focal'][key]
                assert int(global_tot[2])==known['wins'] and int(global_tot[1])==known['losses']
            summary[mode][key]=dict(all_cells=cells,global_paired_allocations={label:int(global_tot[i]) for i,label in enumerate(labels)})
    np.savez_compressed(r/'paired_transition_unique_image_counts.npz',counts=counts)
    out=dict(status='completed_all8cell_paired_retention_accounting',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(r.relative_to(ROOT)),summary=summary,
        limits='Contextual allocations are not independent images. Unique-image status sets can overlap across12contexts. Oracle B/L/T grouping is retrospective;no query-time gate or new causal/confirmation claim.',
        CPU_seconds=time.monotonic()-begin,GPU_seconds=0,new_fits=0,goal_complete=False)
    create(r/'paired_transition_accounting.json',out)
    create(ROOT/'experiments/results/source_teacher_binding_paired_transitions_20261024.json',out)
    signal.alarm(0)
    print(json.dumps({mode:summary[mode]['ce_kd_mass_shuffled_minus_ce_kd_real']['all_cells']['B0_L0_T1'] for mode in ['uniform','similar']},ensure_ascii=False))


if __name__=='__main__':main()
