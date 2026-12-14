"""Explicitly posthoc transition accounting; no new predictions or selection."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha
from teacher_reference_span import unit_logit


def main(run):
    begin=time.monotonic();assert read(run/'audit.json')['status']=='passed'
    reg=dict(UTC=datetime.now(timezone.utc).isoformat(),status='posthoc_descriptive_after_main_results',
        question='Does the teacher-quality/fusion-utility gap persist within tasks, or mainly reflect cross-domain composition? Account all correctness transitions and unchanged-top1 score effects without fitting a gate.',
        contrasts=['seven_vs_five','fifteen_vs_five'],strata=['teacher_both_wrong','teacher_improved','teacher_damaged','teacher_both_correct'],
        split_by_joint_correctness=True,same_teacher_top1_subset=True,no_new_predictions=True,no_selection=True,independent_confirmation=False,
        input_hashes={str(run/p):sha(run/p) for p in ['scores.npz','tasks.json','summary.json','audit.json']},script_sha256=sha(Path(__file__)),command=[sys.executable,*sys.argv])
    write(run/'transition_registration.json',reg)
    tasks=read(run/'tasks.json');z=np.load(run/'scores.npz');rows=[]
    for t in tasks:
        k=t['key'];y=np.repeat(np.arange(5),len(t['query_keys'])//5);j=z[k+'__joint'];jp=j.argmax(-1)
        for conv in ['fixed_sum_penalty','fixed_mean_penalty']:
            five=z[k+'__'+conv+'__n5'];t5=five.argmax(-1);f5=(unit_logit(j)[None]+unit_logit(five)).argmax(-1)
            for high in ([7] if t['source'] else [7,15]):
                new=z[k+'__'+conv+'__n'+str(high)];tn=new.argmax(-1);fn=(unit_logit(j)[None]+unit_logit(new)).argmax(-1)
                cells=[]
                for jc in [False,True]:
                    for code in range(4):
                        mask=((2*(t5==y)+(tn==y))==code)&((jp==y)[None]==jc)
                        same=tn==t5
                        cells.append(dict(joint_correct=jc,teacher_transition=reg['strata'][code],n=int(mask.sum()),
                            fusion_rescues=int((mask&(f5!=y)&(fn==y)).sum()),fusion_breaks=int((mask&(f5==y)&(fn!=y)).sum()),
                            same_top1_n=int((mask&same).sum()),same_top1_fusion_rescues=int((mask&same&(f5!=y)&(fn==y)).sum()),
                            same_top1_fusion_breaks=int((mask&same&(f5==y)&(fn!=y)).sum())))
                assert sum(c['n'] for c in cells)==5*len(y)
                net=int((fn==y).sum()-(f5==y).sum());assert net==sum(c['fusion_rescues']-c['fusion_breaks'] for c in cells)
                rows.append(dict(key=k,dataset=t['dataset'],source=t['source'],convention=conv,high=high,orders=5,nq=len(y),
                    teacher_net_mean=float(((tn==y).sum()-(t5==y).sum())/5),fusion_net_mean=net/5,cells=cells))
    groups={}
    for name in ['source','CropDiseases','EuroSAT RGB','ISIC 2018 Task 3','ChestX','target_all']:
        groups[name]={}
        for conv in ['fixed_sum_penalty','fixed_mean_penalty']:
            for high in ([7] if name=='source' else [7,15]):
                rr=[r for r in rows if r['convention']==conv and r['high']==high and (r['source'] if name=='source' else not r['source'] if name=='target_all' else r['dataset']==name)]
                cells=[dict(joint_correct=rr[0]['cells'][i]['joint_correct'],teacher_transition=rr[0]['cells'][i]['teacher_transition'],
                    **{f:sum(r['cells'][i][f] for r in rr)/5 for f in rr[0]['cells'][i] if f not in ['joint_correct','teacher_transition']}) for i in range(8)]
                groups[name][conv+'__'+str(high)]=dict(tasks=len(rr),teacher_net_mean=sum(r['teacher_net_mean'] for r in rr),fusion_net_mean=sum(r['fusion_net_mean'] for r in rr),cells=cells,
                    teacher_positive_fusion_nonpositive_tasks=[r['key'] for r in rr if r['teacher_net_mean']>0 and r['fusion_net_mean']<=0])
    # Independent scalar replay of every vectorized transition table.
    for r in rows:
        t=next(t for t in tasks if t['key']==r['key']);k=r['key'];y=np.repeat(np.arange(5),r['nq']//5);j=z[k+'__joint'];a=z[k+'__'+r['convention']+'__n5'];b=z[k+'__'+r['convention']+'__n'+str(r['high'])]
        fa=(unit_logit(j)[None]+unit_logit(a)).argmax(-1);fb=(unit_logit(j)[None]+unit_logit(b)).argmax(-1);at=a.argmax(-1);bt=b.argmax(-1);jp=j.argmax(-1)
        totals=[[0]*6 for _ in range(8)]
        for o in range(5):
            for qi,yi in enumerate(y):
                i=4*int(jp[qi]==yi)+2*int(at[o,qi]==yi)+int(bt[o,qi]==yi);same=at[o,qi]==bt[o,qi];h=fa[o,qi]!=yi and fb[o,qi]==yi;e=fa[o,qi]==yi and fb[o,qi]!=yi
                for jcol,val in enumerate([1,h,e,same,same and h,same and e]):totals[i][jcol]+=int(val)
        for c,v in zip(r['cells'],totals):assert [c[f] for f in ['n','fusion_rescues','fusion_breaks','same_top1_n','same_top1_fusion_rescues','same_top1_fusion_breaks']]==v
    write(run/'transition_results.json',dict(status='passed_scalar_replay',registration_sha256=sha(run/'transition_registration.json'),groups=groups,episodes=rows,
        query_order_transition_records=sum(r['orders']*r['nq'] for r in rows),CPU_wall_seconds=time.monotonic()-begin,GPU_seconds=0,posthoc=True,new_method_claim=False))
    print({name:{k:dict(T=v['teacher_net_mean'],F=v['fusion_net_mean'],same_top1_H=sum(c['same_top1_fusion_rescues'] for c in v['cells']),same_top1_B=sum(c['same_top1_fusion_breaks'] for c in v['cells'])) for k,v in g.items()} for name,g in groups.items() if name in ['source','target_all','ChestX']})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';main(ROOT/args.run)
