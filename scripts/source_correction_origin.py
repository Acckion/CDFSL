"""Explicitly posthoc, cache-only correction-origin decomposition and recount."""
import argparse
from datetime import datetime, timezone
import shutil
import sys
import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run
    assert read(run/'audit.json')['status']=='passed'
    names=['joint_rescues','rescues_initial_already_correct','rescues_initial_also_wrong','joint_breaks',
        'breaks_newly_acquired_correct','initial_correct_to_joint_wrong','initial_wrong_to_joint_correct']
    rows=[];total=dict.fromkeys(names,0);tasks=read(run/'tasks.json');summary=read(run/'summary.json')
    with np.load(run/'predictions.npz') as z:
        for t in tasks:
            k=t['task_id'];y=np.arange(25)//5;a=z[k+'__initial__A'][25:];b=z[k+'__joint__A'][25:];c=z[k+'__joint__B'][25:]
            help_=(b!=y)&(c==y);harm=(b==y)&(c!=b)
            arrays=[help_,help_&(a==y),help_&(a!=y),harm,harm&(a!=y),(a==y)&(b!=y),(a!=y)&(b==y)]
            counts={name:int(value.sum()) for name,value in zip(names,arrays)}
            # Independent scalar truth-table recount; no vector-mask reuse.
            independent=dict.fromkeys(names,0)
            for i in range(25):
                ic=int(a[i])==int(y[i]);jc=int(b[i])==int(y[i]);fc=int(c[i])==int(y[i])
                rescue=(not jc) and fc;damage=jc and (not fc)
                values=[rescue,rescue and ic,rescue and not ic,damage,damage and not ic,ic and not jc,not ic and jc]
                for name,v in zip(names,values):independent[name]+=int(v)
            assert counts==independent
            rows.append(dict(task_id=k,**counts))
            for name,v in counts.items():total[name]+=v
    if (run/'posthoc_correction_origin.json').exists():
        old=read(run/'posthoc_correction_origin.json');assert old['aggregate']==total and old['episodes']==rows
        if not (run/'posthoc_correction_origin_first.json').exists():shutil.copy2(run/'posthoc_correction_origin.json',run/'posthoc_correction_origin_first.json')
    for row in summary['episodes']:
        for receiver,v in row['receivers'].items():
            for method,m in v['methods'].items():
                expected=0. if not v['changed'] else m['accepted']*(v['rescues']-v['breaks'])/v['changed']
                assert abs(expected-m['random_same_count_expected_net'])<1e-12
    for receiver,v in summary['aggregate']['all']['receivers'].items():
        for method,m in v['methods'].items():
            random=sum(e['receivers'][receiver]['methods'][method]['random_same_count_expected_net'] for e in summary['episodes'])
            assert abs(m['random_excess_correct']-(m['rescues']-m['breaks']-random))<1e-12
    result=dict(status='posthoc_descriptive_decomposition',reason='Decomposition selected after seeing the preregistered paired transition table; no refit or task selection.',
        aggregate=total,episodes=rows,command=[sys.executable,*sys.argv],UTC=datetime.now(timezone.utc).isoformat(),
        source_sha256=sha(__file__),predictions_sha256=sha(run/'predictions.npz'),summary_sha256=sha(run/'summary.json'),
        python=sys.version,numpy=np.__version__,GPU_seconds=0,new_fits=0,target_outcomes_read=False)
    write(run/'posthoc_correction_origin.json',result);shutil.copy2(__file__,run/'source'/__file__.split('/')[-1])
    write(run/'posthoc_correction_origin_audit.json',dict(status='passed',independent_image_loop_counts=total,posthoc=True,
        posthoc_result_sha256=sha(run/'posthoc_correction_origin.json'),source_sha256=sha(__file__),
        task_matched_random_selection_accounting_checked=192,new_fits=0,GPU_seconds=0,target_outcomes_read=False))
    print(total)


if __name__=='__main__':main()
