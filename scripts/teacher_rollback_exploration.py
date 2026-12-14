"""Explicit posthoc exploration of observable teacher returns to prior decisions."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer

GROUPS=['joint_agrees_reference','rollback_to_reference','different_without_rollback']
FIELDS=['n','changed','rescues','breaks','both_wrong','X13_accepted','X13_rescues','X13_breaks','old_reference_quiet_changes','teacher_top_agrees_reference_changes']


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run;start=time.monotonic();timer(60)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and read(run/'audit.json')['status']=='passed'
    registration=read(run/'rollback_exploration_registration.json');cfg=read(run/'registration.json')['config']
    write(run/'rollback_exploration_execution.json',dict(command=[sys.executable,*sys.argv],UTC=datetime.now(timezone.utc).isoformat(),source_sha256=sha(__file__),
        registration_sha256=sha(run/'rollback_exploration_registration.json'),predictions_sha256=sha(run/'predictions.npz'),main_summary_sha256=sha(run/'summary.json'),posthoc=True))
    shutil.copy2(__file__,run/'source'/Path(__file__).name);rows=[];audited=0
    with np.load(run/'predictions.npz') as bank:
        for t in read(run/'tasks.json'):
            key=t['key'];n=t['nq'];truth=np.repeat(np.arange(5),n//5)
            j=bank[key+'__joint'];b=bank[key+'__joint_teacher'];x=bank[key+'__X13'];top=bank[key+'__teacher'];risk=bank[key+'__risk']
            change=j!=b;rescue=(j!=truth)&(b==truth);harm=(j==truth)&change;bad=(j!=truth)&(b!=truth)&change
            row=dict(key=key,cohort=t['cohort'],source=t['source'],focal_class=t['focal_class'],groups={})
            for ref in ['ridge','initial']:
                r=bank[key+'__'+ref];rt=bank[key+'__'+ref+'_teacher'];quiet=r==rt
                codes=np.where(j==r,0,np.where(b==r,1,2));record={}
                for gi,name in enumerate(GROUPS):
                    mask=codes==gi
                    v=dict(n=int(mask.sum()),changed=int((mask&change).sum()),rescues=int((mask&rescue).sum()),breaks=int((mask&harm).sum()),both_wrong=int((mask&bad).sum()),
                        X13_accepted=int((mask&(x!=j)).sum()),X13_rescues=int((mask&(j!=truth)&(x==truth)).sum()),X13_breaks=int((mask&(j==truth)&(x!=j)).sum()),
                        old_reference_quiet_changes=int((mask&change&quiet).sum()),teacher_top_agrees_reference_changes=int((mask&change&(top==r)).sum()),
                        predicted_changed_net=float((risk[:,1]-risk[:,0])[mask&change].sum()))
                    independent=dict.fromkeys(FIELDS,0);net=0.
                    for i in range(n):
                        group=0 if j[i]==r[i] else (1 if b[i]==r[i] else 2)
                        if group!=gi:continue
                        y=int(truth[i]);jc=int(j[i])==y;fc=int(b[i])==y;ch=j[i]!=b[i];accepted=x[i]!=j[i]
                        values=[1,ch,not jc and fc,jc and ch,not jc and not fc and ch,accepted,not jc and x[i]==y,jc and accepted,ch and quiet[i],ch and top[i]==r[i]]
                        for f,value in zip(FIELDS,values):independent[f]+=int(value)
                        if ch:net+=float(risk[i,1])-float(risk[i,0])
                    assert independent=={f:v[f] for f in FIELDS} and abs(net-v['predicted_changed_net'])<1e-10;audited+=1
                    record[name]=v
                row['groups'][ref]=record
            rows.append(row)
    aggregate={}
    for name in ['source',*cfg['datasets'],'target_all']:
        rr=[r for r in rows if (r['source'] if name=='source' else (not r['source'] if name=='target_all' else r['cohort']==name))];group={}
        for ref in ['ridge','initial']:
            group[ref]={}
            for g in GROUPS:
                v={f:sum(r['groups'][ref][g][f] for r in rr) for f in [*FIELDS,'predicted_changed_net']};den=v['changed'];v.update(net=v['rescues']-v['breaks'],
                    net_per_changed=(v['rescues']-v['breaks'])/den if den else None,harm_rate_changed=v['breaks']/den if den else None,rescue_rate_changed=v['rescues']/den if den else None)
                group[ref][g]=v
        aggregate[name]=group
    result=dict(status='posthoc_exploration_independent_scalar_recount_passed',aggregate=aggregate,episodes=rows,
        selection_warning='Groups and interpretations chosen after main origin outcomes. No selected subgroup is independent confirmation or a deployable oracle. No new gate was fitted or evaluated.',
        scope_warning='Old-reference quiet excludes an event from that specific full-support frozen receiver action set;it does not prove exclusion from every crossed1/4shot training condition.',
        audited_task_reference_group_cells=audited,CPU_seconds=time.monotonic()-start,GPU_seconds=0,new_fits=0,new_method_claim=False,goal_complete=False)
    assert audited==672;write(run/'rollback_exploration.json',result)
    write(run/'rollback_exploration_audit.json',dict(status='passed',source_sha256=sha(__file__),result_sha256=sha(run/'rollback_exploration.json'),scalar_counted_cells=audited,posthoc=True,GPU_seconds=0))
    print({name:{g:{k:v[k] for k in ['changed','rescues','breaks','both_wrong','X13_accepted','X13_rescues','X13_breaks','old_reference_quiet_changes']} for g,v in a['ridge'].items()} for name,a in aggregate.items()})


if __name__=='__main__':main()
