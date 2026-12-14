"""Independent scalar replay of the explicitly posthoc criterion-matched account."""
import argparse
import itertools
from pathlib import Path
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha


def main(run):
    begin=time.monotonic();reg=read(run/'objective_match_registration.json');out=read(run/'objective_match_results.json')
    assert out['registration_sha256']==sha(run/'objective_match_registration.json') and reg['posthoc']
    assert reg['inputs']=={p:sha(p) for p in reg['inputs']}
    tasks={t['task_id']:t for t in read(run/'tasks.json')};z=np.load(run/'scores.npz');pairs=list(itertools.combinations(range(5),2));records=0
    for episode in out['episodes']:
        tid=episode['task_id'];t=tasks[tid];actions=z[tid+'__actions']
        for r in episode['pair_directions']:
            di=0 if r['direction']=='B_to_C' else 1;pi=pairs.index(tuple(r['pair']));chosen=t['choices'][r['direction']]['pair_actions'][pi]
            assert chosen==r['selected_action']
            for name,start,n in [('audit',25*di,25),('heldout',25 if di==0 else 0,25),('query',50,75)]:
                nc=n//5;count=selected=pooled=0
                for q in range(n):
                    y=q//nc
                    if y in r['pair']:
                        count+=1;selected+=int(actions[start+q,chosen]==y);pooled+=int(actions[start+q,0]==y)
                assert r[name]==dict(n=count,selected_correct=selected,pooled_correct=pooled,selected_minus_pool=selected-pooled)
            records+=1
    for group,g in out['aggregate'].items():
        rr=[r for e in out['episodes'] if group=='target_all' or e['dataset']==group for r in e['pair_directions']]
        assert g['pair_direction_records']==len(rr)
        nonpool=[r for r in rr if r['selected_action']!=0];assert g['nonpool_selections']==len(nonpool)
        for name,v in g['objective_matched'].items():assert v=={field:sum(r[name][field] for r in rr) for field in v}
        assert g['nonpool_heldout_positive_zero_negative']==[sum(int(np.sign(r['heldout']['selected_minus_pool'])==sign) for r in nonpool) for sign in [1,0,-1]]
    assert records==160
    audit=dict(status='passed',posthoc=True,pair_direction_records=records,evaluation_subsets=480,overlapping_counts_not_independent_images=True,
        result_sha256=sha(run/'objective_match_results.json'),registration_sha256=sha(run/'objective_match_registration.json'),script_sha256=sha(Path(__file__)),
        command=[sys.executable,*sys.argv],CPU_seconds=time.monotonic()-begin,GPU_seconds=0,new_fits=0)
    write(run/'objective_match_audit.json',audit);print(audit)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();main(ROOT/a.run)
