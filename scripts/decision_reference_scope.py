"""Post-outcome cached acquisition/use accounting, with a separately frozen registration."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
import numpy as np
from response_target_qualification import ROOT,read,write,sha,npdata,unit
from response_split_acquisition import account
from run_kd_readout_replication import timer

CONFIG=ROOT/'experiments/configs/decision_reference_scope.json'


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_seconds']);run=ROOT/cfg['parent'];m=read(run/'metadata.json')
    assert m['status']=='completed_audited' and sha(run/'summary.json')==m['summary_sha256']
    assert read(run/'independent_target_execution_audit.json')['status']=='passed'
    side=run/'scope_accounting';side.mkdir(exist_ok=False)
    sources=['scripts/decision_reference_scope.py',str(CONFIG.relative_to(ROOT)),'scripts/response_split_acquisition.py','scripts/response_target_qualification.py']
    for f in sources:
        dest=side/'source'/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dest)
    pins={str(run/f):sha(run/f) for f in ['metadata.json','summary.json','scores.npz','splits.json','tasks.json','independent_target_execution_audit.json']}
    registration=dict(status='registered_before_scope_calculations',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
                      source_hashes={f:sha(ROOT/f) for f in sources},parent_hashes=pins,primary_outcomes_previously_opened=True,
                      command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,GPU_seconds=0,new_fits=0)
    write(side/'registration.json',registration)
    scores=npdata(run/'scores.npz');splits=read(run/'splits.json');tasks=read(run/'tasks.json');rows=[];identity_count=0;scalar_count=0
    for task in tasks:
        tid=task['task_id'];qn=scores[tid+'__native'];qt=scores[tid+'__teacher'];qrank=np.empty_like(qt)
        for i in range(100):
            coords=sorted(range(5),key=lambda c:(-qn[i,c],c));values=sorted(qt[i],reverse=True)
            for j,c in enumerate(coords):qrank[i,c]=values[j]
        np.testing.assert_array_equal(np.sort(qrank),np.sort(qt))
        td=qt-qrank;sd=scores[tid+'__teacher_reference']-scores[tid+'__native_rank_teacher_confidence']
        acquisition={}
        for split in ['U','E']:
            ids=splits[tid]['U40' if split=='U' else 'E'];raw,e=account(sd[ids],td[ids]);direction,f=account(unit(sd[ids]),unit(td[ids]));assert max(e,f)<2e-14;identity_count+=6
            acquisition[split]=dict(raw=raw,direction=direction,exact_zero_teacher_difference_rows=int(np.sum(np.all(td[ids]==0,axis=-1))))
        truth=np.concatenate([np.arange(25)//5,np.arange(75)//15]);native=qn.argmax(-1);teacher=qt.argmax(-1);uses={};agreement={}
        for source in cfg['usage']['sources']:
            p=scores[tid+'__'+source];mixed=.5*qn+.5*p;pred=mixed.argmax(-1);uses[source]={};agreement[source]={}
            for split in ['U','E']:
                ids=np.array(splits[tid]['U40' if split=='U' else 'E']);correct=pred[ids]==truth[ids];nc=native[ids]==truth[ids];tc=teacher[ids]==truth[ids]
                v=dict(correct=int(correct.sum()),n=len(ids),native_rescues=int((correct&~nc).sum()),native_breaks=int((~correct&nc).sum()),
                       teacher_opportunity_n=int((~nc&tc).sum()),teacher_opportunity_correct=int((~nc&tc&correct).sum()),teacher_risk_n=int((nc&~tc).sum()),teacher_risk_broken=int((nc&~tc&~correct).sum()))
                assert sum(int(int(pred[i])==int(truth[i])) for i in ids)==v['correct'];scalar_count+=len(ids)
                if source=='teacher':assert not np.any(nc&tc&~correct)
                uses[source][split]=v
                tp=p.argmax(-1);agreement[source][split]=dict(matches_teacher=int(np.sum(tp[ids]==teacher[ids])),n=len(ids),native_teacher_disagreements=int(np.sum(native[ids]!=teacher[ids])),
                   matches_teacher_on_disagreements=int(np.sum((tp[ids]==teacher[ids])&(native[ids]!=teacher[ids]))))
        rows.append(dict(task_id=tid,dataset=task['dataset'],acquisition=acquisition,fixed_context=uses,teacher_agreement=agreement))
    result=dict(status='completed_audited_pending_interpretation',config=cfg,episodes=rows,
                aggregate_correct={source:{split:sum(r['fixed_context'][source][split]['correct'] for r in rows) for split in ['U','E']} for source in cfg['usage']['sources']},
                effect_correlation={space:{split:{r['dataset']:r['acquisition'][split][space]['trace_correlation'] for r in rows} for split in ['U','E']} for space in ['raw','direction']},
                audit=dict(status='passed',decomposition_identities=identity_count,scalar_accuracy_events=scalar_count,actual_teacher_common_winners_preserved=True),
                CPU_seconds=time.monotonic()-start,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                new_fits=0,GPU_seconds=0,post_outcome_development_analysis=True,confirmation=False,new_method_claim=False,goal_complete=False)
    assert result['peak_host_RSS_bytes']<=cfg['budget']['host_memory_GiB']*2**30
    write(side/'result.json',result);print(json.dumps(dict(status=result['status'],effect_correlation=result['effect_correlation'],aggregate_correct=result['aggregate_correct'],CPU_seconds=result['CPU_seconds'])),flush=True)


if __name__=='__main__':main()
