"""Independent scalar and trajectory audit of the finite partition intervention."""
from datetime import datetime,timezone
from pathlib import Path
import json
import math
import os
import shutil
import sys
import time
import numpy as np
import torch
from teacher_head_transport import ROOT,read,write,sha,data
from run_atha_specificity import state_hash


def scalar_loss(logits,carrier,mode):
    t=[float(x) for x in carrier[:5]];n=[float(x) for x in carrier[5:10]]
    C=[j for j in range(5) if carrier[10+j]>1.5];D=[j for j in range(5) if j not in C]
    assert len(C)==2 and len(D)==3
    z=[float(v) for v in logits];peak=max(z);ex=[math.exp(v-peak) for v in z];lp=[v-peak-math.log(sum(ex)) for v in z]
    p=[math.exp(v) for v in lp];a=t if mode[0]=='T' else n;b=t if mode[1]=='T' else n
    def klconditional(ids,q):
        qm=sum(q[j] for j in ids);pm=sum(p[j] for j in ids)
        return sum((q[j]/qm)*(math.log(q[j]/qm)-math.log(p[j]/pm)) for j in ids)
    w=[sum(t[j] for j in ids) for ids in [C,D]]
    r=[sum(b[j] for j in ids) for ids in [C,D]];pm=[sum(p[j] for j in ids) for ids in [C,D]]
    mass=sum(x*(math.log(x)-math.log(y)) for x,y in zip(r,pm))
    return w[0]*klconditional(C,a)+w[1]*klconditional(D,b)+mass


def main(run):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='completed_analyzed_pending_independent_audit'
    assert sha(run/'summary.json')==m['summary_sha256']
    for f,h in m['source_hashes'].items():assert sha(ROOT/f)==sha(run/'source'/f)==h,f
    for f,h in m['parent_hashes'].items():assert sha(f)==h,f
    for f,h in m['artifacts'].items():assert sha(run/f)==h,f
    parent=ROOT/cfg['parent'];old={(r['task_id'],r['condition']):r for r in map(json.loads,(parent/'full_conditions.jsonl').read_text().splitlines())}
    split=read(run/'splits.json');inputs={r['task_id']:r for r in read(run/'inputs.json')};target=data(run/'targets.npz')
    trajectories=0;auxiliary_samples=0;maxaux=0.;maxsoft=0.;states=0
    for stage in ['smoke','replay','full']:
        records=[json.loads(x) for x in (run/(stage+'_conditions.jsonl')).read_text().splitlines()]
        assert len(records)=={'smoke':6,'replay':2,'full':12}[stage]
        for row in records:
            tid=row['task_id'];condition=row['condition'];trace=read(run/row['trajectory'])
            for k in ['output','adapters','trajectory']:assert sha(run/row[k])==row[k+'_sha256']
            ck=torch.load(run/row['adapters'],map_location='cpu',weights_only=True);names=list(ck['trained']);assert len(names)==145
            assert state_hash(ck['trained'],names)==row['trained_adapters_sha256'];assert state_hash(ck['initial'],names)==row['initial_adapters_sha256']
            assert row['initial_adapters_sha256']==inputs[tid]['controls']['anchor_only']['initial_hash'];del ck;states+=1
            previous=read(parent/old[tid,'teacher_reference']['trajectory'])['trajectory']
            assert all(v==row['steps'] for v in trace['actual_lora_optimizer_steps'].values()) and len(trace['actual_lora_optimizer_steps'])==144
            assert trace['CoOp_update_steps']==row['steps'] and trace['labeled_rows']==list(range(25))
            assert set(trace['anchor_allowed_rows'])==set(split[tid]['U40']) and trace['evaluation_rows']==split[tid]['E']
            for j,line in enumerate(trace['trajectory']):
                assert line['support_permutation']==previous[j]['support_permutation']
                assert line['auxiliary_indices']==previous[j]['auxiliary_indices']==split[tid]['schedules']['U40'][j]
                assert line['view']==previous[j]['view'] and line['auxiliary_RNG_unchanged'];trajectories+=1
                zz=np.array(line['training_logits']);qt=target[tid+'__point_q'].astype(np.float32)[line['support_permutation']]
                lp=zz-zz.max(1,keepdims=True);lp-=np.log(np.exp(lp).sum(1,keepdims=True))
                soft=-float((qt*lp).sum(1).mean());maxsoft=max(maxsoft,abs(soft-line['softCE']));assert abs(soft-line['softCE'])<2e-6
                assert abs(.5*line['hardCE']+.5*line['softCE']-line['point_loss'])<4*np.finfo(np.float32).eps*max(1,abs(line['point_loss']))
                if stage!='replay':
                    ids=line['auxiliary_indices'][10:];q=target[tid+'__'+condition][ids].astype(np.float32)
                    vals=[scalar_loss(z[0],t,condition) for z,t in zip(np.array(line['auxiliary_logits'])[10:],q)]
                    error=abs(sum(vals)/15-line['anchor_loss']);maxaux=max(maxaux,error);assert error<2e-5;auxiliary_samples+=15
            if stage=='replay':
                ref=inputs[tid]['controls']['anchor_only'];assert row['trained_adapters_sha256']==ref['trained_hash']
                got=data(run/row['output']);before=data(ref['path'])
                for k in ['original','changed']:np.testing.assert_array_equal(got[k],before[k])
    assert trajectories==1412 and states==20
    source='scripts/audit_candidate_partition_execution.py';dst=run/'source'/source;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/source,dst)
    result=dict(status='passed',UTC=datetime.now(timezone.utc).isoformat(),CPU_seconds=time.monotonic()-start,GPU_seconds=0,
                actual_tensor_states=states,trajectory_steps=trajectories,independent_scalar_auxiliary_samples=auxiliary_samples,
                max_auxiliary_loss_error=maxaux,max_point_softCE_error=maxsoft,all_initial_states_and_optimizer_steps_verified=True,
                actual_source_support_and_auxiliary_permutations_identical=True,replay_two_TT_states_bitexact=True,
                source_sha256={source:sha(ROOT/source)},command=[sys.executable,*sys.argv])
    write(run/'independent_execution_audit.json',result)
    summary=read(run/'summary.json');summary['status']='completed_audited_pending_interpretation';summary['independent_execution_audit_sha256']=sha(run/'independent_execution_audit.json');write(run/'summary.json',summary)
    m.update(status='completed_audited',summary_sha256=sha(run/'summary.json'),independent_execution_audit_sha256=sha(run/'independent_execution_audit.json'));write(run/'metadata.json',m)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
