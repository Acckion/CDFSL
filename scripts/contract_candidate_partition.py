"""Pre-outcome objective contract; no new predictions from image encoders or labels."""
from datetime import datetime,timezone
from pathlib import Path
import json
import os
import shutil
import signal
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from teacher_head_transport import ROOT,read,write,sha,data
from candidate_partition_transfer import LossNamespace


def hybrid(native,teacher,pair,mode):
    mask=np.zeros_like(native,dtype=bool);mask[np.arange(len(mask))[:,None],pair]=True
    p=teacher if mode[0]=='T' else native;r=teacher if mode[1]=='T' else native
    r=r/r.sum(1,keepdims=True)
    mc=np.sum(np.where(mask,r,0),1,keepdims=True);md=np.sum(np.where(mask,0,r),1,keepdims=True)
    pc=np.sum(np.where(mask,p,0),1,keepdims=True);pd=np.sum(np.where(mask,0,r),1,keepdims=True)
    result=np.where(mask,mc*p/pc,md*r/pd)
    np.testing.assert_allclose(result.sum(1),1,atol=1e-14,rtol=0)
    assert np.all(result>0)
    return result,mask


def main(run):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU contract budget')));signal.setitimer(signal.ITIMER_REAL,30)
    m=read(run/'metadata.json');assert not m['formal_outcomes_opened']
    parent=ROOT/m['config']['parent'];out=run/'objective_contract';out.mkdir()
    source='scripts/contract_candidate_partition.py';pins={}
    paths=[run/'registered_metadata.json',run/'tasks.json',run/'targets.npz',run/'smoke_conditions.jsonl',parent/'scores.npz',parent/'smoke_conditions.jsonl',ROOT/source,ROOT/'scripts/candidate_partition_transfer.py']
    ns=[json.loads(l) for l in (run/'smoke_conditions.jsonl').read_text().splitlines()]
    old=[json.loads(l) for l in (parent/'smoke_conditions.jsonl').read_text().splitlines()]
    assert len(ns)==6 and all(r['steps']==2 for r in ns)
    tt={r['task_id']:r for r in old if r['condition']=='teacher_reference'}
    for row in ns:paths.append(run/row['trajectory'])
    for row in tt.values():paths.append(parent/row['trajectory'])
    for p in paths:pins[str(p)]=sha(p)
    shutil.copy2(ROOT/source,out/'source.py')
    reg=dict(status='registered_before_contract_checks',UTC=datetime.now(timezone.utc).isoformat(),input_sha256=pins,
             scope='Companion mathematical and label-free bookkeeping check;no scientific training setting,source file,target or primary contrast changed.',
             questions=['Are initial support/auxiliary logits and schedules identical acrossTT/TN/NT/NN?',
                        'Do the four objective losses/output gradients form an additive factorial at one common state?',
                        'What normalized coherent probability function minimizes each objective? Freeze those functions before any new accuracy calculation.'],
             interpretation_guard='Target quality and finite acquisition are separate. Nonzero finite-training interaction may arise from optimizer response or representation trajectories;not proof of algebraically contradictory targets or a unique instantaneous gradient conflict.',
             future_evaluation='After all formal model outputs freeze,report each own-target objective/fidelity and ideal-target classification beside shared teacher-pair fidelity. No method/threshold/checkpoint selection from that bookkeeping.',
             budget=dict(CPU_seconds=30,GPU_seconds=0,new_encoder_forwards=0,new_neural_fits=0),query_labels_used=False,
             command=[sys.executable,*sys.argv],python=sys.version,torch=torch.__version__,numpy=np.__version__,formal_outcomes_opened=False)
    write(out/'registration.json',reg)
    target=data(run/'targets.npz');same=0;maxloss=0.;maxgradient=0.;maxoutside=0.;cases=0
    for tid,oldrow in tt.items():
        original=read(parent/oldrow['trajectory'])['trajectory'][0]
        current=[r for r in ns if r['task_id']==tid]
        assert {r['condition'] for r in current}=={'TN','NT','NN'}
        for row in current:
            rec=read(run/row['trajectory'])['trajectory'][0]
            for k in ['support_permutation','auxiliary_indices','training_logits','auxiliary_logits']:
                assert rec[k]==original[k],(tid,row['condition'],k)
            same+=1
        ids=original['auxiliary_indices'][10:];z0=np.array(original['auxiliary_logits'])[10:,0]
        metadata=target[tid+'__TN'][ids]
        for dtype in [torch.float64,torch.float32]:
            z=torch.tensor(z0,dtype=dtype,requires_grad=True)
            qt=torch.tensor(metadata[:,:5],dtype=dtype)
            losses={'TT':F.kl_div(z.log_softmax(1),qt,reduction='batchmean')};grads={}
            for mode,code in [('TN',1),('NT',2),('NN',3)]:
                carrier=torch.tensor(metadata,dtype=dtype);carrier[:,15]=code
                losses[mode]=LossNamespace().kl_div(z.log_softmax(1),carrier)
            for mode,value in losses.items():grads[mode]=torch.autograd.grad(value,z,retain_graph=True)[0]
            li=float(abs(losses['TT']-losses['NT']-losses['TN']+losses['NN']).detach())
            gi=float(abs((grads['TT']-grads['NT'])-(grads['TN']-grads['NN'])).max())
            mask=torch.tensor(metadata[:,10:15]>1.5);outside=float(abs((grads['TN']-grads['NN'])[~mask]).max())
            tolerance=2e-12 if dtype==torch.float64 else 2e-6
            assert max(li,gi,outside)<tolerance,(tid,dtype,li,gi,outside)
            maxloss=max(maxloss,li);maxgradient=max(maxgradient,gi);maxoutside=max(maxoutside,outside);cases+=1
    sourcep=data(parent/'scores.npz');ideal={};endpointmax=0.;n=0
    for task in read(run/'tasks.json'):
        tid=task['task_id'];native=sourcep[tid+'__native'];teacher=sourcep[tid+'__teacher'];pair=np.argsort(-native,axis=1,kind='stable')[:,:2]
        for mode in ['TT','TN','NT','NN']:
            value,mask=hybrid(native,teacher,pair,mode);ideal[tid+'__'+mode]=value;n+=len(value)
            if mode in ['TT','NN']:
                reference=teacher if mode=='TT' else native
                err=float(abs(value-reference/reference.sum(1,keepdims=True)).max());endpointmax=max(endpointmax,err);assert err<1e-14
            qpair=(teacher if mode[0]=='T' else native)*mask
            rpair=value*mask
            np.testing.assert_allclose(qpair/qpair.sum(1,keepdims=True),rpair/rpair.sum(1,keepdims=True),atol=1e-14,rtol=0)
        ideal[tid+'__pair']=pair
    np.savez_compressed(out/'ideal_targets.npz',**ideal)
    write(out/'ideal_targets_frozen_before_accuracy.json',dict(UTC=datetime.now(timezone.utc).isoformat(),sha256=sha(out/'ideal_targets.npz'),query_labels_used=False,accuracy_computed=False))
    result=dict(status='completed_label_free_contract_audit',CPU_seconds=time.monotonic()-start,GPU_seconds=0,
                shared_initial_trace_checks=same,loss_gradient_factorial_checks=cases,max_loss_additivity_error=maxloss,
                max_output_gradient_factorial_error=maxgradient,max_pair_effect_outside_pair=maxoutside,
                ideal_probability_rows_frozen=n,TT_and_NN_endpoint_max_error=endpointmax,
                inference='The objectives have coherent per-image target functions and additive first-order information factors at a common state. Finite-training interaction is not an algebraic contradiction;own-target quality and transfer require separate outcome accounting.',
                no_query_labels=True,no_classification_accuracy=True,no_changes_to_running_training=True,source_sha256=sha(ROOT/source),ideal_targets_sha256=sha(out/'ideal_targets.npz'))
    write(out/'result.json',result);reg.update(status=result['status'],result_sha256=sha(out/'result.json'));write(out/'registration.json',reg)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
