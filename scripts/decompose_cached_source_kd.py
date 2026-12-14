"""Standard binary/non-target KL decomposition on archived readouts only."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
X='raw_ce_kd_independent_crossed';P='raw_ce_kd_independent_crossed_permuted_non_target';N='ce_independent_labels'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,o):
    with Path(p).open('x') as f:json.dump(o,f,ensure_ascii=False,indent=2);f.write('\n')


def main():
    start=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('60sCPUcap')))
    signal.setitimer(signal.ITIMER_REAL,60)
    parent=ROOT/'experiments/runs/20261025T040249_017306Z_source_independent_support_control'
    pr=ROOT/'experiments/runs/20261025T054134_079082Z_source_non_target_identity_control'
    source=ROOT/'experiments/results/realized_source_target_alignment_20261026.json';anchor=ROOT/'experiments/results/initial_source_alignment_anchor_20261026.json'
    old=json.loads(source.read_text());initial=json.loads(anchor.read_text())
    paths=[source,anchor,parent/'seen_comparison_scores.npz',pr/'source_A_scores.npy',pr/'non_target_assignments.npz']
    inputs={str(p):sha(p) for p in paths}
    for p in paths[2:]:assert inputs[str(p)]==old['input_hashes'][str(p)]
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_KD_component_accounting');run.mkdir();shutil.copy2(__file__,run/'source.py')
    write(run/'registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),script_sha256=sha(__file__),input_hashes=inputs,
        scope='Standard target/non-target KL chain rule on all12800archivedsourceAqueryallocations,baseline/X/P/N. No newmodel orreadout.',
        identities=['KL(q||p)=KL_Bern(q_y||p_y)+(1-q_y)*KL(q_nonconditional||p_nonconditional)',
                    'Mean-targetKL still includes(1-q_y)*KL(uniform4||p_nonconditional);it is not only true-class probability matching.',
                    'CE_y+KL=shared_mixed_binary_term+weighted_non_target_KL'],
        budget=dict(CPU_seconds=60,host_RSS_MiB=128,GPU_seconds=0),posthoc=True,no_CI_or_hypothesis_search=True,goal_complete=False))
    with np.load(pr/'non_target_assignments.npz') as z:
        frames=z['frames'];pos=2*np.arange(512)+(frames.reshape(512,2)!=0).argmin(1)
        d=z['original_directions'][pos].reshape(-1,5).astype(float);idx=z['coordinate_indices'][pos].reshape(-1,5)
    y=np.tile(np.repeat(np.arange(5),5),512);r=np.arange(12800)
    wrong=np.stack([np.flatnonzero(np.arange(5)!=cl) for cl in y])
    t=4*d;t-=t.max(1,keepdims=True);q=np.exp(t);q/=q.sum(1,keepdims=True);qp=np.take_along_axis(q,idx,1)
    bar=np.repeat(((1-q[r,y])/4)[:,None],5,axis=1);bar[r,y]=q[r,y]
    with np.load(parent/'seen_comparison_scores.npz') as z:banks={n:z[n].copy() for n in ['baseline',X,N]}
    banks[P]=np.load(pr/'source_A_scores.npy');result={};maximum=0.
    logsumexp=lambda a:np.log(np.exp(a-a.max(1,keepdims=True)).sum(1))+a.max(1)
    for name in ['baseline',X,P,N]:
        raw=8*banks[name].reshape(-1,5);total=logsumexp(raw);lp=raw-total[:,None]
        wrong_raw=np.take_along_axis(raw,wrong,1);wrong_total=logsumexp(wrong_raw)
        logp_non=wrong_raw-wrong_total[:,None];logp_mass=wrong_total-total
        ce=-lp[r,y];parts={}
        for ref,qq in [('original',q),('permuted',qp),('mean',bar)]:
            target_non=np.take_along_axis(qq,wrong,1);mass=target_non.sum(1);true=qq[r,y]
            conditional=target_non/mass[:,None]
            binary=true*(np.log(true)-lp[r,y])+mass*(np.log(mass)-logp_mass)
            tail=mass*np.sum(conditional*(np.log(conditional)-logp_non),1)
            direct=np.sum(qq*(np.log(qq)-lp),1)
            maximum=max(maximum,float(np.max(np.abs(binary+tail-direct))))
            assert binary.min()>-1e-12 and tail.min()>-1e-12
            expected=initial['anchor'][ref+'_KL' if ref!='mean' else 'shared_mean_target_KL'] if name=='baseline' else old['summary'][name][ref+'_KL' if ref!='mean' else 'shared_mean_target_KL']
            assert abs(direct.mean()-expected)<1e-12
            parts[ref]=dict(binary_teacher_mass_KL=float(binary.mean()),weighted_conditional_non_target_KL=float(tail.mean()),
                full_KL=float(direct.mean()),mixed_CE_binary_term=float((ce+binary).mean()))
        assert max(abs(parts[k]['binary_teacher_mass_KL']-parts['original']['binary_teacher_mass_KL']) for k in parts)<1e-12
        result[name]=dict(source_raw8_CE=float(ce.mean()),references=parts)
    assert maximum<1e-12
    peak=int(next(x for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmHWM:')).split()[1])/1024
    elapsed=time.monotonic()-start;assert elapsed<=60 and peak<=128 and 'torch' not in sys.modules
    out=dict(status='completed_exact_cached_KD_component_accounting',UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),
        summary=result,max_per_row_KL_chain_rule_error=maximum,input_hashes=inputs,script_sha256=sha(__file__),
        scope='Commondeployedraw8sourceprobe;Nactualtrainingusesnormalized4scores. Teacher-massmatchingisnotBayescalibration. An alignment-versus-uniform term isnotitselfa properclass-relationfidelityscore.',
        implication='A lower mean-targetKL can arise from true-classmass matching and/or a moreuniformconditionalnon-targetstudentdistribution. Neither meanKLnorun-normalizedalignmentalone adjudicatessemanticacquisition.',
        CPU_wall_seconds=elapsed,peak_host_RSS_MiB=peak,new_neural_fits=0,new_model_forwards=0,new_readouts=0,GPU_seconds=0,
        posthoc=True,independent_confirmation=False,causal_mechanism_identified=False,new_method_claim=False,goal_complete=False)
    write(run/'accounting.json',out);write(ROOT/'experiments/results/source_KD_component_accounting_20261026.json',out)
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(out,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
