"""Check the CE+KL target algebra on archived deployment-score endpoints."""
import time
START = time.monotonic()
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'experiments/runs/20261025T001315_492160Z_source_context_cost_accounting'
PARENT = ROOT / 'experiments/runs/20261024T232256_581463Z_source_teacher_context_control'


def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def write(p, d):
    with p.open('x') as f: json.dump(d, f, ensure_ascii=False, indent=2, allow_nan=False); f.write('\n')


def lp(z):
    v = z-z.max(1, keepdims=True)
    return v-np.log(np.exp(v).sum(1, keepdims=True))


assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('10second algebra accounting cap')))
signal.setitimer(signal.ITIMER_REAL, max(.01, 10-(time.monotonic()-START)))
paths = [Path(__file__).resolve(), PARENT/'seen_comparison_scores.npz', PARENT/'source_schedule.npz',
         PARENT/'teacher_context_targets.npz', RUN/'result.json', RUN/'curation.json']
write(RUN/'joint_target_accounting_registration.json', dict(UTC=datetime.now(timezone.utc).isoformat(),
    status='posthoc_algebra_check_after_observing_worse_teacher_fidelity', CPU_seconds_cap=10,
    purpose='Distinguish teacher-only fidelity from the combined CE+KL formula before interpreting finite acquisition.',
    data_scope='Source training images only; fixed deployment-feature FP64 ridge scores. Not an exact replay of FP32/dropout training losses.',
    resources='Additional10second cap makes failed90+recovery40+audit40+algebra10 conservative total180seconds, equal to the original combined allocation. Actual failed-attempt time remains unknown.',
    input_and_code_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths},
    command=[sys.executable,*sys.argv], GPU_seconds=0, new_fits=0))
names=['baseline','raw_ce_labels','raw_ce_kd_real','raw_ce_kd_shuffle','raw_ce_kd_Qwen27','raw_ce_kd_Qwen27_shuffle','raw_ce_kd_CLIP27']
with np.load(PARENT/'seen_comparison_scores.npz') as z: scores={n:z[n].reshape(-1,5).copy() for n in names}
with np.load(PARENT/'source_schedule.npz') as z: old=z['teacher_directions'].copy()
with np.load(PARENT/'teacher_context_targets.npz') as z:
    refs={k:v.reshape(-1,5).astype(np.float64) for k,v in [('Qwen5',old),('Qwen27',z['Qwen27']),('CLIP27',z['CLIP27'])]}
y=np.tile(np.arange(5).repeat(5),512); onehot=np.eye(5)[y]; rows=np.arange(len(y)); results={}; error=0.
for ref,d in refs.items():
    lq=lp(4*d);q=np.exp(lq);m=(onehot+q)/2
    assert np.array_equal(m.argmax(1),y)
    logm=np.log(m);constant=(q*lq).sum(1)-2*(m*logm).sum(1);entry={}
    for n,s in scores.items():
        logp=lp(8*s);ce=-logp[rows,y];teacherKL=(q*(lq-logp)).sum(1)
        mixedKL=(m*(logm-logp)).sum(1);joint=ce+teacherKL
        error=max(error,float(abs(joint-2*mixedKL-constant).max()))
        # Independent positive-probability calculation of the two original terms.
        p=np.exp(8*s-(8*s).max(1,keepdims=True));p/=p.sum(1,keepdims=True)
        alternate=-np.log(p[rows,y])+(q*np.log(q/p)).sum(1)
        np.testing.assert_allclose(alternate,joint,atol=2e-12,rtol=0)
        entry[n]=dict(mean_CE=float(ce.mean()),mean_teacher_KL=float(teacherKL.mean()),
            mean_CE_plus_teacher_KL=float(joint.mean()),mean_KL_to_mixed_target=float(mixedKL.mean()),correct=int((s.argmax(1)==y).sum()))
    results[ref]=entry
assert error<2e-12
out=dict(status='source_deployment_joint_target_identity_verified', UTC=datetime.now(timezone.utc).isoformat(),
    n=12800, identity='CE(y,p)+KL(q||p)=2KL((onehot(y)+q)/2||p)+C(q,y)',
    mixed_target_top1_always_source_truth=True, max_identity_error=error, summaries=results,
    CPU_seconds=time.monotonic()-START, GPU_seconds=0, new_fits=0,
    boundary='Canonical deployment features with FP64 task solve. Actual source training used FP32 and dropout; these endpoints do not establish optimizer failure, full convergence, or an exact training loss replay.',
    posthoc_development_analysis=True,new_method_claim=False,goal_complete=False)
assert out['CPU_seconds']<10
write(RUN/'joint_target_accounting.json',out)
signal.setitimer(signal.ITIMER_REAL,0)
print(json.dumps(dict(status=out['status'],CPU_seconds=out['CPU_seconds'],Qwen27_common_reference=results['Qwen27'])),flush=True)
