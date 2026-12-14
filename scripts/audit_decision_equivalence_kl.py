"""Independent scalar/Newton verification of the operating-equivalent KL infimum."""
from pathlib import Path
from datetime import datetime, timezone
import math
import os
import shutil
import signal
import sys
import time
import numpy as np
from teacher_head_transport import ROOT, read, write, sha


def scalar(q, p):
    q = [float(v)/sum(float(x) for x in q) for v in q]
    p = [float(v)/sum(float(x) for x in p) for v in p]
    z = [math.log(v) for v in p]; mu = sum(z)/5
    c = [v-mu for v in z]; norm = math.sqrt(sum(v*v for v in c)); u = [v/norm for v in c]
    target = sum(a*b for a,b in zip(q,u))
    def evaluate(t):
        logits = [t*v for v in u]; peak = max(logits); e = [math.exp(v-peak) for v in logits]; total = sum(e)
        probs = [v/total for v in e]; mean = sum(a*b for a,b in zip(probs,u))
        variance = sum(a*(b-mean)**2 for a,b in zip(probs,u))
        kl = sum(a*(math.log(a)-v+peak+math.log(total)) for a,v in zip(q,logits))
        return kl, mean-target, variance
    boundary = target <= 0
    if boundary: t = 0.
    else:
        lo = 0.; hi = 1.
        for _ in range(60):
            if evaluate(hi)[1] >= 0: break
            hi *= 2
        else: raise AssertionError('No finite scalar bracket')
        t = (hi+lo)/2
        for _ in range(120):
            kl, derivative, curvature = evaluate(t)
            if abs(derivative) < 2e-15: break
            if derivative < 0: lo = t
            else: hi = t
            trial = t-derivative/curvature if curvature > 0 else float('nan')
            t = trial if math.isfinite(trial) and lo < trial < hi else (lo+hi)/2
        assert abs(evaluate(t)[1]) < 2e-12
    minimum, derivative, _ = evaluate(t)
    raw = sum(a*(math.log(a)-math.log(b)) for a,b in zip(q,p))
    return [raw, minimum, raw-minimum, t, norm, float(boundary)], u


def main(run):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    start = time.monotonic(); reg = read(run/'registration.json'); cfg = reg['config']
    assert reg['status'] == 'completed_pending_independent_audit'
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU scalar equivalence audit budget')))
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_audit_seconds'])
    for f,h in reg['source_sha256'].items(): assert sha(ROOT/f) == sha(run/'source'/f) == h
    for f,h in reg['input_sha256'].items(): assert sha(ROOT/f) == h
    assert sha(run/'result.json') == reg['result_sha256']
    freeze = read(run/'profiles_frozen_before_summary.json'); assert sha(run/'fidelity_profiles.npz') == freeze['profiles_sha256']
    assert sha(run/'targets.npz') == freeze['targets_sha256']
    source = Path(__file__).resolve(); dst = run/'source'/source.relative_to(ROOT); dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source,dst)
    registration = dict(UTC=datetime.now(timezone.utc).isoformat(), source_sha256=sha(source),
                        scope='Scalar reconstruction with safeguarded Newton instead of parent vector bisection. All target/classifier probabilities and positive-scale invariances;allU/E means and gaps. No labels,accuracy,neuralfit or prediction rule change.',
                        command=[sys.executable,*sys.argv], CPU_cap_seconds=cfg['budget']['CPU_audit_seconds'], GPU_seconds=0)
    write(run/'audit_registration.json',registration)
    parent = ROOT/cfg['parent']; scores = dict(np.load(parent/'scores.npz',allow_pickle=False))
    profiles = dict(np.load(run/'fidelity_profiles.npz',allow_pickle=False)); targets = dict(np.load(run/'targets.npz',allow_pickle=False))
    tasks = read(run/'tasks.json'); splits = read(run/'splits.json'); result = read(run/'result.json')
    expected = {(r['task_id'],r['state'],r['split']):r for r in result['episodes']}
    maximum_KL_error = maximum_scale_error = 0.; rows = 0; independent = []; vector_checks = 0
    for task in tasks:
        tid = task['task_id']; teacher = scores[tid+'__teacher']; native = scores[tid+'__native']
        for i in range(100):
            order = sorted(range(5), key=lambda c:(-float(native[i,c]),c)); probabilities = sorted((float(v) for v in teacher[i]),reverse=True)
            rank = [0.]*5
            for c,v in zip(order,probabilities): rank[c]=v
            assert rank == targets[tid+'__rank'][i].tolist()
        for state in cfg['states']:
            values = []
            for offset,i in enumerate(range(25,100)):
                q = targets[tid+('__rank' if state=='native_rank_teacher_confidence' else '__teacher')][i]
                p = scores[tid+'__'+state][i]; got, direction = scalar(q,p); original = profiles[tid+'__'+state][offset]
                error = max(abs(a-float(b)) for a,b in zip(got[:3],original[:3])); maximum_KL_error=max(maximum_KL_error,error); assert error<2e-12
                error = abs(got[3]-float(original[3]));maximum_scale_error=max(maximum_scale_error,error);assert error<1e-9
                assert abs(got[4]-float(original[4]))<1e-12 and got[5]==float(original[5])
                for scale in [.5,2.]:
                    z = [scale*math.log(float(v)) for v in p]; peak=max(z);e=[math.exp(v-peak) for v in z];pp=[v/sum(e) for v in e]
                    again,dd=scalar(q,pp)
                    assert max(abs(a-b) for a,b in zip(direction,dd))<1e-12 and abs(again[1]-got[1])<2e-12;vector_checks+=1
                values.append(got);rows+=1
            for split in ['U40','E']:
                ids=[i-25 for i in splits[tid][split]];value={k:sum(values[i][j] for i in ids)/len(ids) for j,k in enumerate(['raw_KL','ray_invariant_KL','removable_scale_KL','optimal_tau','source_centered_logit_norm'])}
                value['boundary_infimum_count']=int(sum(values[i][5] for i in ids));value['ratio_of_mean_removable_to_mean_raw_KL']=value['removable_scale_KL']/value['raw_KL']
                reference=expected[tid,state,split]
                for k,v in value.items(): assert abs(v-reference[k])<1e-9,(tid,state,split,k)
                independent.append(dict(task_id=tid,state=state,split=split,**value))
    assert rows==900 and vector_checks==1800
    for state,bank in result['aggregates'].items():
        for split in ['U40','E']:
            rr=[r for r in independent if r['state']==state and r['split']==split]
            for k in ['raw_KL','ray_invariant_KL','removable_scale_KL','optimal_tau','source_centered_logit_norm']:
                assert abs(sum(r[k] for r in rr)/4-bank[split][k])<1e-9
        for k in ['raw_KL','ray_invariant_KL','removable_scale_KL']:
            assert abs(bank['E'][k]-bank['U40'][k]-bank['E_minus_U'][k])<1e-13
    audit=dict(status='passed',CPU_seconds=time.monotonic()-start,GPU_seconds=0,independent_scalar_profiles=rows,
               positive_rescaling_checks=vector_checks,max_KL_value_error=maximum_KL_error,max_optimum_tau_error=maximum_scale_error,
               all24task_state_split_summaries_and_gaps_verified=True,all_source_and_input_hashes_verified=True,
               no_query_labels=True,no_new_accuracy=True,no_new_classifier_fit=True,
               source_sha256=sha(source),audit_registration_sha256=sha(run/'audit_registration.json'))
    write(run/'independent_audit.json',audit)
    result['status']='completed_audited_pending_interpretation';result['independent_audit_sha256']=sha(run/'independent_audit.json');write(run/'result.json',result)
    reg.update(status='completed_audited',result_sha256=sha(run/'result.json'),independent_audit_sha256=sha(run/'independent_audit.json'));write(run/'registration.json',reg)
    print(__import__('json').dumps(audit),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
