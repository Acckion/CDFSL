"""Replay two historical readouts, using actual teacher targets and frozen students."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'experiments/configs/decision_readout_contract.json'
def read(p): return json.loads(Path(p).read_text())
def write(p, v): Path(p).write_text(json.dumps(v, ensure_ascii=False, indent=2)+'\n')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def data(p):
    with np.load(p, allow_pickle=False) as z: return {k:z[k] for k in z.files}
def softmax(x):
    x = np.asarray(x, dtype=float); y = np.exp(x-x.max(-1, keepdims=True))
    return y/y.sum(-1, keepdims=True)
def unit(x):
    x = np.asarray(x, dtype=float); x = x-x.mean(-1, keepdims=True)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x), where=n>1e-12)
def predict(pn, p, name):
    assert np.isfinite(p).all() and (p>0).all()
    np.testing.assert_allclose(p.sum(-1), 1, atol=1e-14, rtol=0)
    if name == 'probability_half': return .5*pn+.5*p
    assert name == 'logit_direction_half'
    return .5*unit(np.log(pn))+.5*unit(np.log(p))
def scalar_unit(x):
    z = [float(a)-math.fsum(float(t) for t in x)/len(x) for a in x]
    n = math.sqrt(math.fsum(a*a for a in z))
    return np.array([v/n for v in z]) if n>1e-12 else np.zeros(len(x))
def count(pred, truth, native):
    c, n = pred==truth, native==truth
    r = dict(correct=int(c.sum()), n=len(c), rescues=int((c&~n).sum()), breaks=int((~c&n).sum()))
    assert r['correct']-int(n.sum()) == r['rescues']-r['breaks']
    return r


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    begin = time.monotonic(); cfg = read(CONFIG)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU budget')))
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_seconds'])
    parent, old, span = [ROOT/cfg[k] for k in ['primary_parent','historical_readout_parent','span_parent']]
    pm, om = read(parent/'metadata.json'), read(old/'metadata.json')
    assert pm['status'] == om['status'] == 'completed_audited'
    assert sha(parent/'summary.json') == pm['summary_sha256']
    assert sha(old/'features.npz') == om['features_sha256'] and sha(old/'summary.json') == om['summary_sha256']
    assert read(span/'independent_QR_audit.json')['status'] == 'passed'
    original = Path(om['original_parent'])
    tasks, splits, inputs = read(parent/'tasks.json'), read(parent/'splits.json'), read(parent/'inputs.json')
    all_tasks = read(original/'tasks.json'); old_tasks = {t['task_id']:t for t in all_tasks}
    assert len(tasks) == 4 and len(all_tasks) == 16
    assert set(t['dataset'] for t in tasks) == set(cfg['datasets'])
    pins = {}
    def pin(p, expected=None):
        h = sha(p)
        if expected is not None: assert h == expected, str(p)
        pins[str(p)] = h
    for folder, files in [(parent,['metadata.json','summary.json','audit.json','scores.npz','tasks.json','splits.json','inputs.json','full_conditions.jsonl','scope_accounting/result.json']),
                         (old,['metadata.json','features.npz','summary.json']),
                         (span,['predictions.npz','independent_QR_audit.json','result.json']),
                         (original,['tasks.json'])]:
        for f in files: pin(folder/f)
    records = {(r['task_id'],r['condition']):r for r in map(json.loads,(parent/'full_conditions.jsonl').read_text().splitlines())}
    for t, i in zip(tasks, inputs):
        tid = t['task_id']; assert tid == i['task_id']
        assert t['image_keys'] == old_tasks[tid]['image_keys'] and t['class_names'] == old_tasks[tid]['class_names']
        for c in ['native']:
            pin(i['controls'][c]['path'], i['controls'][c]['sha256'])
        for c in ['teacher_reference','native_rank_teacher_confidence']:
            r = records[tid,c]; pin(parent/r['output'],r['output_sha256'])
    # Freeze exact sources and rules before new paired prediction outcomes.
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_decision_readout_contract')
    run.mkdir()
    sources = ['scripts/decision_readout_contract.py',str(CONFIG.relative_to(ROOT)),'docs/EXPERIMENT_RULES.md']
    for f in sources:
        dest = run/'source'/f; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT/f,dest)
    m = dict(status='registered_before_new_paired_replay', UTC=datetime.now(timezone.utc).isoformat(), config=cfg,
        parent_hashes=pins, source_hashes={f:sha(ROOT/f) for f in sources},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        command=[sys.executable,*sys.argv], python=sys.version,numpy=np.__version__,
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        inherited_provenance=dict(weights=pm['weights'], weights_sha256=pm['weights_sha256'],source_provenance=pm['source_provenance']),
        post_outcome_development=True, raw_images_and_models_not_reread=True, goal_complete=False)
    (run/'git-status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=ROOT))
    (run/'git.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    write(run/'registration.json',m)
    oldf, archived, alternative = data(old/'features.npz'), data(parent/'scores.npz'), data(span/'predictions.npz')
    arrays, prepared, audit = {}, [], dict(scalar_score_rows=0, scalar_max_error=0., historical_teacher_prediction_identities=0,
        primary_probability_count_identities=0, actual_target_identities=0, same_winner_preservation_rows=0)
    rng = np.random.default_rng(20261022); z = rng.normal(size=(7,5)); np.testing.assert_allclose(unit(z),unit(4*z+.7),atol=1e-14,rtol=0)
    for t in all_tasks:
        tid = t['task_id']; e = oldf[tid+'__E_rows']; zn = oldf[tid+'__native_E']
        pn, pt = softmax(zn), oldf[tid+'__original_probability__E']
        states = dict(native=pn,actual_teacher=pt)
        if t['episode_id'] == 4:
            i = next(v for v in inputs if v['task_id']==tid)
            assert np.array_equal(e,np.array(splits[tid]['E']))
            np.testing.assert_array_equal(pn,archived[tid+'__native'][e])
            np.testing.assert_array_equal(pt,archived[tid+'__teacher'][e]); audit['actual_target_identities'] += 1
            for name in ['teacher_reference','native_rank_teacher_confidence']:
                rr = records[tid,name]; zz = data(parent/rr['output'])['original'][e]
                states[name] = softmax(zz)
                np.testing.assert_array_equal(states[name],archived[tid+'__'+name][e])
            arrays[tid+'__span_full'] = alternative[tid+'__full'][e]
            arrays[tid+'__span_observed_equivalent'] = alternative[tid+'__actual_fold_S5_plus_U40'][e]
        arrays[tid+'__E_rows'] = e; arrays[tid+'__native_probability'] = pn
        for name, p in states.items():
            arrays[tid+'__'+name+'__standalone'] = p
            for interface in cfg['readouts']:
                scores = predict(pn,p,interface)
                arrays[tid+'__'+name+'__'+interface] = scores
                common = pn.argmax(1)==p.argmax(1)
                assert np.array_equal(scores[common].argmax(1),pn[common].argmax(1));audit['same_winner_preservation_rows'] += int(common.sum())
                for j in range(len(p)):
                    ref = .5*pn[j]+.5*p[j] if interface=='probability_half' else .5*scalar_unit(np.log(pn[j]))+.5*scalar_unit(np.log(p[j]))
                    err = float(abs(ref-scores[j]).max()); audit['scalar_max_error']=max(err,audit['scalar_max_error'])
                    assert err<2e-14 and ref.argmax()==scores[j].argmax();audit['scalar_score_rows'] += 1
        prepared.append(dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],conditions=list(states)))
    np.savez_compressed(run/'predictions.npz',**arrays)
    write(run/'predictions_frozen_before_accuracy.json',dict(UTC=datetime.now(timezone.utc).isoformat(),sha256=sha(run/'predictions.npz'),prepared=prepared))
    historical = {r['task_id']:r for r in read(old/'summary.json')['episodes']}
    prior = {r['task_id']:r for r in read(parent/'scope_accounting/result.json')['episodes']}
    prior_primary = {r['task_id']:r for r in read(parent/'summary.json')['episodes']}
    rows = []
    for t in prepared:
        tid=t['task_id']; e=arrays[tid+'__E_rows']; truth=(e-25)//15; native=arrays[tid+'__native__standalone'].argmax(1)
        row={**t,'native_correct':int((native==truth).sum()),'readouts':{},'standalone':{}}
        for name in t['conditions']:
            row['standalone'][name]=count(arrays[tid+'__'+name+'__standalone'].argmax(1),truth,native)
            row['readouts'][name]={}
            for interface in cfg['readouts']:
                pred=arrays[tid+'__'+name+'__'+interface].argmax(1)
                row['readouts'][name][interface]=count(pred,truth,native)
                if name=='actual_teacher' and interface=='logit_direction_half':
                    np.testing.assert_array_equal(pred,historical[tid]['direct']['original_logratio']['predictions'])
                    audit['historical_teacher_prediction_identities']+=1
            if t['episode_id']==4:
                old_name='teacher' if name=='actual_teacher' else name
                expected = prior_primary[tid]['accuracy']['native']['E']['correct'] if name=='native' else prior[tid]['fixed_context'][old_name]['E']['correct']
                assert row['readouts'][name]['probability_half']['correct']==expected
                audit['primary_probability_count_identities']+=1
        if t['episode_id']==4:
            full=arrays[tid+'__span_full'].argmax(1); proj=arrays[tid+'__span_observed_equivalent'].argmax(1)
            changed=full!=proj; lost=(full==truth)&(proj!=truth); sp=arrays[tid+'__teacher_reference__standalone'].argmax(1)
            row['span_compatibility']=dict(changed=int(changed.sum()),student_matches_full_on_changed=int((changed&(sp==full)).sum()),
                student_matches_projection_on_changed=int((changed&(sp==proj)).sum()),student_matches_neither_on_changed=int((changed&(sp!=full)&(sp!=proj)).sum()),
                full_correct_student_wrong_total=int(((full==truth)&(sp!=truth)).sum()),full_correct_projection_wrong=int(lost.sum()),
                student_wrong_on_full_correct_projection_wrong=int((lost&(sp!=truth)).sum()),student_matches_projection_on_full_correct_projection_wrong=int((lost&(sp==proj)).sum()))
        rows.append(row)
    assert audit['historical_teacher_prediction_identities']==16 and audit['actual_target_identities']==4
    assert audit['primary_probability_count_identities']==16
    groups={}
    for tag,subset in [('primary4',[r for r in rows if r['episode_id']==4]),('context16',rows)]:
        conditions=cfg['primary_conditions'] if tag=='primary4' else ['native','actual_teacher']
        groups[tag]={}
        for name in conditions:
            groups[tag][name]={k:{v:sum(r['readouts'][name][k][v] for r in subset) for v in ['correct','n','rescues','breaks']} for k in cfg['readouts']}
    audit['status']='passed'
    result=dict(status='completed_audited_pending_interpretation',config=cfg,run=str(run.relative_to(ROOT)),episodes=rows,aggregates=groups,audit=audit,
        resources=dict(CPU_seconds=time.monotonic()-begin,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_seconds=0,new_fits=0,new_model_forwards=0),
        confirmation=False,new_method_claim=False,goal_complete=False)
    assert result['resources']['peak_RSS_bytes']<=cfg['budget']['host_memory_GiB']*2**30
    write(run/'result.json',result)
    print(json.dumps(dict(run=result['run'],aggregates=groups,audit=audit,resources=result['resources'])),flush=True)


if __name__=='__main__':main()
