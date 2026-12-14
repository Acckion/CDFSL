"""Decompose archived source fidelity; no training, readout fit or target scoring."""
from datetime import datetime, timezone
import hashlib
import json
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
CONFIG = ROOT / 'experiments/configs/source_teacher_fidelity_components.json'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    assert not path.exists(), path
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def unit(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.mean(1, keepdims=True)
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    assert np.isfinite(z).all() and (norm > 1e-12).all()
    return z / norm


def components(s, t):
    ss = s.reshape(5, 5, 5)
    tt = t.reshape(5, 5, 5)
    sm = ss.mean(1, keepdims=True)
    tm = tt.mean(1, keepdims=True)
    sr = ss - sm
    tr = tt - tm
    out = dict(total_MSE=float(np.mean((s-t)**2)),
               class_mean_MSE=float(np.mean((sm-tm)**2)),
               within_class_MSE=float(np.mean((sr-tr)**2)),
               student_within_variance=float(np.mean(sr**2)),
               teacher_within_variance=float(np.mean(tr**2)),
               within_covariance=float(np.mean(sr*tr)))
    assert abs(out['total_MSE']-out['class_mean_MSE']-out['within_class_MSE']) < 1e-13
    assert abs(out['within_class_MSE']-out['student_within_variance']-
               out['teacher_within_variance']+2*out['within_covariance']) < 1e-13
    return out


def scalar_components(s, t):
    # Deliberately avoid reshape, broadcasting and vectorized class reductions.
    sums = dict.fromkeys(['total_MSE', 'class_mean_MSE', 'within_class_MSE',
                          'student_within_variance', 'teacher_within_variance',
                          'within_covariance'], 0.0)
    for c in range(5):
        for j in range(5):
            sm = sum(float(s[c*5+i, j]) for i in range(5)) / 5
            tm = sum(float(t[c*5+i, j]) for i in range(5)) / 5
            sums['class_mean_MSE'] += (sm-tm)**2 / 25
            for i in range(5):
                sv, tv = float(s[c*5+i, j]), float(t[c*5+i, j])
                a, b = sv-sm, tv-tm
                sums['total_MSE'] += (sv-tv)**2 / 125
                sums['within_class_MSE'] += (a-b)**2 / 125
                sums['student_within_variance'] += a*a / 125
                sums['teacher_within_variance'] += b*b / 125
                sums['within_covariance'] += a*b / 125
    return sums


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    started = time.monotonic()
    cfg = read(CONFIG)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU cap')))
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_wall_seconds'])
    parent = ROOT / cfg['parent_run']
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_source_teacher_fidelity_components')
    run.mkdir()
    paths = [CONFIG, Path(__file__), parent/'source_scores.npz', parent/'source_analysis.json',
             parent/'registration.json', ROOT/'docs/EXPERIMENT_RULES.md']
    pins = {str(p): sha(p) for p in paths}
    old = read(parent/'source_analysis.json')
    assert old['status'] == 'completed_source_only_comparison_independent_primal_replay'
    assert len(old['rows']) == 224
    reg = dict(UTC=datetime.now(timezone.utc).isoformat(),
               status='registered_after_outcome_exposure_before_component_analysis',
               config=cfg, input_hashes=pins, command=[sys.executable, *sys.argv],
               git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
               python=sys.version, numpy=np.__version__, environment={k:os.environ.get(k) for k in
                   ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
               new_GPU_seconds=0, new_fits=0, goal_complete=False)
    write(run/'registration.json', reg)
    shutil.copy2(__file__, run/'source_teacher_fidelity_components.py')
    rng = np.random.default_rng(20261104)
    synthetic = unit(rng.normal(size=(25,5)))
    labels = unit(np.eye(5)[np.repeat(np.arange(5),5)])
    smoke = components(labels, synthetic)
    scalar_smoke = scalar_components(labels, synthetic)
    assert smoke['student_within_variance'] < 1e-28
    assert abs(smoke['within_covariance']) < 1e-20
    assert max(abs(smoke[k]-scalar_smoke[k]) for k in smoke) < 1e-13
    write(run/'math_smoke.json', dict(status='passed', label_within_variance_zero=True,
                                     scalar_identity_replayed=True))
    truth = np.repeat(np.arange(5),5)
    rows = []
    largest = 0.0
    with np.load(parent/'source_scores.npz') as bank:
        assert len(bank.files) == 1568
        for row in old['rows']:
            tid = row['task_id']
            t = unit(bank[tid+'__Qwen'])
            metrics = {}
            for m in cfg['protocol']['methods']:
                raw = bank[tid+'__'+m]
                assert raw.shape == (25,5)
                assert int((raw.argmax(1)==truth).sum()) == row['counts'][m]
                s = unit(raw)
                values = components(s,t)
                assert abs(values['total_MSE']-row['teacher_direction_MSE'][m]) < 1e-13
                scalar = scalar_components(s,t)
                err = max(abs(values[k]-scalar[k]) for k in values)
                assert err < 1e-13
                largest = max(largest, err)
                metrics[m] = values
            rows.append(dict(task_id=tid, split=row['split'], metrics=metrics))
    summary = {}
    for split in cfg['protocol']['splits']:
        rr = [r for r in rows if r['split']==split]
        pooled = {m:{k:float(np.mean([r['metrics'][m][k] for r in rr]))
                     for k in rr[0]['metrics'][m]} for m in cfg['protocol']['methods']}
        contrasts = {}
        for ref in ['baseline','labels','teacher','within_class_shuffle','shared_label_shuffle']:
            new, oldm = pooled['shared_label_teacher'], pooled[ref]
            terms = dict(total_MSE_reduction=oldm['total_MSE']-new['total_MSE'],
                         class_mean_MSE_reduction=oldm['class_mean_MSE']-new['class_mean_MSE'],
                         student_variance_reduction=oldm['student_within_variance']-new['student_within_variance'],
                         twice_within_covariance_increase=2*(new['within_covariance']-oldm['within_covariance']))
            assert abs(terms['total_MSE_reduction']-sum(v for k,v in terms.items() if k!='total_MSE_reduction')) < 1e-13
            contrasts[ref] = terms
        summary[split] = dict(tasks=len(rr), query_allocations=25*len(rr),
                              pooled=pooled, shared_real_vs_controls=contrasts)
    assert summary['train']['tasks']==128 and summary['validation']['tasks']==96
    for p,digest in pins.items():
        assert sha(Path(p)) == digest,p
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    assert rss <= cfg['budget']['host_RSS_MiB']*1024**2
    result = dict(status='completed_1568score_checks_and_scalar_component_replay',
                  UTC=datetime.now(timezone.utc).isoformat(), run=str(run.relative_to(ROOT)),
                  summary=summary, rows=rows, scalar_max_error=largest,
                  archived_correctness_and_MSE_replays=1568,
                  CPU_seconds=time.monotonic()-started, peak_RSS_bytes=rss,
                  registration_sha256=sha(run/'registration.json'),
                  new_GPU_seconds=0,new_fits=0,new_visual_forwards=0,
                  independent_confirmation=False,new_method_claim=False,goal_complete=False)
    write(run/'analysis.json',result)
    write(ROOT/'experiments/results/source_teacher_fidelity_components_20261024.json',
          {k:v for k,v in result.items() if k!='rows'})
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({k:result[k] for k in ['status','run','summary','CPU_seconds','scalar_max_error']},ensure_ascii=False))


if __name__=='__main__':
    main()
