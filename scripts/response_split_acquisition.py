"""Label-free fixed-rule acquisition/extension accounting oncached vectors."""
from datetime import datetime, timezone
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

from response_target_qualification import ROOT, npdata, read, sha, unit, write

CONFIG = ROOT/'experiments/configs/response_split_acquisition.json'
SOURCES = ['scripts/response_split_acquisition.py', 'scripts/response_target_qualification.py',
           str(CONFIG.relative_to(ROOT)), 'docs/literature/response_split_acquisition_20261022.json',
           'docs/EXPERIMENT_RULES.md']


def account(s, t):
    sm, tm = s.mean(0), t.mean(0)
    sc, tc = s-sm, t-tm
    bias = float(np.mean((sm-tm)**2))
    vs, vt = float(np.mean(sc*sc)), float(np.mean(tc*tc))
    cov = float(np.mean(sc*tc))
    pair = float(np.mean((s-t)**2))
    constant = float(np.mean((sm-t)**2))
    dist = np.mean((s[None]-t[:, None])**2, axis=-1)
    off = float(dist[~np.eye(len(s), dtype=bool)].mean())
    errors = [abs(pair-(bias+vs+vt-2*cov)), abs(pair-constant-(vs-2*cov)),
              abs((off-pair)-2*len(s)/(len(s)-1)*cov)]
    assert max(errors) < 2e-14
    denom = math.sqrt(vs)*math.sqrt(vt)
    correlation = cov/denom if denom > 0 else None
    assert correlation is None or abs(correlation) <= 1+1e-12
    return dict(paired_MSE=pair, source_E_mean_MSE=constant, mean_bias_MSE=bias,
                source_variance=vs, target_variance=vt, paired_covariance=cov,
                all_nonmatching_MSE=off, nonmatching_minus_paired=off-pair,
                dynamic_MSE_excess_over_Emean=pair-constant, trace_correlation=correlation,
                undefined_correlation=denom == 0), max(errors)


def smoke():
    rng = np.random.default_rng(20261022)
    t = rng.normal(size=(35, 5))
    a, _ = account(t, t)
    b, _ = account(3*t+np.arange(5), t)
    z, _ = account(np.zeros_like(t), t)
    assert abs(a['trace_correlation']-1) < 1e-14
    assert abs(a['trace_correlation']-b['trace_correlation']) < 1e-14
    assert z['trace_correlation'] is None
    return dict(status='passed', positive_alignment=True, scale_shift_invariance=True,
                zero_variance_undefined=True, new_fits=0)


def register(cfg):
    parent = ROOT/cfg['parent_run']
    pm = read(parent/'metadata.json')
    assert pm['status'] == 'completed_audited'
    assert sha(parent/'summary.json') == pm['summary_sha256']
    assert sha(parent/'scores.npz') == pm['scores_sha256']
    for f, h in pm['source_hashes'].items():assert sha(parent/'source'/f) == h
    for f in ['covariance_accounting.py', 'covariance_accounting_result.json']:
        assert sha(parent/f) == pm['artifacts'][f]
    original = Path(pm['original_parent'])
    tasks = read(original/'tasks.json')
    assert len(tasks) == 16 and {t['dataset'] for t in tasks} == set(cfg['datasets'])
    assert all(sorted(t['episode_id'] for t in tasks if t['dataset'] == d) == cfg['episode_ids'] for d in cfg['datasets'])
    pins = {str(parent/f): sha(parent/f) for f in ['metadata.json', 'summary.json', 'scores.npz',
            'covariance_accounting.py', 'covariance_accounting_result.json']}
    for f in ['tasks.json', 'splits.json', 'images.json']:
        pins[str(original/f)] = sha(original/f)
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_response_split_acquisition')
    run.mkdir()
    for f in SOURCES:
        dest = run/'source'/f
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/f, dest)
    for name, cmd in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff']),
                      ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd, cwd=ROOT))
    m = dict(status='registered_before_split_accounting', config=cfg,
             registered_UTC=datetime.now(timezone.utc).isoformat(),
             git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
             source_hashes={f: sha(ROOT/f) for f in SOURCES}, input_hashes=pins,
             parent=str(parent), source_provenance=pm['source_provenance'], weights_sha256=pm['weights_sha256'],
             command=[sys.executable, *sys.argv], python=sys.version, numpy=np.__version__,
             environment={k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
             query_truth_used=False, new_classification_metrics=0,
             baseline='ImportedCoOp+bothencoderLoRA,SDRoff;U40adaptation separatelydeclared.',
             inherited_not_freshly_revalidated=['raw images', 'neural checkpoints'],
             exposure='Same16olddevelopmenttasks,notconfirmation.', goal_complete=False)
    write(run/'registered_metadata.json', m)
    write(run/'metadata.json', m)
    return run, m, tasks


def analyze(run, m, tasks):
    parent = Path(m['parent'])
    bank = npdata(parent/'scores.npz')
    old = {e['task_id']: e for e in read(parent/'covariance_accounting_result.json')['episodes']}
    episodes = []
    audit = dict(status='pending', metric_cells=0, identity_checks=0, old_E_cells_reproduced=0,
                 old_E_scalar_fields_reproduced=0, max_identity_error=0., undefined_correlations=0)
    old_keys = list(old[tasks[0]['task_id']]['conditions']['native']['raw'])
    for task in tasks:
        tid = task['task_id']
        ids = dict(S=np.arange(25), U=bank[tid+'__U_rows'], E=bank[tid+'__E_rows'])
        assert [len(ids[k]) for k in ['S', 'U', 'E']] == [25, 40, 35]
        assert sorted(np.concatenate(list(ids.values())).tolist()) == list(range(100))
        assert len(set(task['image_keys'])) == 100
        teacher = bank[tid+'__teacher_actual__decoded']
        e = dict(task_id=tid, dataset=task['dataset'], episode_id=task['episode_id'], conditions={})
        for c in m['config']['conditions']:
            source = bank[tid+'__'+c+'__decoded']
            assert source.shape == teacher.shape == (100, 5)
            assert np.isfinite(source).all() and np.isfinite(teacher).all()
            e['conditions'][c] = {}
            for split, take in ids.items():
                record = {}
                for kind, s, t in [('raw', source[take], teacher[take]),
                                    ('direction', unit(source[take]), unit(teacher[take]))]:
                    value, error = account(s, t)
                    record[kind] = value
                    audit['metric_cells'] += 1
                    audit['identity_checks'] += 3
                    audit['max_identity_error'] = max(audit['max_identity_error'], error)
                    audit['undefined_correlations'] += int(value['trace_correlation'] is None)
                    if split == 'E':
                        for key in old_keys:
                            assert abs(value[key]-old[tid]['conditions'][c][kind][key]) < 2e-14
                            audit['old_E_scalar_fields_reproduced'] += 1
                        audit['old_E_cells_reproduced'] += 1
                e['conditions'][c][split] = record
        e['contrasts'] = {}
        for kind in ['raw', 'direction']:
            pairs = [('real_anchor_vs_anchor', 'real_response_anchor', 'anchor_only'),
                     ('real_vs_point', 'real_response', 'point_only'),
                     ('real_anchor_vs_shuffle', 'real_response_anchor', 'shuffled_response_anchor')]
            contrasts = {}
            for name, a, b in pairs:
                values = {}
                for split in ['S', 'U', 'E']:
                    av = e['conditions'][a][split][kind]['trace_correlation']
                    bv = e['conditions'][b][split][kind]['trace_correlation']
                    values[split] = av-bv if av is not None and bv is not None else None
                values['U_minus_E'] = values['U']-values['E'] if values['U'] is not None and values['E'] is not None else None
                contrasts[name] = values
            e['contrasts'][kind] = contrasts
        episodes.append(e)
    assert audit['metric_cells'] == 672 and audit['identity_checks'] == 2016
    assert audit['old_E_cells_reproduced'] == 224 and audit['old_E_scalar_fields_reproduced'] == 2016
    audit['status'] = 'passed'
    write(run/'audit.json', audit)
    return episodes, audit


def statistics(episodes, cfg):
    groups = [[e for e in episodes if e['dataset'] == d] for d in cfg['datasets']]
    rng = np.random.default_rng(20261022)
    draws = [rng.integers(0, 4, size=(8000, 4)) for _ in groups]
    values = {}
    for name, es in [('all', episodes), *zip(cfg['datasets'], groups)]:
        values[name] = {}
        for c in cfg['conditions']:
            values[name][c] = {split: {kind: {key: None if any(e['conditions'][c][split][kind][key] is None for e in es)
                    else float(np.mean([e['conditions'][c][split][kind][key] for e in es]))
                    for key in ['trace_correlation', 'paired_covariance', 'source_variance', 'target_variance', 'mean_bias_MSE', 'paired_MSE']}
                    for kind in ['raw', 'direction']} for split in ['S', 'U', 'E']}
    contrasts = {}
    for kind in ['raw', 'direction']:
        contrasts[kind] = {}
        for pair in episodes[0]['contrasts'][kind]:
            v = [[e['contrasts'][kind][pair]['U_minus_E'] for e in g] for g in groups]
            missing = [e['task_id'] for e in episodes if e['contrasts'][kind][pair]['U_minus_E'] is None]
            if missing:
                contrasts[kind][pair] = dict(mean_UminusE_increment=None, descriptive_bootstrap95=None,
                    undefined_task_ids=missing, no_task_dropping=True)
            else:
                a = [np.array(x) for x in v]
                boot = np.mean([x[d].mean(1) for x, d in zip(a, draws)], axis=0)
                contrasts[kind][pair] = dict(mean_UminusE_increment=float(np.mean(a)),
                    descriptive_bootstrap95=np.quantile(boot, [.025, .975]).tolist(),
                    by_dataset_mean={d: float(x.mean()) for d, x in zip(cfg['datasets'], a)})
    return dict(values=values, contrasts=contrasts)


def main():
    begin, cpu = time.monotonic(), time.process_time()
    cfg = read(CONFIG)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    def timeout(_signum, _frame):raise TimeoutError('Registered120second CPU stage exhausted;no automatic extension.')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_stage_wall_seconds'])
    run = None
    try:
        check = smoke()
        run, m, tasks = register(cfg)
        write(run/'smoke.json', check)
        episodes, audit = analyze(run, m, tasks)
        metrics = statistics(episodes, cfg)
        resources = dict(CPU_stage_wall_seconds=time.monotonic()-begin, CPU_process_seconds=time.process_time()-cpu,
                         peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                         GPU_seconds=0, new_model_forwards=0, new_readout_fits=0, new_neural_fits=0, new_classification_metrics=0)
        assert resources['peak_host_RSS_bytes'] < cfg['budget']['host_memory_GiB']*1024**3
        summary = dict(status='completed_audited_pending_interpretation', episodes=episodes, metrics=metrics,
                       audit=audit, resources=resources, query_truth_used=False, confirmation_claim=False, new_method_claim=False, goal_complete=False)
        write(run/'summary.json', summary)
        m.update(status='completed_audited', summary_sha256=sha(run/'summary.json'), resources=resources)
        write(run/'metadata.json', m)
        import json
        concise = {d: {c: {split: metrics['values'][d][c][split]['direction']['trace_correlation'] for split in ['S', 'U', 'E']}
            for c in ['point_only', 'real_response', 'anchor_only', 'real_response_anchor', 'shuffled_response_anchor']}
            for d in ['all', *cfg['datasets']]}
        print(json.dumps(dict(run=str(run), status=m['status'], direction_correlations=concise,
                             contrasts=metrics['contrasts'], audit=audit, resources=resources), ensure_ascii=False), flush=True)
    except BaseException as exc:
        if run is not None:write(run/'failure.json', dict(error=repr(exc), CPU_stage_seconds=time.monotonic()-begin))
        raise
    finally:signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':main()
