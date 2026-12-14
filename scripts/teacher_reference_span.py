"""Decompose already observed reference changes; no new student or reference."""
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from run_kd_readout_replication import ROOT, read, write, sha, timer


CONFIG = ROOT / 'experiments/configs/teacher_reference_span.json'
RUN_PATH = None
TOL = 1e-10


def unit(x):
    x = np.asarray(x, np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    assert (n > 1e-12).all()
    return x / n


def unit_logit(x):
    return unit(x - x.mean(-1, keepdims=True))


def probability(x):
    p = np.exp(x - x.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def head_coefficients(reference):
    x = unit(reference)
    beta, intercept = [], []
    for f in range(5):
        ids = np.array([i for i in range(25) if i % 5 != f])
        mu = x[ids].mean(0)
        scale = np.sqrt(np.mean(np.sum((x[ids] - mu) ** 2, axis=1)))
        a = (x[ids] - mu) / scale
        target = np.eye(5)[ids // 5] - .2
        w = a.T @ np.linalg.solve(a @ a.T + .8 * np.eye(20), target)
        b = 4 * w / scale
        beta.append(b)
        intercept.append(.8 - mu @ b)
    return np.array(beta), np.array(intercept)


def hwm():
    return int(next(s.split()[1] for s in Path('/proc/self/status').read_text().splitlines()
                    if s.startswith('VmHWM:'))) * 1024


def main():
    global RUN_PATH
    begin = time.monotonic()
    cfg = read(CONFIG)
    timer(cfg['budget']['CPU_wall_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    curated_path = ROOT / cfg['replacement_result']
    curated = read(curated_path)
    assert curated['status'] == 'completed_checked_and_interpreted'
    parent = ROOT / curated['run']
    pm = read(parent / 'summary.json')
    assert sha(parent / 'summary.json') == curated['summary_sha256']
    assert sha(ROOT / curated['source']) == curated['source_sha256']
    registration = read(parent / 'registration.json')
    old_cfg = registration['config']
    features = ROOT / old_cfg['feature_run']
    original = ROOT / old_cfg['source_run']
    tasks = {t['task_id']: t for t in read(original / 'tasks.json')}
    inputs = {r['task_id']: r for r in read(original / 'inputs.json')}
    splits = read(original / 'splits.json')
    references = read(parent / 'references_frozen_before_fitting.json')['references']
    pins = read(parent / 'final_input_hashes.json')
    assert pins == {p: sha(p) for p in pins}
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
                                      + '_teacher_reference_span')
    run.mkdir(); RUN_PATH = run
    (run / 'source').mkdir()
    source = Path(__file__).resolve()
    shutil.copy2(source, run / 'source' / source.name)
    shutil.copy2(CONFIG, run / 'source' / CONFIG.name)
    meta = dict(status='registered_before_decomposition', UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg, config_sha256=sha(CONFIG), source_sha256=sha(source),
        parent_summary_sha256=sha(parent / 'summary.json'),parent_predictions_sha256=sha(parent / 'predictions.npz'),
        parent_final_input_hashes_sha256=sha(parent / 'final_input_hashes.json'),
        result_record_sha256=sha(curated_path), literature_sha256=sha(ROOT / cfg['literature']),
        command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        python=sys.version,numpy=np.__version__,old_outcomes_exposed=True,projection_uses_S25_only=True)
    write(run / 'registration.json',meta)
    with np.load(parent / 'predictions.npz',allow_pickle=False) as z:
        previous = {k:z[k] for k in z.files}
    cache = {}
    def data(path):
        key = str(path)
        if key not in cache:
            assert sha(path) == pins[key]
            with np.load(path,allow_pickle=False) as z:cache[key] = z['V'].copy()
        return cache[key]
    bank,checks = {},[]
    for tid,ref in references.items():
        task = tasks[tid]
        raw = data(features / 'features' / (tid+'.npz'))
        x = unit(raw); mu0 = x[:25].mean(0); centered = x[:25] - mu0
        u,s,vh = np.linalg.svd(centered,full_matrices=False)
        tol = max(centered.shape)*np.finfo(float).eps*s[0]
        rank = int((s>tol).sum())
        assert rank == 24, (tid,rank)
        q = vh[:rank].T
        qr,_ = np.linalg.qr((x[:24]-x[24]).T,mode='reduced')
        replacement = np.stack([data(Path(r['feature_path']))[r['row']] for r in ref['source_rows']])
        assert all(0 <= r['row'] < 25 for r in ref['source_rows'])
        full,inside,outside = {},{},{}
        errors = dict(replay=0.,S_logits=0.,S_probability=0.,old_all_images_identity=0.,QR=0.,additive=0.)
        for name,rr in [('old',raw[:25]),('replacement',replacement)]:
            beta,intercept = head_coefficients(rr)
            z,zp,zo,zqr = [],[],[],[]
            for f in range(5):
                c = intercept[f] + mu0 @ beta[f]
                b_in = q @ (q.T @ beta[f]); b_out = beta[f] - b_in
                z.append((x-mu0) @ beta[f] + c)
                zp.append((x-mu0) @ b_in + c)
                zo.append((x-mu0) @ b_out)
                zqr.append((x-mu0) @ (qr @ (qr.T @ beta[f])) + c)
            z,zp,zo,zqr = map(np.array,[z,zp,zo,zqr])
            expected = previous[tid+'__'+name+'_logits']
            errors['replay'] = max(errors['replay'],float(np.max(np.abs(z-expected))))
            errors['S_logits'] = max(errors['S_logits'],float(np.max(np.abs(z[:,:25]-zp[:,:25]))))
            errors['S_probability'] = max(errors['S_probability'],float(np.max(np.abs(probability(z[:,:25])-probability(zp[:,:25])))))
            errors['QR'] = max(errors['QR'],float(np.max(np.abs(zp-zqr))))
            errors['additive'] = max(errors['additive'],float(np.max(np.abs(z-zp-zo))))
            if name == 'old':errors['old_all_images_identity'] = float(np.max(np.abs(z-zp)))
            assert max(errors.values()) < 3e-11, (tid,name,errors)
            full[name],inside[name],outside[name] = z,zp,zo
        native_path = Path(inputs[tid]['native']['path'])
        assert sha(native_path) == pins[str(native_path)]
        with np.load(native_path,allow_pickle=False) as z:native_logits = np.asarray(z['original'],np.float64)
        native = unit_logit(native_logits)
        for name,z in [('old',full['old']),('replacement',full['replacement']),('inside',inside['replacement'])]:
            p = probability(z).mean(0)
            pred = p.argmax(1); fused = (native+unit_logit(np.log(p))).argmax(1)
            if name != 'inside':
                np.testing.assert_array_equal(pred,previous[tid+'__'+name+'_teacher'])
                np.testing.assert_array_equal(fused,previous[tid+'__'+name+'_fused'])
            bank[tid+'__'+name+'_probability'] = p
            bank[tid+'__'+name+'_teacher'] = pred
            bank[tid+'__'+name+'_fused'] = fused
            bank[tid+'__'+name+'_logits'] = z
        bank[tid+'__outside_logits'] = outside['replacement']
        bank[tid+'__native'] = native_logits.argmax(1)
        checks.append(dict(task_id=tid,rank=rank,rank_tolerance=float(tol),errors=errors,
            replacement_S_probability_float32_exact=bool(np.array_equal(probability(full['replacement'][:,:25]).astype(np.float32),probability(inside['replacement'][:,:25]).astype(np.float32)))))
    np.savez_compressed(run/'predictions_and_components.npz',**bank)
    write(run/'decomposition_frozen_before_truth_join.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        outputs_sha256=sha(run/'predictions_and_components.npz'),old_data_exposed=True,
        new_reference_selection=False,query_labels_used_for_decomposition=False,checks=checks))
    prior_rows = {r['task_id']:r for r in pm['episodes']}
    inherited = {(c['task_id'],c['image_row']):c for c in pm['previous_extra_native_break_cases']}
    cases,episodes = [],[]
    groups = {kind:dict(n=0,full_prefers_native=0,inside_prefers_native=0,both_prefer_native=0,
                        full_native_inside_other=0,full_other_inside_native=0)
              for kind in ['helpful','harmful','wrong_to_wrong']}
    for tid in references:
        task=tasks[tid];ids=np.array(splits[tid]['E'])
        truth=np.array([c for c,imgs in enumerate(task['assignments']['query']) for _ in imgs])[ids-25]
        row=dict(task_id=tid,dataset=task['dataset'],n=len(ids),correct={})
        for name in ['old','replacement','inside']:
            for kind in ['teacher','fused']:
                row['correct'][name+'_'+kind] = int((bank[tid+'__'+name+'_'+kind][ids]==truth).sum())
                if name!='inside':assert row['correct'][name+'_'+kind]==prior_rows[tid]['correct'][name+'_'+kind]
        row['correct']['native'] = int((bank[tid+'__native'][ids]==truth).sum())
        for j,i in enumerate(ids):
            a=int(bank[tid+'__native'][i]);b=int(bank[tid+'__old_fused'][i])
            if a!=b and np.all(bank[tid+'__old_logits'][:,i,b]-bank[tid+'__old_logits'][:,i,a]>TOL):
                kind='helpful' if b==truth[j] else ('harmful' if a==truth[j] else 'wrong_to_wrong')
                full_log=np.log(bank[tid+'__replacement_probability'][i]);inside_log=np.log(bank[tid+'__inside_probability'][i])
                fn=full_log[a]-full_log[b]>TOL;pn=inside_log[a]-inside_log[b]>TOL
                g=groups[kind];g['n']+=1;g['full_prefers_native']+=int(fn);g['inside_prefers_native']+=int(pn)
                g['both_prefer_native']+=int(fn and pn);g['full_native_inside_other']+=int(fn and not pn)
                g['full_other_inside_native']+=int(not fn and pn)
            if (tid,int(i)) in inherited:
                case=inherited[tid,int(i)].copy();k=case['teacher']
                margins={name:(bank[tid+'__'+name+'_logits'][:,i,a]-bank[tid+'__'+name+'_logits'][:,i,k]) for name in ['replacement','inside']}
                outside=bank[tid+'__outside_logits'][:,i,a]-bank[tid+'__outside_logits'][:,i,k]
                np.testing.assert_allclose(margins['replacement'],margins['inside']+outside,atol=3e-11,rtol=0)
                case['raw_margins_native_minus_old_error']={name:m.tolist() for name,m in margins.items()}
                case['raw_margins_native_minus_old_error']['outside']=outside.tolist()
                case['correct_pair_votes']={name:int((m>TOL).sum()) for name,m in margins.items()}
                case['mean_probability_pair_logodds']={name:float(np.log(bank[tid+'__'+name+'_probability'][i,a])-np.log(bank[tid+'__'+name+'_probability'][i,k])) for name in ['replacement','inside']}
                case['teacher_predictions']={name:int(bank[tid+'__'+name+'_teacher'][i]) for name in ['replacement','inside']}
                case['fused_predictions']={name:int(bank[tid+'__'+name+'_fused'][i]) for name in ['replacement','inside']}
                cases.append(case)
        episodes.append(row)
    assert len(cases)==4
    resources=dict(CPU_wall_seconds=time.monotonic()-begin,peak_host_RSS_bytes=hwm(),GPU_seconds=0,
        new_neural_fits=0,new_visual_forwards=0,new_reference_families=0,teacher_head_replays=150,
        independent_QR_projection_checks=150)
    assert resources['peak_host_RSS_bytes']<cfg['budget']['host_memory_MiB']*2**20
    assert pins=={p:sha(p) for p in pins}
    summary=dict(status='completed_checked',UTC=datetime.now(timezone.utc).isoformat(),
        registration_sha256=sha(run/'registration.json'),outputs_sha256=sha(run/'predictions_and_components.npz'),
        checks=checks,episodes=episodes,case_decompositions=cases,old_unanimous_comparison_groups=groups,
        aggregate_correct={k:sum(r['correct'][k] for r in episodes) for k in episodes[0]['correct']},
        resources=resources,confirmation=False,new_method_claim=False,goal_complete=False)
    write(run/'summary.json',summary);timer(0)
    print(__import__('json').dumps(dict(run=str(run.relative_to(ROOT)),counts=summary['aggregate_correct'],
        cases=[dict(task_id=c['task_id'],image_row=c['image_row'],votes=c['correct_pair_votes'],pair_logodds=c['mean_probability_pair_logodds'],teacher=c['teacher_predictions'],fused=c['fused_predictions']) for c in cases],
        groups=groups,resources=resources),ensure_ascii=False),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        if RUN_PATH is not None:
            write(RUN_PATH/'failure.json',dict(status='technical_failure',type=type(error).__name__,message=str(error),
                peak_host_RSS_bytes=hwm(),GPU_seconds=0,new_neural_fits=0))
        timer(0)
        raise
