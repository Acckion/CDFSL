"""One fixed, disjoint reference replacement; cached frozen features only."""
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from run_kd_readout_replication import ROOT, read, write, sha, timer


CONFIG = ROOT / 'experiments/configs/teacher_reference_replacement.json'
TOL = 1e-10


def unit_rows(x):
    x = np.asarray(x, np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    assert (n > 1e-12).all()
    return x / n


def unit_logits(z):
    return unit_rows(np.asarray(z, np.float64) - np.asarray(z, np.float64).mean(-1, keepdims=True))


def probability(z):
    x = np.asarray(z, np.float64)
    x = np.exp(x - x.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def heads(reference, evaluation, svd_check):
    rr, xx = unit_rows(reference), unit_rows(evaluation)
    scores, maximum = [], 0.0
    for f in range(5):
        train = np.array([i for i in range(25) if i % 5 != f])
        mu = rr[train].mean(0)
        scale = np.sqrt(np.mean(np.sum((rr[train] - mu) ** 2, axis=1)))
        assert scale > 1e-12
        a = (rr[train] - mu) / scale
        target = np.eye(5)[train // 5] - .2
        w = a.T @ np.linalg.solve(a @ a.T + .8 * np.eye(20), target)
        z = 4 * ((xx - mu) / scale @ w + .2)
        if svd_check:
            u, singular, vh = np.linalg.svd(a, full_matrices=False)
            ws = (vh.T * (singular / (singular * singular + .8))) @ u.T @ target
            zs = 4 * ((xx - mu) / scale @ ws + .2)
            maximum = max(maximum, float(np.max(np.abs(z - zs))))
            assert maximum < 3e-11
        scores.append(z)
    return np.array(scores), maximum


def hwm():
    return int(next(s.split()[1] for s in Path('/proc/self/status').read_text().splitlines()
                    if s.startswith('VmHWM:'))) * 1024


def main():
    begin = time.monotonic()
    cfg = read(CONFIG)
    timer(cfg['budget']['CPU_wall_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    parent, features = ROOT / cfg['source_run'], ROOT / cfg['feature_run']
    assert read(parent / 'metadata.json')['status'] == read(features / 'metadata.json')['status'] == 'completed_audited'
    tasks, inputs = read(parent / 'tasks.json'), {r['task_id']: r for r in read(parent / 'inputs.json')}
    source_tasks, images = read(features / 'tasks.json'), read(features / 'images.json')
    digests = {r['task_id']: r['sha256'] for r in read(features / 'feature_records.json')}
    source_by_id = {t['task_id']: t for t in source_tasks}
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
                                      + '_teacher_reference_replacement')
    run.mkdir()
    (run / 'source').mkdir()
    source = Path(__file__).resolve()
    shutil.copy2(source, run / 'source' / source.name)
    shutil.copy2(CONFIG, run / 'source' / CONFIG.name)
    pins = {str(p): sha(p) for folder in [parent, features] for p in
            [folder / 'metadata.json', folder / 'tasks.json', folder / 'inputs.json'] if p.exists()}
    for p in [features / 'feature_records.json', features / 'images.json', parent / 'splits.json',
              ROOT / cfg['consistency_run'] / 'summary.json', ROOT / cfg['literature']]:
        pins[str(p)] = sha(p)
    registration = dict(UTC=datetime.now(timezone.utc).isoformat(), config=cfg, config_sha256=sha(CONFIG),
        source_sha256=sha(source), input_sha256=pins, command=[sys.executable,*sys.argv],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        python=sys.version,numpy=np.__version__,data_role='Previously exposed development data;no restored independence.',
        status='registered_before_reference_fits')
    write(run / 'registration.json', registration)
    pool, vectors, origin, labels = {}, {}, {}, {}
    duplicate_checks = 0
    for task in source_tasks:
        tid = task['task_id']; path = features / 'features' / (tid + '.npz')
        assert sha(path) == digests[tid]
        pins[str(path)] = digests[tid]
        with np.load(path, allow_pickle=False) as z:
            value = z['V'][:25].copy()
        assert value.shape == (25,2048) and np.isfinite(value).all()
        for c,cid in enumerate(task['assignments']['class_ids']):
            for j in range(5):
                i = c*5+j; key = task['image_keys'][i]; label = (task['dataset'],cid)
                if key in vectors:
                    assert labels[key] == label and np.array_equal(vectors[key],value[i]), key
                    duplicate_checks += 1
                else:
                    vectors[key] = value[i].copy(); labels[key] = label
                    origin[key] = dict(task_id=tid,feature_path=str(path),row=i)
                pool.setdefault(label,set()).add(key)
    eligible, excluded, references = [], [], {}
    rng = np.random.default_rng(cfg['seed'])
    for task in tasks:
        tid = task['task_id']; forbidden = set(task['image_keys'])
        raw_hash = {images[k]['sha256'] for k in forbidden}
        crop_hash = {images[k]['crop224_sha256'] for k in forbidden}
        candidates = []
        for cid in task['assignments']['class_ids']:
            candidates.append(sorted(k for k in pool[task['dataset'],cid] if k not in forbidden
                and images[k]['sha256'] not in raw_hash and images[k]['crop224_sha256'] not in crop_hash))
        if min(map(len,candidates)) < 5:
            excluded.append(dict(task_id=tid,dataset=task['dataset'],candidate_counts=list(map(len,candidates)),
                reason='Insufficient other-support references;no query fallback.'))
            continue
        chosen = [str(k) for group in candidates for k in rng.choice(group,size=5,replace=False)]
        assert len(chosen) == len(set(chosen)) == 25
        assert all(k not in forbidden and images[k]['sha256'] not in raw_hash
                   and images[k]['crop224_sha256'] not in crop_hash for k in chosen)
        references[tid] = dict(image_keys=chosen,candidate_counts=list(map(len,candidates)),
            source_rows=[origin[k] for k in chosen],
            raw_sha256=[images[k]['sha256'] for k in chosen],crop_sha256=[images[k]['crop224_sha256'] for k in chosen])
        eligible.append(task)
    assert len(eligible) == 15 and len(excluded) == 1 and excluded[0]['task_id'] == 'CropDiseases_ep04'
    write(run / 'references_frozen_before_fitting.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        references=references,ineligible=excluded,duplicate_support_vector_checks=duplicate_checks))
    outputs, maximum_old, maximum_svd = {}, 0.0, 0.0
    for task in eligible:
        tid = task['task_id']; item = inputs[tid]
        assert task['image_keys'] == source_by_id[tid]['image_keys']
        f = features / 'features' / (tid + '.npz')
        with np.load(f,allow_pickle=False) as z:
            original = np.asarray(z['V'],np.float64)
        teacher_path = parent / item['teacher_path']; native_path = Path(item['native']['path'])
        assert sha(teacher_path) == item['teacher_sha256'] and sha(native_path) == item['native']['sha256']
        pins[str(teacher_path)] = item['teacher_sha256']; pins[str(native_path)] = item['native']['sha256']
        with np.load(teacher_path,allow_pickle=False) as z:
            old_logits = np.asarray(z['original'],np.float64)
        with np.load(native_path,allow_pickle=False) as z:
            native_logits = np.asarray(z['original'],np.float64)
        replay,_ = heads(original[:25],original,False)
        maximum_old = max(maximum_old,float(np.max(np.abs(replay-old_logits))))
        assert maximum_old < 3e-12
        replacement = np.stack([vectors[k] for k in references[tid]['image_keys']])
        new_logits,err = heads(replacement,original,True)
        maximum_svd = max(maximum_svd,err)
        native = unit_logits(native_logits)
        old_probability,new_probability = probability(old_logits).mean(0),probability(new_logits).mean(0)
        old_fused = native + unit_logits(np.log(old_probability))
        new_fused = native + unit_logits(np.log(new_probability))
        for name,z in [('old',old_logits),('replacement',new_logits)]:
            votes = ((z[:,:,:,None]-z[:,:,None,:])>TOL).sum(0)
            outputs[tid+'__'+name+'_votes'] = votes
        for name,value in [('native',native_logits.argmax(1)),('old_teacher',old_probability.argmax(1)),
                            ('replacement_teacher',new_probability.argmax(1)),('old_fused',old_fused.argmax(1)),
                            ('replacement_fused',new_fused.argmax(1)),('old_logits',old_logits),('replacement_logits',new_logits)]:
            outputs[tid+'__'+name] = value
    write(run/'final_input_hashes.json',pins)
    np.savez_compressed(run/'predictions.npz',**outputs)
    write(run/'predictions_frozen_before_truth_join.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        predictions_sha256=sha(run/'predictions.npz'),old_outcomes_already_known=True,
        replacement_labels_only_from_other_support_rows=True,query_labels_used_for_fitting=False))
    splits = read(parent/'splits.json')
    previous = read(ROOT/cfg['consistency_run']/'summary.json')
    prior = {(r['task_id'],r['split']):r for r in previous['episodes']}
    extra = {(r['task_id'],r['image_row']):r for r in previous['additional_raw_teacher_break_cases']}
    totals = {kind:{str(v):0 for v in range(6)} for kind in ['helpful','harmful','wrong_to_wrong']}
    rows,cases = [],[]
    for task in eligible:
        tid=task['task_id']; ids=np.array(splits[tid]['E'])
        truth=np.array([c for c,imgs in enumerate(task['assignments']['query']) for _ in imgs])[ids-25]
        native,old_fused = [outputs[tid+'__'+k][ids] for k in ['native','old_fused']]
        row=dict(task_id=tid,dataset=task['dataset'],n=len(ids),
            correct={name:int((outputs[tid+'__'+name][ids]==truth).sum()) for name in
                     ['native','old_teacher','replacement_teacher','old_fused','replacement_fused']},
            old_unanimous_comparison_replacement_votes={kind:{str(v):0 for v in range(6)} for kind in totals})
        assert row['correct']['native']==prior[tid,'E']['native_correct']
        assert row['correct']['old_fused']==prior[tid,'E']['ideal_correct']
        for j,i in enumerate(ids):
            a,b=int(native[j]),int(old_fused[j])
            if a!=b and outputs[tid+'__old_votes'][i,b,a]==5:
                kind='helpful' if b==truth[j] else ('harmful' if a==truth[j] else 'wrong_to_wrong')
                v=str(int(outputs[tid+'__replacement_votes'][i,b,a]))
                row['old_unanimous_comparison_replacement_votes'][kind][v]+=1;totals[kind][v]+=1
            if (tid,int(i)) in extra:
                case=extra[tid,int(i)].copy(); k=case['teacher']
                case['replacement_votes_for_old_teacher_error_over_native']=int(outputs[tid+'__replacement_votes'][i,k,a])
                case['replacement_teacher_prediction']=int(outputs[tid+'__replacement_teacher'][i])
                case['replacement_fused_prediction']=int(outputs[tid+'__replacement_fused'][i])
                cases.append(case)
        rows.append(row)
    assert sum(totals['helpful'].values())==24 and sum(totals['harmful'].values())==14 and len(cases)==4
    draws=np.random.default_rng(cfg['seed']); boot=np.zeros(8000);domain_delta={}
    for dataset in cfg['datasets']:
        rr=[r for r in rows if r['dataset']==dataset]
        delta=np.array([100*(r['correct']['replacement_fused']-r['correct']['old_fused'])/r['n'] for r in rr])
        domain_delta[dataset]=float(delta.mean())
        boot+=delta[draws.integers(len(delta),size=(8000,len(delta)))].mean(1)/4
    resources=dict(CPU_wall_seconds=time.monotonic()-begin,GPU_seconds=0,new_neural_fits=0,new_forwards=0,
        old_head_replays=75,new_teacher_heads=75,independent_SVD_checks=75,peak_host_RSS_bytes=hwm())
    assert resources['peak_host_RSS_bytes']<cfg['budget']['host_memory_MiB']*2**20
    assert pins=={p:sha(p) for p in pins}
    summary=dict(status='completed_checked',UTC=datetime.now(timezone.utc).isoformat(),config_sha256=sha(CONFIG),
        registration_sha256=sha(run/'registration.json'),references_sha256=sha(run/'references_frozen_before_fitting.json'),
        final_input_hashes_sha256=sha(run/'final_input_hashes.json'),predictions_sha256=sha(run/'predictions.npz'),
        ineligible=excluded,episodes=rows,old_unanimous_comparison_replacement_votes=totals,
        previous_extra_native_break_cases=cases,maximum_original_teacher_replay_error=maximum_old,
        maximum_dual_SVD_score_difference=maximum_svd,
        secondary_replacement_minus_original_fusion=dict(mean_domain_macro_pp=float(np.mean(list(domain_delta.values()))),
            per_dataset_pp=domain_delta,descriptive_CI95_pp=np.quantile(boot,[.025,.975]).tolist()),
        resources=resources,confirmation=False,new_method_claim=False,goal_complete=False)
    write(run/'summary.json',summary);timer(0)
    print(__import__('json').dumps(dict(run=str(run.relative_to(ROOT)),totals=totals,cases=cases,
        secondary=summary['secondary_replacement_minus_original_fusion'],resources=resources),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
