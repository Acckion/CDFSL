"""Sampling-scale diagnostics for the already fixed teacher references."""
from datetime import datetime, timezone
import itertools
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from run_kd_readout_replication import ROOT, read, write, sha, timer
from teacher_reference_span import unit, hwm

CONFIG = ROOT/'experiments/configs/teacher_reference_sampling.json'
RUN_PATH = None


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a)*np.linalg.norm(b)))


def class_stats(x):
    mean=x.mean(0)
    loo=np.stack([np.delete(x,j,axis=0).mean(0) for j in range(5)])
    residual=x-mean
    scatter=float(np.sum(residual*residual))
    sample_trace=scatter/4
    fold_trace=float(np.sum((loo-mean)**2)/4)
    jackknife_trace=float(4/5*np.sum((loo-loo.mean(0))**2))
    pseudo=5*mean-4*loo
    errors=dict(pseudovalue=float(np.max(np.abs(pseudo-x))),
        fold_trace=abs(fold_trace-sample_trace/16),
        jackknife_trace=abs(jackknife_trace-sample_trace/5))
    assert max(errors.values())<3e-12,errors
    return mean,loo,sample_trace,fold_trace,jackknife_trace,errors


def auc(positive,negative):
    p=np.asarray(positive);n=np.asarray(negative)
    return float(((p[:,None]>n[None])+0.5*(p[:,None]==n[None])).mean())


def pooled(rows):
    result=dict(n=len(rows))
    for k in ['realized_shift2','naive_expected_shift2','corrected_expected_shift2','two_inventory_expected_shift2']:
        result[k]=float(sum(r[k] for r in rows))
    for k in ['naive','corrected','two_inventory']:
        result['observed_over_'+k]=result['realized_shift2']/result[k+'_expected_shift2']
    for k in ['within_fold_cosine','replacement_cosine','noise_fraction']:
        if k in rows[0]:
            a=np.array([r[k] for r in rows]);result[k]=dict(mean=float(a.mean()),median=float(np.median(a)),range=[float(a.min()),float(a.max())])
    return result


def main():
    global RUN_PATH
    begin=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_wall_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    pc=read(ROOT/cfg['parent_result']);parent=ROOT/pc['run']
    assert sha(parent/'summary.json')==pc['summary_sha256']
    pr=read(parent/'registration.json')['config'];features=ROOT/pr['feature_run'];source=ROOT/pr['source_run']
    refs=read(parent/'references_frozen_before_fitting.json')['references'];pins=read(parent/'final_input_hashes.json')
    assert pins=={p:sha(p) for p in pins}
    tasks={t['task_id']:t for t in read(source/'tasks.json')}
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_teacher_reference_sampling')
    run.mkdir();RUN_PATH=run;(run/'source').mkdir()
    for p in [Path(__file__),CONFIG,ROOT/cfg['literature'],ROOT/'docs/EXPERIMENT_RULES.md',ROOT/'AGENTS.md']:
        shutil.copy2(p,run/'source'/p.name)
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    registration=dict(status='registered_before_sampling_statistics',UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg,config_sha256=sha(CONFIG),source_sha256=sha(Path(__file__)),
        parent_summary_sha256=sha(parent/'summary.json'),parent_curated_sha256=sha(ROOT/cfg['parent_result']),
        literature_sha256=sha(ROOT/cfg['literature']),moment_curated_sha256=sha(ROOT/cfg['moment_result']),
        helper_sha256={str(p):sha(p) for p in [ROOT/'scripts/teacher_reference_span.py',ROOT/'scripts/run_kd_readout_replication.py']},
        command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        tracked_dirty_sha256=sha(run/'tracked_dirty.diff'),python=sys.version,numpy=np.__version__,
        threads={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        original_outcomes_exposed=True,query_labels_used_for_statistics=False)
    write(run/'registration.json',registration)
    cache={}
    def data(path):
        key=str(path)
        if key not in cache:
            assert sha(path)==pins[key]
            with np.load(path,allow_pickle=False) as z:cache[key]=unit(z['V'][:25])
        return cache[key]
    classes,pairs=[],[]
    for tid,ref in refs.items():
        old=data(features/'features'/(tid+'.npz')).reshape(5,5,-1)
        new=np.stack([data(Path(r['feature_path']))[r['row']] for r in ref['source_rows']]).reshape(5,5,-1)
        stats=[[class_stats(x) for x in inventory] for inventory in [old,new]]
        task=tasks[tid]
        for c in range(5):
            o,n=stats[0][c],stats[1][c]
            classes.append(dict(task_id=tid,dataset=task['dataset'],class_index=c,class_id=task['assignments']['class_ids'][c],
                realized_shift2=float(np.sum((o[0]-n[0])**2)),naive_expected_shift2=2*o[3],
                corrected_expected_shift2=2*o[4],two_inventory_expected_shift2=o[4]+n[4],
                errors={k:max(o[5][k],n[5][k]) for k in o[5]}))
        for a,b in itertools.combinations(range(5),2):
            oa,ob=stats[0][a],stats[0][b];na,nb=stats[1][a],stats[1][b]
            delta=oa[0]-ob[0];other=na[0]-nb[0]
            energy=float(delta@delta);noise=oa[4]+ob[4]
            paired=oa[1]-ob[1]
            pairs.append(dict(task_id=tid,dataset=task['dataset'],a=a,b=b,
                realized_shift2=float(np.sum((delta-other)**2)),naive_expected_shift2=2*(oa[3]+ob[3]),
                corrected_expected_shift2=2*noise,two_inventory_expected_shift2=noise+na[4]+nb[4],
                within_fold_cosine=float(np.mean([cosine(delta,d) for d in paired])),replacement_cosine=cosine(delta,other),
                noise_fraction=noise/energy,observed_contrast_energy=energy,estimated_signal_energy=energy-noise))
    assert len(classes)==75 and len(pairs)==150
    write(run/'support_statistics_frozen_before_outcome_join.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        class_statistics=classes,pair_statistics=pairs,query_features_used=False,query_labels_used=False))
    moments=read(ROOT/cfg['moment_result']);mr=ROOT/moments['run']
    assert sha(mr/'summary.json')==moments['summary_sha256']
    previous=read(mr/'summary.json')['pairs']
    lookup={(p['task_id'],p['a'],p['b']):p for p in pairs}
    joined=[]
    for e in previous:
        if e['group'] not in ['helpful','harmful']:
            continue
        a,b=sorted([e['native_class'],e['other_class']]);p=lookup[e['task_id'],a,b]
        joined.append(dict(task_id=e['task_id'],image_row=e['image_row'],a=a,b=b,group=e['group'],
            noise_fraction=p['noise_fraction'],naive_fold_noise_fraction=5/16*p['noise_fraction'],
            negative_teacher_absolute_pair_logodds=-abs(e['mean_probability_logodds'][0])))
    positive=[e for e in joined if e['group']=='harmful'];negative=[e for e in joined if e['group']=='helpful']
    assert len(positive)==14 and len(negative)==24
    risk_auc={k:auc([e[k] for e in positive],[e[k] for e in negative]) for k in
        ['noise_fraction','naive_fold_noise_fraction','negative_teacher_absolute_pair_logodds']}
    assert risk_auc['noise_fraction']==risk_auc['naive_fold_noise_fraction']
    pair_groups={}
    for e in joined:
        key=(e['task_id'],e['a'],e['b']);p=pair_groups.setdefault(key,dict(task_id=key[0],a=key[1],b=key[2],helpful=0,harmful=0))
        p[e['group']]+=1
    scope=dict(n_events=len(joined),n_harmful=len(positive),n_helpful=len(negative),
        risk_AUROC=risk_auc,unanimity_AUROC=.5,unique_class_pairs=len(pair_groups),
        mixed_pairs=[p for p in pair_groups.values() if p['helpful'] and p['harmful']],
        joined_events=joined,counts_by_pair=list(pair_groups.values()),
        claim='Descriptive reused outcomes only;no threshold,weight,correctness calibration or gate fitted.')
    write(run/'outcome_scope.json',scope)
    assert pins=={p:sha(p) for p in pins}
    resources=dict(CPU_wall_seconds=time.monotonic()-begin,peak_host_RSS_bytes=hwm(),GPU_seconds=0,new_fits=0,new_forwards=0,new_reference_families=0)
    assert resources['CPU_wall_seconds']<cfg['budget']['CPU_wall_seconds']
    assert resources['peak_host_RSS_bytes']<cfg['budget']['host_memory_MiB']*2**20
    summary=dict(status='completed_checked',registration_sha256=sha(run/'registration.json'),
        statistics_sha256=sha(run/'support_statistics_frozen_before_outcome_join.json'),outcome_scope_sha256=sha(run/'outcome_scope.json'),
        mean_identity_errors={k:max(c['errors'][k] for c in classes) for k in classes[0]['errors']},
        class_summary=pooled(classes),pair_summary=pooled(pairs),
        by_dataset={d:dict(classes=pooled([c for c in classes if c['dataset']==d]),pairs=pooled([p for p in pairs if p['dataset']==d])) for d in cfg['datasets']},
        unique_dataset_classes=len({(c['dataset'],c['class_id']) for c in classes}),
        outcome_scope={k:v for k,v in scope.items() if k not in ['joined_events','counts_by_pair']},resources=resources,
        limitations='No iid or coverage guarantee for the selected historical referencebank;traces do not characterize nonlinear classifier uncertainty or currentnative samplingcovariance.',
        new_method_claim=False,goal_complete=False)
    write(run/'summary.json',summary);timer(0)
    print(__import__('json').dumps(dict(run=str(run.relative_to(ROOT)),**summary),ensure_ascii=False),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        if RUN_PATH is not None:
            write(RUN_PATH/'failure.json',dict(status='technical_failure',type=type(error).__name__,message=str(error),peak_host_RSS_bytes=hwm()))
        timer(0)
        raise
