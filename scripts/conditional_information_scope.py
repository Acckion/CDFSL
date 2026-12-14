"""Privileged cache-only diagnosis; true labels define controls, never a method."""
import argparse
from datetime import datetime, timezone
import itertools
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from run_kd_readout_replication import ROOT, read, write, sha, timer

CONFIG = ROOT/'experiments/configs/conditional_information_scope.json'
PERMS = np.array(list(itertools.permutations(range(4))))
CONDITIONS = ['REAL', 'GT_PERM', 'GT_NATIVE_RANK']


def norm(x):
    x = np.asarray(x, float)
    x = x-x.mean(axis=-1, keepdims=True)
    return x/np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def probability(x):
    z = 4*(x-x.max(axis=-1, keepdims=True))
    p = np.exp(z)
    return p/p.sum(axis=-1, keepdims=True)


def policy(n, v, pair):
    mixed = n+v
    rows = np.arange(len(n))
    a, b = pair.T
    return mixed.argmax(-1), np.where(mixed[rows, b] > mixed[rows, a], b, a)


def variants(t, n, y, freeze=None):
    rows = np.arange(len(y))
    others = np.array([[j for j in range(5) if j != c] for c in y])
    tail = t[rows[:, None], others]
    tie = t[rows, y] == tail.max(1) if freeze is None else np.asarray(freeze, bool)
    values = []
    for permutation in PERMS:
        v = t.copy()
        v[rows[:, None], others] = tail[:, permutation]
        v[tie] = t[tie]
        values.append(v)
    rank = np.argsort(-n[rows[:, None], others], axis=1, kind='stable')
    destinations = np.take_along_axis(others, rank, 1)
    guided = t.copy()
    guided[rows[:, None], destinations] = -np.sort(-tail, axis=1)
    guided[tie] = t[tie]
    return np.array(values), guided, tie


def smoke():
    n = np.array([[0., 1., 0., -1., -2.]])
    t = np.array([[.5, -.3, .4, -.2, -.4]])
    y = np.array([0])
    values, guided, tie = variants(t, n, y)
    pair = np.argsort(-n, axis=1, kind='stable')[:, :2]
    reference = policy(norm(n), norm(t), pair)[0]
    predictions = [policy(norm(n), norm(v), pair)[0][0] for v in values]
    assert reference[0] == 0 and any(v != 0 for v in predictions)
    assert not tie.any() and len(PERMS) == len({tuple(p) for p in PERMS}) == 24
    for v in [*values, guided]:
        np.testing.assert_array_equal(np.sort(v, axis=1), np.sort(t, axis=1))
        np.testing.assert_allclose(probability(v)[:, 0], probability(t)[:, 0], atol=1e-15, rtol=0)
        assert (v.argmax(1) == y).all()
    tied = np.array([[.5, .5, .1, -.2, -.4]])
    values, guided, tie = variants(tied, n, y)
    assert tie.all() and np.all(values == tied) and np.all(guided == tied)
    # Label dependence is explicit: holding a different coordinate changes the intervention.
    different = variants(t, n, np.array([2]))[0]
    assert not np.array_equal(different, variants(t, n, y)[0])
    return dict(status='passed', full24_enumeration=True, scalar_quality_preserved=True,
                fusion_can_change=True, trueclass_tie_identity=True, privileged_label_dependence_explicit=True)


def verify(run, m):
    for p, h in m['source_hashes'].items():
        assert sha(ROOT/p) == sha(run/'source'/p) == h
    for p, h in m['parent_hashes'].items():
        assert sha(p) == h
    for p, h in m['artifacts'].items():
        assert sha(run/p) == h
    for p, h in m['imported_source_sha256'].items():
        assert sha(ROOT/'clip_baseline'/p) == h


def prepare():
    started = time.monotonic()
    cfg = read(CONFIG)
    timer(cfg['budget']['CPU_prepare_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    parent = ROOT/cfg['parent']
    pm = read(parent/'metadata.json')
    assert pm['status'] == 'completed_audited' and read(parent/'audit.json')['status'] == 'passed'
    assert sha(parent/'audit.json') == pm['audit_sha256']
    baseline_metadata = ROOT/pm['config']['source_run']/'metadata.json'
    baseline_provenance = read(baseline_metadata)
    assert baseline_provenance['status'] == 'completed_audited'
    for p,h in baseline_provenance['imported_source_sha256'].items():
        assert sha(ROOT/'clip_baseline'/p) == h
    tasks = read(parent/'tasks.json')
    assert len(tasks) == 72 and {t['dataset'] for t in tasks} == set(cfg['datasets'])
    for d in cfg['datasets']:
        assert sorted(t['episode_id'] for t in tasks if t['dataset'] == d) == cfg['episode_ids']
    parents = [parent/p for p in ['metadata.json', 'audit.json', 'tasks.json', 'episodes.json']]+[baseline_metadata]
    inputs = []
    for t in tasks:
        score = parent/'scores'/(t['task_id']+'.npz')
        native = Path(t['cached']['output'])
        assert sha(score) == pm['artifacts'][str(score.relative_to(parent))]
        assert sha(native) == t['cached']['output_sha256']
        with np.load(score) as z:
            assert z['folds4'].shape == (5,100,5) and np.isfinite(z['folds4']).all()
        with np.load(native) as z:
            assert z['native_logits'].shape == (100,5) and np.isfinite(z['native_logits']).all()
        for k in ['support','query']:
            assert len(t['assignments'][k]) == 5
        inputs.append(dict(task_id=t['task_id'], teacher=str(score), native=str(native)))
        parents += [score, native]
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_conditional_information_scope')
    run.mkdir()
    sources = ['scripts/conditional_information_scope.py','scripts/audit_conditional_information_scope.py',
               'scripts/run_kd_readout_replication.py',str(CONFIG.relative_to(ROOT)),
               'docs/EXPERIMENT_RULES.md','docs/literature/conditional_information_scope_20261021.json']
    for p in sources:
        target = run/'source'/p
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/p, target)
    for p, value in [('tasks.json',tasks),('inputs.json',inputs),('smoke.json',smoke())]:
        write(run/p, value)
    for name, command in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),
                          ('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    m = dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in sources},
             parent_hashes={str(p):sha(p) for p in parents},artifacts={p:sha(run/p) for p in ['tasks.json','inputs.json','smoke.json']},
             git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,
             environment={k:os.environ[k] for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
             weights_sha256=pm['weights_sha256'],teacher_revision=pm['teacher_revision'],
             teacher_model_manifest_sha256=pm['teacher_model_manifest_sha256'],
             imported_source_sha256=baseline_provenance['imported_source_sha256'],source_provenance=pm['source_provenance'],
             CPU_prepare_seconds=time.monotonic()-started,GPU_seconds=0,command=[sys.executable,*sys.argv],failures=[])
    write(run/'metadata.json',m)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(run=str(run.relative_to(ROOT)),status=m['status'],CPU_prepare_seconds=m['CPU_prepare_seconds']),flush=True)


def summarize(episodes, cfg):
    datasets = cfg['datasets']
    keys = list(episodes[0]['correct120'])
    arrays = {k:np.array([[e['correct120'][k] for e in episodes if e['dataset']==d] for d in datasets],float)*100/(75*120) for k in keys}
    draws = np.random.default_rng(cfg['statistics']['seed']).integers(18,size=(8000,4,18))
    def stats(v):
        boot = np.array([np.mean(v[np.arange(4)[:,None],sample]) for sample in draws])
        return dict(mean_pp=float(v.mean()),descriptive_CI95_pp=np.quantile(boot,[.025,.975]).tolist(),
                    by_dataset_pp={d:float(v[i].mean()) for i,d in enumerate(datasets)})
    comparisons = {f'REAL_{p}_minus_{c}_{p}':stats(arrays[f'REAL_{p}']-arrays[f'{c}_{p}'])
                   for p in ['fusion','pair'] for c in ['GT_PERM','GT_NATIVE_RANK']}
    primary = {k:comparisons[k] for k in cfg['primary']}
    gate = all(v['mean_pp'] >= .5 and v['descriptive_CI95_pp'][0] > 0 and
               sum(x>0 for x in v['by_dataset_pp'].values()) >= 2 for v in primary.values())
    nested = {d:{k:float(np.mean([e['correct120'][k] for e in episodes if e['dataset']==d and
                     e['episode_id'] in cfg['nested_descriptive_episode_ids']])*100/(75*120)) for k in keys} for d in datasets}
    return dict(accuracy={k:stats(v) for k,v in arrays.items()},comparisons=comparisons,primary=primary,
                conditional_component_opportunity_gate=gate,
                practical_premise_weakened_by_upper_below_half_pp={k:v['descriptive_CI95_pp'][1]<.5 for k,v in primary.items()},
                nested8_descriptive_by_dataset_pp=nested)


def analyze(run):
    started = time.monotonic()
    m = read(run/'metadata.json');cfg=m['config']
    timer(cfg['budget']['CPU_analysis_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and m['status'] == 'registered'
    verify(run,m)
    previous = {e['task_id']:e for e in read(ROOT/cfg['parent']/'episodes.json')}
    inputs = {e['task_id']:e for e in read(run/'inputs.json')}
    (run/'outputs').mkdir()
    y = np.arange(75)//15;rows=np.arange(75)
    maxima = {k:0. for k in ['GT_probability','entropy','Brier','renormalized_scores']}
    episodes=[];outputs=[]
    for task in read(run/'tasks.json'):
        tid=task['task_id'];item=inputs[tid]
        with np.load(item['native']) as z:n=z['native_logits'][25:].astype(float)
        with np.load(item['teacher']) as z:teachers=z['folds4'][:,25:].astype(float)
        nn=norm(n);pair=np.argsort(-n,axis=1,kind='stable')[:,:2]
        predictions={};correct120={k:0 for k in ['native','teacher','REAL_fusion','REAL_pair','GT_PERM_fusion','GT_PERM_pair','GT_NATIVE_RANK_fusion','GT_NATIVE_RANK_pair']}
        correct120['native']=int((n.argmax(1)==y).sum())*120
        cohorts={str(g):dict(n120=0,REAL_fusion=0,GT_PERM_fusion=0,GT_NATIVE_RANK_fusion=0) for g in range(4)}
        tie_count=0
        for f,t in enumerate(teachers):
            vv,guided,tie=variants(t,n,y);tie_count+=int(tie.sum())
            vn,gn,_=variants(norm(t),n,y,freeze=tie)
            maxerror=max(float(np.max(abs(norm(vv)-vn))),float(np.max(abs(norm(guided)-gn))))
            maxima['renormalized_scores']=max(maxima['renormalized_scores'],maxerror)
            assert maxerror<3e-12
            p=probability(t);target_correct=t.argmax(1)==y
            reference_brier=((p-np.eye(5)[y])**2).sum(1)
            reference_entropy=-(p*np.log(p)).sum(1)
            for v in [*vv,guided]:
                np.testing.assert_array_equal(np.sort(v,axis=1),np.sort(t,axis=1))
                np.testing.assert_array_equal(v[rows,y],t[rows,y])
                np.testing.assert_array_equal(v.argmax(1)==y,target_correct)
                pp=probability(v)
                maxima['GT_probability']=max(maxima['GT_probability'],float(np.max(abs(pp[rows,y]-p[rows,y]))))
                maxima['entropy']=max(maxima['entropy'],float(np.max(abs(-(pp*np.log(pp)).sum(1)-reference_entropy))))
                maxima['Brier']=max(maxima['Brier'],float(np.max(abs(((pp-np.eye(5)[y])**2).sum(1)-reference_brier))))
            full,paired=policy(nn,norm(t),pair)
            assert int(target_correct.sum())==previous[tid]['per_fold_correct'][f]['teacher']
            assert int((full==y).sum())==previous[tid]['per_fold_correct'][f]['fusion']
            correct120['teacher']+=int(target_correct.sum())*24
            predictions[f'{f}_REAL_fusion']=full;predictions[f'{f}_REAL_pair']=paired
            predictions[f'{f}_GT_NATIVE_RANK_fusion'],predictions[f'{f}_GT_NATIVE_RANK_pair']=policy(nn,gn,pair)
            pf=[];pr=[]
            for j,v in enumerate(vn):
                a,b=policy(nn,v,pair);pf.append(a);pr.append(b)
                a_raw,b_raw=policy(nn,norm(vv[j]),pair)
                np.testing.assert_array_equal(a,a_raw);np.testing.assert_array_equal(b,b_raw)
            predictions[f'{f}_GT_PERM_fusion']=np.array(pf);predictions[f'{f}_GT_PERM_pair']=np.array(pr)
            for c in CONDITIONS:
                for pol in ['fusion','pair']:
                    pred=predictions[f'{f}_{c}_{pol}']
                    correct120[f'{c}_{pol}']+=int((pred==y).sum())*(1 if c=='GT_PERM' else 24)
            group=2*(n.argmax(1)==y)+target_correct
            for g in range(4):
                selected=group==g;cohorts[str(g)]['n120']+=int(selected.sum())*24
                for c in CONDITIONS:
                    pred=predictions[f'{f}_{c}_fusion']
                    cohorts[str(g)][f'{c}_fusion']+=int(((pred==y)&selected).sum())*(1 if c=='GT_PERM' else 24)
        for c in CONDITIONS:assert sum(cohorts[str(g)][f'{c}_fusion'] for g in range(4))==correct120[f'{c}_fusion']
        assert cohorts['3']['REAL_fusion']==cohorts['3']['GT_PERM_fusion']==cohorts['3']['GT_NATIVE_RANK_fusion']==cohorts['3']['n120']
        path=run/'outputs'/(tid+'.npz');np.savez_compressed(path,**predictions)
        outputs.append(dict(task_id=tid,path=str(path.relative_to(run)),sha256=sha(path)))
        episodes.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],correct120=correct120,
                             frozen_trueclass_boundary_ties=tie_count,cohort_counts120=cohorts))
    assert max(maxima.values())<3e-12
    summary=dict(status='completed_pending_audit',**summarize(episodes,cfg),episodes=episodes,invariant_max_errors=maxima,
                 trueclass_boundary_ties=sum(e['frozen_trueclass_boundary_ties'] for e in episodes),
                 counterfactual_definition_uses_query_labels=True,new_method_claim=False,data_role=cfg['data_role'])
    write(run/'summary.json',summary);write(run/'outputs.json',outputs)
    m.update(status='completed_pending_audit',CPU_analysis_seconds=time.monotonic()-started,analysis_command=[sys.executable,*sys.argv],
             summary_sha256=sha(run/'summary.json'),outputs_sha256=sha(run/'outputs.json'))
    m['peak_CPU_RSS_GiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
    assert m['peak_CPU_RSS_GiB']<=cfg['budget']['memory_GiB']
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(status=m['status'],primary=summary['primary'],gate=summary['conditional_component_opportunity_gate'],
               invariant_max_errors=maxima,CPU_analysis_seconds=m['CPU_analysis_seconds']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',type=Path)
    args=parser.parse_args()
    if args.prepare:prepare()
    else:
        try:analyze(args.run.resolve())
        except Exception as error:
            path=args.run.resolve()/'metadata.json'
            m=read(path);m['status']='analysis_failed'
            m['failures'].append(dict(type=type(error).__name__,message=str(error)))
            write(path,m)
            raise
