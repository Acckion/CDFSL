"""Fixed-encoder, fixed-reference-family loss accounting; no neural fits."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'experiments/configs/reference_rule_variation.json'
POOLS = ['A', 'B', 'C']
ENCODERS = POOLS+['frozen']
COUNTS = ['individual_correct_counts', 'mean_correct', 'full25_correct',
          'mean_rescues_full25', 'mean_breaks_full25', 'all_heads_wrong',
          'all_heads_same_wrong', 'full25_recovers_all_heads_wrong']
LOSSES = ['individual_Brier', 'mean_Brier', 'reference_dispersion']


def read(p): return json.loads(Path(p).read_text())
def write(p, v): Path(p).write_text(json.dumps(v, indent=2, ensure_ascii=False)+'\n')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def unit(x):
    x = np.array(x, dtype=np.float64, copy=True)
    assert np.isfinite(x).all()
    return x/np.linalg.norm(x, axis=1, keepdims=True)
def softmax(x):
    z = np.exp(x-x.max(-1, keepdims=True)); return z/z.sum(-1, keepdims=True)
def cap(seconds):
    def fail(*_): raise TimeoutError('Registered CPU stage limit reached')
    signal.signal(signal.SIGALRM, fail); signal.setitimer(signal.ITIMER_REAL, seconds)


def ridge(x, ids, sigma):
    z = (x-x[ids].mean(0))/sigma
    s = z[ids]; y = np.eye(5)[(np.asarray(ids)%25)//5]-.2
    return z@s.T@np.linalg.solve(s@s.T+np.eye(len(ids)), y)+.2


def verify(m):
    for p, h in m['pinned'].items(): assert sha(p) == h, p


def banks(run, m, task):
    parent = ROOT/m['config']['parent_run']; pm = read(parent/'metadata.json')
    extras = ROOT/pm['config']['reference_feature_run']/task['reference_output']['path']
    with np.load(extras, allow_pickle=False) as f:
        initial_bc, adapted_bc = f['initial_F'][:50].copy(), f['trained_F'][:50].copy()
    with np.load(task['cached']['output'], allow_pickle=False) as f:
        frozen = unit(np.vstack([f['frozen_F'][:25], initial_bc, f['frozen_F'][25:]]))
        a = unit(np.vstack([f['adapted_F'][:25], adapted_bc, f['adapted_F'][25:]]))
    out = {'A':a, 'frozen':frozen}
    rows = {(r['task_id'], r['training_pool']):r for s in ['smoke', 'full'] for r in pm['stages'][s]['outputs']}
    for p in ['B','C']:
        with np.load(parent/rows[task['task_id'],p]['path'], allow_pickle=False) as f: out[p] = unit(f['F'])
    assert all(x.shape == (150,512) for x in out.values())
    sigma = float(np.sqrt(np.mean(np.sum((frozen[:75]-frozen[:75].mean(0))**2, axis=1))))
    return out, sigma


def cell_summary(scores, full25):
    p = softmax(scores); avg = p.mean(0); y = np.eye(5)[np.arange(75)//15]
    individual_loss = ((p-y)**2).sum(-1).mean(0)
    mean_loss = ((avg-y)**2).sum(-1)
    variation = ((p-avg)**2).sum(-1).mean(0)
    np.testing.assert_allclose(individual_loss, mean_loss+variation, atol=1e-12, rtol=0)
    ip = p.argmax(-1); mp = avg.argmax(-1); fp = full25.argmax(-1); labels = np.arange(75)//15
    ic = ip == labels; mc = mp == labels; fc = fp == labels
    same_wrong = np.all(ip == ip[0], axis=0)&~ic[0]
    return {'n':75, 'individual_correct_counts':ic.sum(1).tolist(),
            'mean_correct':int(mc.sum()), 'full25_correct':int(fc.sum()),
            'mean_rescues_full25':int((mc&~fc).sum()), 'mean_breaks_full25':int((~mc&fc).sum()),
            'all_heads_wrong':int((~ic.any(0)).sum()), 'all_heads_same_wrong':int(same_wrong.sum()),
            'full25_recovers_all_heads_wrong':int((fc&~ic.any(0)).sum()),
            'individual_Brier':float(individual_loss.mean()), 'mean_Brier':float(mean_loss.mean()),
            'reference_dispersion':float(variation.mean()),
            'identity_max_error':float(abs(individual_loss-mean_loss-variation).max())}


def aggregate(tables):
    out = {}
    for p in ENCODERS:
        out[p] = {}
        for r in POOLS:
            cells = [t[p][r] for t in tables]; n = sum(c['n'] for c in cells)
            val = {'n':n}
            for k in COUNTS:
                val[k] = np.sum([c[k] for c in cells], axis=0).tolist()
            for k in LOSSES: val[k] = sum(c[k]*c['n'] for c in cells)/n
            val['identity_max_error'] = max(c['identity_max_error'] for c in cells)
            val['mean_accuracy_pct'] = val['mean_correct']*100/n
            val['individual_mean_accuracy_pct'] = float(np.mean(val['individual_correct_counts'])*100/n)
            val['full25_accuracy_pct'] = val['full25_correct']*100/n
            out[p][r] = val
    def contrast(key, frozen=False):
        matrix = np.array([[out['frozen' if frozen else p][r][key] for r in POOLS] for p in POOLS])
        own = np.trace(matrix)/3; other = (matrix.sum()-np.trace(matrix))/6
        return {'own':float(own), 'independent':float(other), 'independent_minus_own':float(other-own)}
    keys = LOSSES+['mean_accuracy_pct','individual_mean_accuracy_pct','full25_accuracy_pct']
    contrasts = {k:contrast(k) for k in keys}; frozen = {k:contrast(k, True) for k in keys}
    assert all(abs(c['independent_minus_own']) < 1e-12 for c in frozen.values())
    np.testing.assert_allclose(contrasts['individual_Brier']['independent_minus_own'],
                               contrasts['mean_Brier']['independent_minus_own']+
                               contrasts['reference_dispersion']['independent_minus_own'], atol=1e-12, rtol=0)
    return {'cells':out,'role_contrasts':contrasts,'frozen_role_contrasts':frozen}


def prepare():
    start = time.monotonic(); cfg = read(CONFIG); cap(cfg['budget']['CPU_prepare_seconds'])
    parent = ROOT/cfg['parent_run']; pm = read(parent/'metadata.json')
    assert read(parent/'completion_record.json')['status'] == 'completed_audited'
    assert read(parent/'independent_audit.json')['status'] == 'passed'
    tasks = read(parent/'tasks.json'); results = read(parent/'results.json')
    assert len(tasks) == 8 and [t['task_id'] for t in tasks] == [e['task_id'] for e in results['episodes']]
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_reference_rule_variation')
    run.mkdir(); pinned = {}
    def pin(p, expected=None):
        p = Path(p).resolve(); h = sha(p)
        if expected is not None: assert h == expected, str(p)
        pinned[str(p)] = h
    for name in ['metadata.json','tasks.json','results.json','independent_audit.json','completion_record.json']:
        pin(parent/name)
    rows = {(r['task_id'],r['training_pool']):r for s in ['smoke','full'] for r in pm['stages'][s]['outputs']}
    for task, ep in zip(tasks, results['episodes']):
        assert len(task['all_image_keys']) == len(set(task['all_image_keys'])) == 150
        assert len(task['class_names']) == 5
        pin(task['cached']['output'], task['cached']['output_sha256'])
        pin(ROOT/pm['config']['reference_feature_run']/task['reference_output']['path'], task['reference_output']['sha256'])
        pin(parent/ep['path'],ep['sha256'])
        for p in ['B','C']: pin(parent/rows[task['task_id'],p]['path'],rows[task['task_id'],p]['sha256'])
    source = ['scripts/reference_rule_variation.py','experiments/configs/reference_rule_variation.json',
              'docs/EXPERIMENT_RULES.md','docs/literature/reference_rule_variation_20261021.json']
    for p in source:
        pin(ROOT/p); target=run/'source'/p; target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(ROOT/p,target)
    def command(args): return subprocess.run(args,cwd=ROOT,check=True,capture_output=True,text=True).stdout
    (run/'git.diff').write_text(command(['git','diff','--binary']))
    (run/'git-status.txt').write_text(command(['git','status','--porcelain']))
    (run/'pip-freeze.txt').write_text(command([sys.executable,'-m','pip','freeze']))
    write(run/'tasks.json',tasks); pin(run/'tasks.json')
    meta={'status':'prepared','config':cfg,'pinned':pinned,'stages':{},'failures':[],
          'git_commit':command(['git','rev-parse','HEAD']).strip(),'prepare_command':sys.argv,
          'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),
          'CPU_prepare_seconds':time.monotonic()-start,'GPU_seconds':0,'new_neural_fits':0,
          'parent_unchanged_source_provenance':pm['source_provenance'],
          'parent_imported_source_sha256':pm['imported_source_sha256']}
    write(run/'metadata.json',meta)
    print(json.dumps({'run':str(run.relative_to(ROOT)),'status':meta['status'],'CPU_prepare_seconds':meta['CPU_prepare_seconds']}))


def execute(run, stage):
    start = time.monotonic(); m = read(run/'metadata.json');cfg = m['config'];cap(cfg['budget']['CPU_'+stage+'_seconds']);verify(m)
    assert stage not in m['stages']
    if stage == 'analysis': assert m['stages']['smoke']['status'] == 'completed'
    m['stages'][stage]={'status':'running','command':sys.argv};write(run/'metadata.json',m)
    parent = ROOT/cfg['parent_run']; old = {e['task_id']:e for e in read(parent/'results.json')['episodes']}
    tasks = read(run/'tasks.json'); tasks = tasks[:1] if stage == 'smoke' else tasks
    episodes, records = [],[]
    try:
        for task in tasks:
            maps,sigma=banks(run,m,task);ep=old[task['task_id']]
            assert abs(sigma-ep['initial_pooled_support_RMS']) < 1e-12
            single,full,tables=[],[],{}
            with np.load(parent/ep['path'],allow_pickle=False) as prior:
                for p in ENCODERS:
                    single_row,full_row,tables[p]=[],[],{}
                    for gi,g in enumerate(POOLS):
                        ids=list(range(gi*25,(gi+1)*25));r25=ridge(maps[p],ids,sigma)
                        name='frozen_'+g if p=='frozen' else 'fixed_initial_'+p+'_'+g
                        np.testing.assert_allclose(r25,prior[name],atol=1e-12,rtol=0)
                        s=np.array([ridge(maps[p],[gi*25+c*5+l for c in range(5)],sigma)[75:] for l in range(5)])
                        tables[p][g]=cell_summary(s,r25[75:]);single_row.append(s);full_row.append(r25[75:])
                    single.append(single_row);full.append(full_row)
            single,full=np.asarray(single),np.asarray(full);agg=aggregate([tables])
            out=run/stage/(task['task_id']+'.npz');out.parent.mkdir(exist_ok=True)
            np.savez_compressed(out,singleton_scores=single,full25_scores=full)
            episodes.append({'task_id':task['task_id'],'dataset':task['dataset'],'episode_id':task['episode_id'],
                             'initialization_seed':task['initialization_seed'],'optimizer_seed':task['optimizer_seed'],
                             'path':str(out.relative_to(run)),'sha256':sha(out),'sigma_initial75':sigma,
                             'summary':agg})
            cp=softmax(single);avg=cp.mean(2);ip=cp.argmax(-1);ap=avg.argmax(-1);fp=full.argmax(-1)
            for qi in range(75):
                records.append({'task_id':task['task_id'],'dataset':task['dataset'],'query_position':qi,
                                'image_key':task['all_image_keys'][75+qi],'label':qi//15,
                                'predictions':{p:{g:{'individual':ip[pi,gi,:,qi].tolist(),
                                                   'mean':int(ap[pi,gi,qi]),'full25':int(fp[pi,gi,qi])}
                                                  for gi,g in enumerate(POOLS)} for pi,p in enumerate(ENCODERS)}})
        if stage=='analysis':
            result={'status':'completed_pending_independent_audit','run':str(run.relative_to(ROOT)),
                    'episodes':episodes,'summary':aggregate([e['summary']['cells'] for e in episodes]),
                    'by_dataset':{d:aggregate([e['summary']['cells'] for e in episodes if e['dataset']==d]) for d in cfg['datasets']},
                    'query_assignments':len(records),'unique_query_image_keys':len({r['image_key'] for r in records}),
                    'data_role':cfg['data_role'],'supervision_scope':cfg['supervision_scope'],'training_regime_limit':cfg['training_regime_limit']}
            write(run/'results.json',result)
            (run/'per_query.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        m['stages'][stage].update(status='completed',CPU_seconds=time.monotonic()-start,episodes=episodes)
        m['status']='smoke_passed' if stage=='smoke' else 'analysis_complete_pending_independent_audit'
        write(run/'metadata.json',m)
        event={'status':m['status'],'CPU_seconds':m['stages'][stage]['CPU_seconds']}
        if stage=='analysis': event['by_dataset']={d:r['role_contrasts'] for d,r in result['by_dataset'].items()}
        else: event['task']=tasks[0]['task_id']
        print(json.dumps(event))
    except Exception as e:
        m['stages'][stage].update(status='failed',CPU_seconds=time.monotonic()-start,error=repr(e));m['status']='failed'
        m['failures'].append({'stage':stage,'error':repr(e)});write(run/'metadata.json',m);raise


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','smoke','analysis']);p.add_argument('--run',type=Path)
    args=p.parse_args()
    if args.stage=='prepare': prepare()
    else:
        assert args.run is not None; execute(args.run.resolve(),args.stage)


if __name__=='__main__': main()
