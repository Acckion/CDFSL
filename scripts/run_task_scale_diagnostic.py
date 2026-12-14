"""Bounded CPU diagnostic; all normalization settings fixed before evaluating queries."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from task_scale import fixed_kernels, ridge_kernel

ROOT = Path(__file__).resolve().parents[1]
def read(p): return json.loads(Path(p).read_text())
def write(p, x): Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')
def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def prepare():
    started = time.monotonic(); cfg = read(ROOT / 'experiments/configs/task_scale_diagnostic.json')
    source = ROOT / cfg['source_run']; old = read(source / 'metadata.json')
    assert read(source / 'audit.json')['status'] == 'passed'
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_task_scale_diagnostic')
    run.mkdir(exist_ok=False)
    hashes = {}
    for name in ['scripts/task_scale.py', 'scripts/run_task_scale_diagnostic.py', 'experiments/configs/task_scale_diagnostic.json']:
        hashes[name] = sha(ROOT / name); shutil.copy2(ROOT / name, run / Path(name).name)
    for name in ['tasks.json', 'full_conditions.jsonl']:
        shutil.copy2(source / name, run / name)
    for name, cmd in [('git-status.txt', ['git','status','--short']), ('git.diff', ['git','diff','--no-ext-diff']), ('pip-freeze.txt', [sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run / name).write_bytes(subprocess.check_output(cmd, cwd=ROOT, timeout=30))
    meta = {'status':'frozen', 'config':cfg, 'source_hashes':hashes,
            'source_metadata_sha256':sha(source/'metadata.json'), 'source_provenance':old['sources'],
            'imported_source_sha256':old['imported_source_sha256'], 'CLIP_weights_sha256':old['config']['weights_sha256'],
            'source_conditions_sha256':sha(run/'full_conditions.jsonl'), 'tasks_sha256':sha(run/'tasks.json'),
            'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'python':sys.version,'numpy':np.__version__, 'command':[sys.executable,*sys.argv],
            'CPU_prepare_seconds':time.monotonic()-started, 'GPU_seconds':0, 'new_network_fits':0}
    write(run/'metadata.json',meta); print(str(run),flush=True)


def run_study(run):
    started=time.monotonic(); meta=read(run/'metadata.json');cfg=meta['config']; assert meta['status']=='frozen'
    def timeout(*_): raise TimeoutError('Fixed CPU execution budget')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,240)
    rows=[json.loads(l) for l in (run/'full_conditions.jsonl').read_text().splitlines()]
    tasks={t['task_id']:t for t in read(run/'tasks.json')};assert len(rows)==80
    for name,h in meta['source_hashes'].items(): assert sha(ROOT/name)==h
    labels=np.repeat(np.arange(5),5);query_y=np.repeat(np.arange(5),15)
    (run/'scores').mkdir(exist_ok=False); episodes=[]
    try:
        with (run/'episodes.jsonl').open('x') as stream:
            for i,row in enumerate(rows):
                assert sha(row['output'])==row['output_sha256']
                task=tasks[row['task_id']]
                with np.load(row['output']) as f:
                    a=f[cfg['adapted_branch']].astype(float)
                    bank=np.concatenate([f[k].astype(float) for k in cfg['frozen_bank']],1)/np.sqrt(5)
                    frozen_f=f['frozen_F'].astype(float);native=f['native_logits']
                assert a.shape==(100,512) and bank.shape==(100,8192)
                kernels,scale=fixed_kernels(a,bank,frozen_f,cfg['negative_control_seeds'],i)
                scores={name:ridge_kernel(k,labels) for name,k in kernels.items()};scores['joint']=native
                np.testing.assert_allclose(scores['duplicate'],scores['adapted_scaled'],atol=1e-12,rtol=0)
                for name in ['adapted_scaled','frozen_scaled','fusion_global_scaled','primary']:
                    np.testing.assert_allclose(np.trace(kernels[name][:25])/25,1,atol=1e-12,rtol=0)
                metrics={k:float(100*np.mean(v[25:].argmax(1)==query_y)) for k,v in scores.items()}
                for kind in ['shuffle','noise']:
                    metrics[kind+'_mean']=float(np.mean([metrics[f'{kind}_{seed}'] for seed in cfg['negative_control_seeds']]))
                out=run/'scores'/(row['task_id']+'.npz');np.savez_compressed(out,**scores)
                e={'task_id':row['task_id'],'dataset':task['dataset'],'episode_id':task['episode_id'],
                   'source_output_sha256':row['output_sha256'],'scores_sha256':sha(out),'scale':scale,'accuracy':metrics}
                episodes.append(e);stream.write(json.dumps(e)+'\n');stream.flush()
        meta['CPU_execution_seconds']=time.monotonic()-started;meta['status']='executed';meta['execution_command']=[sys.executable,*sys.argv];write(run/'metadata.json',meta)
        summarize(run,episodes)
    except BaseException as e:
        meta['status']='failed';meta['failure']={'type':type(e).__name__,'message':str(e)};meta['CPU_execution_seconds']=time.monotonic()-started;write(run/'metadata.json',meta);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def summarize(run, episodes):
    started=time.monotonic();meta=read(run/'metadata.json');cfg=meta['config'];rng=np.random.default_rng(2090)
    groups={};draws={}
    for d in cfg['datasets']:
        ids=np.array([i for i,e in enumerate(episodes) if e['dataset']==d]);assert len(ids)==20
        groups[d]=ids;draws[d]=rng.choice(ids,(4000,20),replace=True)
    groups['macro']=np.arange(80);draws['macro']=np.hstack(list(draws.values()))
    def stat(x):
        x=np.asarray(x);return {d:{'mean':float(x[ids].mean()),'paired95':np.quantile(x[draws[d]].mean(1),[.025,.975]).tolist()} for d,ids in groups.items()}
    stats={k:stat([e['accuracy'][k] for e in episodes]) for k in episodes[0]['accuracy']}
    controls=['joint',*cfg['strong_controls']]
    comp={k:stat([e['accuracy']['primary']-e['accuracy'][k] for e in episodes]) for k in controls}
    gates={}
    for k in controls:
        v=comp[k]['macro'];threshold=1 if k=='joint' else .5
        gates['beats_'+k]=v['mean']>=threshold and v['paired95'][0]>0
    gates['positive_domains']=sum(comp['joint'][d]['mean']>0 for d in cfg['datasets'])>=2
    gates['worst_domain']=min(comp['joint'][d]['mean'] for d in cfg['datasets'])>=-1
    result={'status':'summarized','run':str(run),'config':cfg,'episodes':episodes,'statistics':stats,'comparisons':comp,
            'gate_components':{k:bool(v) for k,v in gates.items()},'continue_gate_met':bool(all(gates.values())),
            'CPU_summary_seconds':time.monotonic()-started,'query_label_tuning':False,'target_unlabeled_adaptation':False}
    write(run/'results.json',result)
    names=['joint','adapted_raw','adapted_scaled','frozen_raw','frozen_scaled','fusion_raw','fusion_global_scaled','primary','shuffle_mean','noise_mean','secondary_global_only']
    table=['| 数据集 | '+' | '.join(names)+' |','|---|'+'---:|'*len(names)]
    for d in [*cfg['datasets'],'macro']:table.append('| '+d+' | '+' | '.join(f"{stats[k][d]['mean']:.2f}" for k in names)+' |')
    (run/'table.md').write_text('\n'.join(table)+'\n')
    print(json.dumps({'gate':result['continue_gate_met'],'gate_components':gates,'comparisons':comp,'CPU_execution_seconds':meta['CPU_execution_seconds']},ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    if a.prepare:prepare()
    else:run_study(a.run.resolve())
