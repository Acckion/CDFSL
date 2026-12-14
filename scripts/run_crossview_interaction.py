"""Register and execute the bounded cached cross-view information test."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from multiimage_support import sha
from crossview_interaction import evaluate,smoke,summarize

ROOT=Path(__file__).resolve().parents[1];CONFIG=ROOT/'experiments/configs/crossview_interaction.json'
def read(path):return json.loads(Path(path).read_text())
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def limit(seconds):
    def timeout(*_):raise TimeoutError(f'Registered CPU cap {seconds}s')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)


def prepare():
    start=time.monotonic();cfg=read(CONFIG);limit(cfg['budget']['CPU_prepare_max_seconds'])
    source=ROOT/cfg['source_run'];parent=read(source/'metadata.json')
    assert parent['status']=='completed_audited' and read(source/'audit.json')['status']=='passed'
    tasks=read(source/'tasks.json');assert len(tasks)==80
    for task in tasks:assert sha(task['cached']['output'])==task['cached']['output_sha256']
    for record in read(source/'feature_records.json'):
        assert sha(source/'features'/f"{record['task_id']}.npz")==record['sha256']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_crossview_interaction');run.mkdir();sources={}
    paths=['scripts/crossview_interaction.py','scripts/run_crossview_interaction.py','scripts/audit_crossview_interaction.py',
           'scripts/multiimage_support.py',str(CONFIG.relative_to(ROOT)),'docs/literature/crossview_interaction_20261019.json','docs/EXPERIMENT_RULES.md']
    for path in paths:sources[path]=sha(ROOT/path);shutil.copy2(ROOT/path,run/Path(path).name)
    parents=['metadata.json','audit.json','tasks.json','images.json','summary.json','feature_records.json']
    parents += [f"features/{t['task_id']}.npz" for t in tasks]+[f"scores/{t['task_id']}.npz" for t in tasks]
    write(run/'tasks.json',tasks)
    for name,command in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),
                         ('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(command,cwd=ROOT))
    meta=dict(status='registered',config=cfg,source_hashes=sources,parent_hashes={p:sha(source/p) for p in parents},
              tasks_sha256=sha(run/'tasks.json'),source_provenance=parent['source_provenance'],
              imported_source_sha256=parent['imported_source_sha256'],model_manifest_sha256=parent['model_manifest_sha256'],
              git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              python=sys.version,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-start,
              prepare_command=[sys.executable,*sys.argv],stages={},failures=[],GPU_seconds=0,new_neural_fits=0)
    write(run/'metadata.json',meta);signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)


def inputs(source,task):
    assert sha(task['cached']['output'])==task['cached']['output_sha256']
    with np.load(task['cached']['output']) as z:a=z['adapted_F'].copy()
    with np.load(source/'features'/f"{task['task_id']}.npz") as z:v=z['V'].copy()
    with np.load(source/'scores'/f"{task['task_id']}.npz") as z:
        old={key:z[key].copy() for key in ['native','J_V_ridge','V_ridge']}
    return a,v,old


def execute(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='registered'
    limit(cfg['budget']['CPU_diagnosis_max_seconds']);stage=dict(status='running',command=[sys.executable,*sys.argv]);m['stages']['diagnosis']=stage;write(run/'metadata.json',m)
    try:
        source=ROOT/cfg['source_run']
        for path,h in m['source_hashes'].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
        for path,h in m['parent_hashes'].items():assert sha(source/path)==h
        tasks=read(run/'tasks.json');technical=smoke();technical['real_feature_checks']=[]
        for ti in [0,20,40,60]:
            a,v,old=inputs(source,tasks[ti]);scores,_,_=evaluate(a,v,ti,cfg)
            error=float(np.max(abs(scores['V_only'][25:]-old['V_ridge'])));assert error<=1e-9
            technical['real_feature_checks'].append(dict(task_id=tasks[ti]['task_id'],parent_V_ridge_max_error=error))
        write(run/'smoke.json',technical);rows=[];records=[];(run/'outputs').mkdir();truth=np.repeat(np.arange(5),15)
        for ti,task in enumerate(tasks):
            a,v,old=inputs(source,task);all_scores,blocks,permutations=evaluate(a,v,ti,cfg)
            scores={key:value[25:] for key,value in all_scores.items()};scores.update(native=old['native'],J_V_ridge=old['J_V_ridge'])
            np.testing.assert_allclose(scores['V_only'],old['V_ridge'],atol=1e-9,rtol=0)
            predictions={key:value.argmax(1) for key,value in scores.items()};counts={key:int(sum(value==truth)) for key,value in predictions.items()}
            for model in ['ADD','CROSS']:counts['shuffle_'+model+'_mean']=sum(counts[f'shuffle_{seed}_{model}'] for seed in cfg['pairing_control']['seeds'])/5
            path=run/'outputs'/f"{task['task_id']}.npz"
            arrays={**scores,**{'block_'+key:value for key,value in blocks.items()}}
            np.savez_compressed(path,**arrays);records.append(dict(task_id=task['task_id'],output=str(path.relative_to(run)),sha256=sha(path),support_permutations=permutations))
            rows.append(dict(task_id=task['task_id'],dataset=task['dataset'],episode_id=task['episode_id'],correct_counts=counts,
                             predictions={key:value.tolist() for key,value in predictions.items()}))
        summary=summarize(rows,cfg);summary.update(status='pending_independent_audit',config=cfg,run=str(run.relative_to(ROOT)),episodes=rows,GPU_seconds=0,new_neural_fits=0)
        write(run/'records.json',records);write(run/'summary.json',summary);stage.update(status='completed',elapsed_seconds=time.monotonic()-start);m['status']='completed_pending_audit';write(run/'metadata.json',m)
        print(json.dumps(dict(accuracy={k:v for k,v in summary['accuracy'].items() if not k.startswith('shuffle_')},comparisons=summary['comparisons'],pairing_difference_of_differences=summary['pairing_difference_of_differences'],continue_gate_met=summary['continue_gate_met'],CPU_seconds=stage['elapsed_seconds'])),flush=True)
    except BaseException as error:
        stage.update(status='failed',elapsed_seconds=time.monotonic()-start);m['status']='technical_failure';m['failures'].append(dict(type=type(error).__name__,message=str(error)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',type=Path)
    args=parser.parse_args();prepare() if args.prepare else execute(args.run.resolve())
