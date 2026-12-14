"""Register and execute the fixed cached readout-factor diagnosis."""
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
from readout_factorial import evaluate,smoke,summarize

ROOT=Path(__file__).resolve().parents[1];CONFIG=ROOT/'experiments/configs/readout_factorial.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,value):Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def limit(seconds):
    def timeout(*_):raise TimeoutError(f'RegisteredCPUcap{seconds}s')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)


def prepare():
    start=time.monotonic();cfg=read(CONFIG);limit(cfg['budget']['CPU_prepare_max_seconds'])
    source=ROOT/cfg['source_run'];interaction=ROOT/cfg['interaction_run'];parent=read(source/'metadata.json')
    assert parent['status']=='completed_audited' and read(source/'audit.json')['status']=='passed'
    assert read(interaction/'metadata.json')['status']=='completed_audited' and read(interaction/'audit.json')['status']=='passed'
    tasks=read(source/'tasks.json');itasks=read(interaction/'tasks.json');assert tasks==itasks and len(tasks)==80
    for task in tasks:assert sha(task['cached']['output'])==task['cached']['output_sha256']
    for record in read(source/'feature_records.json'):assert sha(source/'features'/f"{record['task_id']}.npz")==record['sha256']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_readout_factorial');run.mkdir();hashes={}
    paths=['scripts/readout_factorial.py','scripts/run_readout_factorial.py','scripts/audit_readout_factorial.py',
           'scripts/crossview_interaction.py','scripts/multiimage_support.py',str(CONFIG.relative_to(ROOT)),
           'docs/literature/readout_factorial_20261019.json','docs/EXPERIMENT_RULES.md']
    for path in paths:hashes[path]=sha(ROOT/path);shutil.copy2(ROOT/path,run/Path(path).name)
    parents=[source/p for p in ['metadata.json','audit.json','tasks.json','images.json','summary.json','feature_records.json']]
    parents += [source/d/f"{t['task_id']}.npz" for t in tasks for d in ['features','scores']]
    parents += [interaction/p for p in ['metadata.json','audit.json','tasks.json','records.json','summary.json']]
    parents += [interaction/'outputs'/f"{t['task_id']}.npz" for t in tasks]
    write(run/'tasks.json',tasks)
    for name,args in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),
                      ('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(args,cwd=ROOT))
    m=dict(status='registered',config=cfg,source_hashes=hashes,parent_hashes={str(p.relative_to(ROOT)):sha(p) for p in parents},
           tasks_sha256=sha(run/'tasks.json'),source_provenance=parent['source_provenance'],
           imported_source_sha256=parent['imported_source_sha256'],model_manifest_sha256=parent['model_manifest_sha256'],
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,
           CPU_prepare_seconds=time.monotonic()-start,prepare_command=[sys.executable,*sys.argv],stages={},failures=[],GPU_seconds=0,new_neural_fits=0)
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)


def load_task(source,task):
    assert sha(task['cached']['output'])==task['cached']['output_sha256']
    with np.load(task['cached']['output']) as z:a=z['adapted_F'].copy();f0=z['frozen_F'].copy();native=z['native_logits'].copy()
    with np.load(source/'features'/f"{task['task_id']}.npz") as z:v=z['V'].copy()
    return a,f0,v,native


def execute(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='registered'
    limit(cfg['budget']['CPU_diagnosis_max_seconds']);stage=dict(status='running',command=[sys.executable,*sys.argv]);m['stages']['diagnosis']=stage;write(run/'metadata.json',m)
    try:
        for path,h in m['source_hashes'].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
        for path,h in m['parent_hashes'].items():assert sha(ROOT/path)==h
        tasks=read(run/'tasks.json');source=ROOT/cfg['source_run'];interaction=ROOT/cfg['interaction_run'];technical=smoke();technical['real_feature_checks']=[]
        for ti in [0,20,40,60]:
            task=tasks[ti];scores,_,_=evaluate(*load_task(source,task))
            with np.load(source/'scores'/f"{task['task_id']}.npz") as old:err=float(np.max(abs(scores['native_V1'][25:]-old['J_V_ridge'])))
            assert err<=1e-9;technical['real_feature_checks'].append(dict(task_id=task['task_id'],native_V1_max_error=err))
        write(run/'smoke.json',technical);(run/'outputs').mkdir();rows=[];records=[];truth=np.repeat(np.arange(5),15);maximum=0.
        for task in tasks:
            tid=task['task_id'];scores,parts,geometry=evaluate(*load_task(source,task))
            with np.load(source/'scores'/f'{tid}.npz') as old,np.load(interaction/'outputs'/f'{tid}.npz') as prior:
                for current,reference in [(scores['native_V1'][25:],old['J_V_ridge']),
                                          (scores['V_ridge1'][25:],old['V_ridge']),
                                          (scores['A_joint1_raw'][25:],prior['ADD'])]:
                    error=float(np.max(abs(current-reference)));maximum=max(maximum,error);assert error<=1e-9
                np.testing.assert_array_equal(scores['native'][25:],old['native'])
            predictions={key:value[25:].argmax(1) for key,value in scores.items()};counts={key:int(sum(value==truth)) for key,value in predictions.items()}
            arrays=dict(scores)
            for bank,part in parts.items():
                for key,value in part.items():
                    if isinstance(value,np.ndarray):arrays[bank+'_component_'+key]=value
            path=run/'outputs'/f'{tid}.npz';np.savez_compressed(path,**arrays);records.append(dict(task_id=tid,output=str(path.relative_to(run)),sha256=sha(path)))
            rows.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],correct_counts=counts,geometry=geometry,
                             predictions={key:value.tolist() for key,value in predictions.items()}))
        summary=summarize(rows,cfg);summary.update(status='pending_independent_audit',config=cfg,run=str(run.relative_to(ROOT)),episodes=rows,
                                                 archived_prediction_max_error=maximum,GPU_seconds=0,new_neural_fits=0)
        write(run/'records.json',records);write(run/'summary.json',summary);stage.update(status='completed',elapsed_seconds=time.monotonic()-start);m['status']='completed_pending_audit';write(run/'metadata.json',m)
        print(json.dumps(dict(accuracy={k:v['mean_pp'] for k,v in summary['accuracy'].items()},contrasts=summary['contrasts'],
                              mechanism_passed=summary['mechanism_passed'],utility_passed=summary['utility_passed'],continue_gate_met=summary['continue_gate_met'],CPU_seconds=stage['elapsed_seconds'])),flush=True)
    except BaseException as error:
        stage.update(status='failed',elapsed_seconds=time.monotonic()-start);m['status']='technical_failure';m['failures'].append(dict(type=type(error).__name__,message=str(error)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',type=Path)
    args=parser.parse_args();prepare() if args.prepare else execute(args.run.resolve())
