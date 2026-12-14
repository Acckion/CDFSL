"""Register and execute the bounded80task covariance-only scope intervention."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from multiimage_support import sha
from conditional_covariance_scope import evaluate,outcomes,summarize

ROOT=Path(__file__).resolve().parents[1];CONFIG=ROOT/'experiments/configs/conditional_covariance_scope.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def limit(seconds):
    def timeout(*_):raise TimeoutError(f'Fixed CPU cap{seconds}s')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)

def prepare():
    start=time.monotonic();cfg=read(CONFIG);limit(cfg['budget']['CPU_prepare_max_seconds']);source=ROOT/cfg['source_run'];old=read(source/'metadata.json');assert old['status']=='completed_audited' and read(source/'audit.json')['status']=='passed';tasks=read(source/'tasks.json');assert len(tasks)==80
    rows={r['task_id']:r for r in [json.loads(x) for x in (source/'full_tasks.jsonl').read_text().splitlines()]}
    for task in tasks:
        assert sha(task['cached']['output'])==task['cached']['output_sha256'];assert sha(source/rows[task['task_id']]['output'])==rows[task['task_id']]['output_sha256']
        assert sha(task['cached']['adapters'])==task['cached']['adapters_sha256']
    for path,h in old['provenance']['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_conditional_covariance_scope');run.mkdir();sources={};paths=['scripts/conditional_covariance_scope.py','scripts/run_conditional_covariance_scope.py','scripts/audit_conditional_covariance_scope.py','scripts/multiimage_support.py',str(CONFIG.relative_to(ROOT)),'docs/literature/conditional_covariance_scope_20261019.json','docs/EXPERIMENT_RULES.md']
    for path in paths:sources[path]=sha(ROOT/path);shutil.copy2(ROOT/path,run/Path(path).name)
    write(run/'tasks.json',tasks);write(run/'legacy_rows.json',rows)
    for name,args in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(args,cwd=ROOT))
    m=dict(status='registered',config=cfg,source_hashes=sources,parent_hashes={n:sha(source/n) for n in ['metadata.json','audit.json','tasks.json','full_tasks.jsonl','summary.json']},tasks_sha256=sha(run/'tasks.json'),legacy_rows_sha256=sha(run/'legacy_rows.json'),provenance=old['provenance'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],thread_environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},CPU_prepare_seconds=time.monotonic()-start,stages={},failures=[],GPU_seconds=0,new_neural_fits=0,new_model_downloads=0)
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)

def load_task(task,row,source):
    assert sha(task['cached']['output'])==task['cached']['output_sha256'] and sha(source/row['output'])==row['output_sha256']
    with np.load(task['cached']['output']) as z:features={b:z[b+'_F'].copy() for b in ['adapted','frozen']};native=z['native_logits'].copy()
    with np.load(source/row['output']) as z:
        np.testing.assert_array_equal(native,z['native']);old={b:{key:z[b+'_'+key].copy() for key in ['local','local_margins','standard']} for b in ['adapted','frozen']}
    return features,native,old

def execute(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='registered';limit(cfg['budget']['CPU_diagnosis_max_seconds']);st=dict(status='running',command=[sys.executable,*sys.argv]);m['stages']['diagnosis']=st;write(run/'metadata.json',m)
    try:
        for path,h in m['source_hashes'].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
        source=ROOT/cfg['source_run']
        for name,h in m['parent_hashes'].items():assert sha(source/name)==h
        assert sha(run/'tasks.json')==m['tasks_sha256'] and sha(run/'legacy_rows.json')==m['legacy_rows_sha256'];tasks=read(run/'tasks.json');lookup=read(run/'legacy_rows.json');folder=run/'outputs';folder.mkdir();episodes=[];records=[];smoke=[]
        # Technicalsmoke on one pre-fixed task/domain; not included in scientific means twice.
        for i in [0,20,40,60]:
            task=tasks[i];x,native,old=load_task(task,lookup[task['task_id']],source)
            for bi,bank in enumerate(['adapted','frozen']):
                scores,margins,diagnostics=evaluate(x[bank],i,bi,cfg,old[bank]);assert all(np.isfinite(v).all() for v in scores.values());smoke.append(dict(task_id=task['task_id'],bank=bank,identity_error=diagnostics['legacy_lambda1_identity_max_abs_error'],aggregation_error=diagnostics['global_GDA_aggregation_relative_error']))
        write(run/'smoke.json',dict(status='passed',cases=smoke))
        for ti,task in enumerate(tasks):
            x,native,old=load_task(task,lookup[task['task_id']],source);episode=dict(task_id=task['task_id'],dataset=task['dataset'],episode_id=task['episode_id']);arrays={};diagnostics={}
            for bi,bank in enumerate(['adapted','frozen']):
                scores,margins,dg=evaluate(x[bank],ti,bi,cfg,old[bank]);scores['native']=native;episode[bank]=outcomes(scores,margins,cfg);diagnostics[bank]=dg
                for key,value in scores.items():arrays[bank+'_score_'+key]=value
                for key,value in margins.items():arrays[bank+'_margin_'+key]=value
            path=folder/(task['task_id']+'.npz');np.savez_compressed(path,**arrays);records.append(dict(task_id=task['task_id'],dataset=task['dataset'],output=str(path.relative_to(run)),output_sha256=sha(path),diagnostics=diagnostics,query_labels_used_for_fitting=False));episodes.append(episode)
        write(run/'records.json',records);summary=summarize(episodes,cfg);summary.update(status='pending_independent_audit',config=cfg,run=str(run.relative_to(ROOT)),episodes=episodes,GPU_seconds=0,new_neural_fits=0,new_model_downloads=0);write(run/'summary.json',summary);st.update(status='completed',elapsed_seconds=time.monotonic()-start);assert m['CPU_prepare_seconds']+st['elapsed_seconds']<=cfg['budget']['CPU_total_seconds_including_prepare_diagnosis_and_audit'];m['status']='completed_pending_audit';write(run/'metadata.json',m)
        print(json.dumps(dict(mechanism_passed=summary['mechanism_passed'],utility_passed=summary['utility_passed'],continue_gate_met=summary['continue_gate_met'],adapted_fiveway={k:v['mean_pp'] for k,v in summary['accuracy']['adapted']['correct_counts'].items() if k in ['native','ridge','global','local','legacy_local','scaled_local','rotated_mean']},adapted_binary={k:summary['deltas']['adapted'][k] for k in ['binary_local_minus_global','binary_rotated_minus_global']},CPU_seconds=st['elapsed_seconds'])),flush=True)
    except BaseException as error:
        st.update(status='failed',elapsed_seconds=time.monotonic()-start);m['status']='technical_failure';m['failures'].append(dict(type=type(error).__name__,message=str(error)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--run',type=Path);a=ap.parse_args()
    if a.prepare:prepare()
    else:execute(a.run.resolve())
