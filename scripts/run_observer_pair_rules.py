"""Register and diagnose two fixed frozen observer rule banks on cached tasks."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from observer_pair_rules import fit_rules,evaluate,pair_scores,binary_probe,smoke,summarize
ROOT=Path(__file__).resolve().parents[1];CONFIG=ROOT/'experiments/configs/observer_pair_rules.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def limit(seconds):
    def timeout(*_):raise TimeoutError(f'RegisteredpairruleCPUcap{seconds}')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)
def prepare():
    start=time.monotonic();cfg=read(CONFIG);limit(cfg['budget']['CPU_prepare_max_seconds']);d=ROOT/cfg['dino_run'];q=ROOT/cfg['qwen_run']
    for p in [d,q]:assert read(p/'metadata.json')['status']=='completed_audited' and read(p/'audit.json')['status']=='passed'
    tasks=read(d/'tasks.json');assert tasks==read(q/'tasks.json') and len(tasks)==80
    parents=[p/f for p,names in [(d,['metadata.json','audit.json','tasks.json','summary.json','images.json','feature_records.json','score_records.json']),
                                 (q,['metadata.json','audit.json','summary.json','feature_records.json'])] for f in names]
    for t in tasks:
        tid=t['task_id'];assert sha(t['cached']['output'])==t['cached']['output_sha256'];parents += [Path(t['cached']['output']),d/'features'/f'{tid}.npz',d/'scores'/f'{tid}.npz',q/'features'/f'{tid}.npz',q/'scores'/f'{tid}.npz']
    paths=['scripts/observer_pair_rules.py','scripts/run_observer_pair_rules.py','scripts/audit_observer_pair_rules.py',str(CONFIG.relative_to(ROOT)),'docs/literature/observer_pair_rules_20261019.json','docs/EXPERIMENT_RULES.md']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_observer_pair_rules');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    dm=read(d/'metadata.json');qm=read(q/'metadata.json')
    write(run/'metadata.json',dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in paths},parent_hashes={str(p):sha(p) for p in parents},tasks_sha256=sha(run/'tasks.json'),
          source_provenance=dm['source_provenance'],imported_source_sha256=dm['imported_source_sha256'],DINO_weights_sha256=dm['config']['weights_sha256'],Qwen_manifest_sha256=qm['model_manifest_sha256'],
          git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-start,stages={},failures=[],GPU_seconds=0,new_neural_fits=0))
    signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)

def execute(run):
    start=time.monotonic();m=read(run/'metadata.json');assert m['status']=='registered';cfg=m['config'];limit(cfg['budget']['CPU_diagnosis_max_seconds']);stage=dict(status='running',command=[sys.executable,*sys.argv]);m['stages']['diagnosis']=stage;write(run/'metadata.json',m)
    try:
        for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
        for p,h in m['parent_hashes'].items():assert sha(p)==h
        technical=smoke();tasks=read(run/'tasks.json');rows=[];records=[];permutations=[];(run/'outputs').mkdir();truth=np.repeat(np.arange(5),15);maximum=0.
        for ti,task in enumerate(tasks):
            tid=task['task_id']
            with np.load(ROOT/cfg['dino_run']/'features'/f'{tid}.npz') as z:d=z['dino_avg'].copy()
            with np.load(ROOT/cfg['qwen_run']/'features'/f'{tid}.npz') as z:v=z['V'].copy()
            with np.load(task['cached']['output']) as z:j=z['native_logits'][25:].copy()
            fit=fit_rules(d,v);scores=evaluate(j,fit)
            with np.load(ROOT/cfg['dino_run']/'scores'/f'{tid}.npz') as old:
                for k,ref in [('single_DINO','J_DINO_avg'),('single_Qwen','J_V')]:
                    error=float(np.max(abs(scores[k]-old[ref][25:])));maximum=max(maximum,error);assert error<1e-9
                np.testing.assert_array_equal(scores['native'],old['native'][25:])
            rng=np.random.default_rng(np.random.SeedSequence([cfg['permutation']['seed'],ti]));pw=np.stack([rng.permutation(fit['weights']) for _ in range(1000)])
            ps=pair_scores(j,fit['D'][25:],fit['V'][25:],pw);pc=(ps.argmax(2)==truth[None]).sum(1);permutations.append(pc)
            preds={k:s.argmax(1) for k,s in scores.items()};path=run/'outputs'/f'{tid}.npz'
            np.savez_compressed(path,**scores,D_scores=fit['D'],V_scores=fit['V'],OOF_D=fit['OOF_D'],OOF_V=fit['OOF_V'],audit_counts=fit['audit_counts'],pair_weights=fit['weights'],episode_counts=fit['episode_counts'],episode_weight=np.asarray(fit['episode_weight']),permutation_weights=pw,permutation_correct_counts=pc)
            records.append(dict(task_id=tid,path=str(path.relative_to(run)),sha256=sha(path)))
            rows.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],counts={k:int(np.sum(p==truth)) for k,p in preds.items()},predictions={k:p.tolist() for k,p in preds.items()},
                             audit_counts=fit['audit_counts'].tolist(),pair_weights=fit['weights'].tolist(),episode_counts=fit['episode_counts'].tolist(),episode_weight=fit['episode_weight'],binary_counts=binary_probe(fit),permutation_count_sum=int(pc.sum())))
        perms=np.stack(permutations);result=summarize(rows,perms,cfg);result.update(status='pending_independent_audit',config=cfg,run=str(run.relative_to(ROOT)),episodes=rows,archived_max_error=maximum,GPU_seconds=0,new_neural_fits=0)
        np.savez_compressed(run/'permutation_counts.npz',counts=perms);write(run/'smoke.json',technical);write(run/'records.json',records);write(run/'summary.json',result);stage.update(status='completed',elapsed_seconds=time.monotonic()-start);m['status']='completed_pending_audit';write(run/'metadata.json',m)
        print(json.dumps({k:v for k,v in result.items() if k not in ['episodes','config']}),flush=True)
    except BaseException as error:
        stage.update(status='failed',elapsed_seconds=time.monotonic()-start);m['status']='technical_failure';m['failures'].append(dict(type=type(error).__name__,message=str(error)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',type=Path);args=parser.parse_args();prepare() if args.prepare else execute(args.run.resolve())
