"""Freeze, smoke andexecute the CPU-only outputcoupling diagnosis."""
import argparse
from datetime import datetime,timezone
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
from output_coupling import geometry,solve,full_and_mismatched,support_diagnostics,derangements
from layer_information import centered_kernel_ridge

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def prepare():
    start=time.monotonic();cfg=read(ROOT/'experiments/configs/output_coupling_diagnostic.json');source=ROOT/cfg['source_run'];old=read(source/'metadata.json');assert read(source/'audit.json')['status']=='passed'
    tasks=read(source/'tasks.json');lookup={r['task_id']:r for r in [json.loads(l) for l in (source/'full_tasks.jsonl').read_text().splitlines()]}
    previous={r['task_id']:r for r in read(source/'summary.json')['per_episode']}
    for t in tasks:
        r=lookup[t['task_id']];assert sha(source/r['output'])==r['output_sha256']
        t['tangent_cache']=dict(path=str(source/r['output']),sha256=r['output_sha256'],previous_scalar_scores=str(source/previous[t['task_id']]['scores']))
        t['tangent_cache']['previous_scalar_scores_sha256']=sha(t['tangent_cache']['previous_scalar_scores'])
    assert len(tasks)==80
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_output_coupling');run.mkdir(exist_ok=False)
    files=['scripts/output_coupling.py','scripts/run_output_coupling_diagnostic.py','scripts/audit_output_coupling_diagnostic.py','scripts/layer_information.py','tests/test_output_coupling.py','experiments/configs/output_coupling_diagnostic.json','docs/literature/output_coupling_20261019.json'];hashes={}
    for name in files:hashes[name]=sha(ROOT/name);shutil.copy2(ROOT/name,run/Path(name).name)
    write(run/'tasks.json',tasks)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT,timeout=30))
    m=dict(status='frozen',config=cfg,source_hashes=hashes,tasks_sha256=sha(run/'tasks.json'),source_metadata_sha256=sha(source/'metadata.json'),source_audit_sha256=sha(source/'audit.json'),
           source_provenance=old['source_provenance'],source_images_sha256=old['images_sha256'],weights_sha256=old['weights_sha256'],imported_source_sha256=old['imported_source_sha256'],
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,platform=platform.platform(),stages={},failures=[],
           CPU_prepare_seconds=time.monotonic()-start,prepare_command=[sys.executable,*sys.argv],new_GPU_seconds=0,new_neural_fits=0)
    write(run/'metadata.json',m);print(str(run),flush=True)


def evaluate(task):
    with np.load(task['tangent_cache']['path']) as z:
        g=geometry(z['F'],z['a'],z['delta'],25);ys=np.repeat(np.arange(5),5)
        full,wrong_mean,wrong_all,perms=full_and_mismatched(g['full'],ys,5)
        out=dict(full=full,wrong_mean=wrong_mean,wrong_all=wrong_all,scalar=solve(g['scalar'],ys,5),separable=solve(g['separable'],ys,5),F=centered_kernel_ridge(g['F'],ys,1.),native=z['logits'])
        with np.load(task['tangent_cache']['previous_scalar_scores']) as previous:
            parity=dict(max_scalar_score_difference_after_class_recentering=float(np.max(abs(out['scalar']-previous['tangent']))),prediction_agreement=float(np.mean(out['scalar'].argmax(1)==previous['tangent'].argmax(1))))
        return out,g,support_diagnostics(g,25,5),parity


def execute(run,stage):
    started=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=600-m['CPU_prepare_seconds']-sum(s['elapsed_seconds'] for s in m['stages'].values());assert remaining>0
    def timeout(*_):raise TimeoutError('Fixed600CPU seconds including allstages')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    rec=dict(status='running',completed_tasks=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-started;write(run/'metadata.json',m)
    save()
    try:
        for p,h in m['source_hashes'].items():assert sha(ROOT/p)==h
        assert sha(run/'tasks.json')==m['tasks_sha256'];source=ROOT/cfg['source_run'];assert sha(source/'metadata.json')==m['source_metadata_sha256'] and sha(source/'audit.json')==m['source_audit_sha256']
        tasks=read(run/'tasks.json');tasks=[next(t for t in tasks if t['dataset']==d and t['episode_id']==eid) for d in cfg['datasets'] for eid in cfg['episode_ids']]
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in cfg['datasets']]
        ys=np.repeat(np.arange(5),5);result=[];outdir=run/(stage+'_outputs');outdir.mkdir(exist_ok=False)
        with (run/(stage+'_tasks.jsonl')).open('x') as stream:
            for t in tasks:
                begin=time.monotonic();assert sha(t['tangent_cache']['path'])==t['tangent_cache']['sha256'] and sha(t['tangent_cache']['previous_scalar_scores'])==t['tangent_cache']['previous_scalar_scores_sha256']
                out,g,diag,parity=evaluate(t)
                if stage=='smoke':
                    np.testing.assert_allclose(out['scalar'],centered_kernel_ridge((g['F']+g['trace'])*.5,ys,1.),atol=1e-10,rtol=0)
                    for pi in [0,-1]:
                        p=derangements(5)[pi]
                        k=np.take(np.take(g['full'].reshape(100,5,100,5),p,axis=1),p,axis=3).reshape(500,500)
                        np.testing.assert_allclose(solve(k,ys,5),out['wrong_all'][:,:,pi],atol=1e-10,rtol=0)
                    assert np.linalg.eigvalsh(g['full'][:125,:125]).min()>-1e-8
                file=outdir/(t['task_id']+'.npz');np.savez_compressed(file,**out)
                record=dict(task_id=t['task_id'],dataset=t['dataset'],episode_id=t['episode_id'],output=str(file.relative_to(run)),output_sha256=sha(file),diagnostics=diag,scalar_parity=parity,
                            query_labels_passed_to_readout=False,training_support_indices=list(range(25)),CPU_seconds=time.monotonic()-begin)
                stream.write(json.dumps(record)+'\n');stream.flush();result.append(record);rec['completed_tasks']+=1;save()
        if stage=='full':summarize(run,m,result)
        rec['status']='completed';m['status']=stage+'_completed';save()
        print(json.dumps(dict(stage=stage,tasks=len(result),seconds=time.monotonic()-started)),flush=True)
    except BaseException as e:
        rec['status']='failed';m['status']='failed';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def summarize(run,m,rows):
    ys=np.repeat(np.arange(5),15);per=[]
    for r in rows:
        with np.load(run/r['output']) as z:acc={k:float(100*np.mean(z[k][25:].argmax(1)==ys)) for k in ['full','wrong_mean','scalar','separable','F','native']}
        per.append(dict(task_id=r['task_id'],dataset=r['dataset'],episode_id=r['episode_id'],accuracy_pp=acc,diagnostics=r['diagnostics']))
    cfg=m['config'];rng=np.random.default_rng(2090);indices=np.concatenate([rng.choice(np.arange(d*20,(d+1)*20),(4000,20)) for d in range(4)],axis=1);comparisons={};gates={}
    for ref in ['native','F','scalar','separable','wrong_mean']:
        delta=np.array([r['accuracy_pp']['full']-r['accuracy_pp'][ref] for r in per]);lo,hi=np.percentile(delta[indices].mean(1),[2.5,97.5]);comparisons[ref]=dict(delta_pp=float(delta.mean()),paired95=[float(lo),float(hi)],per_episode_pp=delta.tolist());gates[ref]=bool(delta.mean()>=(1 if ref in ['native','F'] else .5) and lo>0)
    by_dataset={d:{k:float(np.mean([r['accuracy_pp'][k] for r in per if r['dataset']==d])) for k in per[0]['accuracy_pp']} for d in cfg['datasets']}
    d=[r['full']-r['native'] for r in by_dataset.values()];gates['positive_domains']=sum(v>0 for v in d)>=2;gates['worst_domain']=min(d)>=-1.
    s=dict(status='fixed_gate_evaluated_pending_independent_audit',run=str(run),config=cfg,per_episode=per,by_dataset=by_dataset,macro_accuracy_pp={k:float(np.mean([r['accuracy_pp'][k] for r in per])) for k in per[0]['accuracy_pp']},
           comparisons=comparisons,gates=gates,continue_gate_met=all(gates.values()),new_GPU_seconds=0,new_neural_fits=0)
    write(run/'summary.json',s);print(json.dumps({k:s[k] for k in ['macro_accuracy_pp','gates','continue_gate_met']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full']);a=p.parse_args()
    if a.prepare:prepare()
    else:execute(a.run.resolve(),a.stage)
