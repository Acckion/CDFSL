"""Fixed native/teacher combination on cached probe readouts; no fitting."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import numpy as np
from probe_readout_recovery import ROOT, read, write, sha, bounded
from response_function_readout import norm

CONFIG=ROOT/'experiments/configs/probe_native_complementarity.json'


def prepare():
    start=time.monotonic();cfg=read(CONFIG);bounded(cfg['budget']['CPU_prepare_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    parent=ROOT/cfg['source_run'];pm=read(parent/'metadata.json')
    assert pm['status']=='completed_audited' and read(parent/'audit.json')['status']=='passed'
    raw=ROOT/pm['config']['source_run'];rm=read(raw/'metadata.json');assert rm['status']=='completed_audited'
    tasks=read(parent/'tasks.json');assert len(tasks)==64 and tasks==read(raw/'tasks.json')
    old={v['task_id']:v for v in read(raw/'inputs.json')};new={v['task_id']:v for v in read(parent/'outputs.json')}
    inputs=[];parents=[r/n for r in [parent,raw] for n in ['metadata.json','audit.json','tasks.json','outputs.json']]
    for t in tasks:
        tid=t['task_id'];native=Path(old[tid]['native']);values=parent/new[tid]['path']
        assert sha(native)==rm['parent_hashes'][str(native)] and sha(values)==new[tid]['sha256']
        inputs.append(dict(task_id=tid,native=str(native),native_sha256=sha(native),members=str(values),members_sha256=sha(values)))
        parents.extend([native,values])
    rng=np.random.default_rng(84380);z=rng.normal(size=(20,5))
    np.testing.assert_allclose(norm(z),norm(2.3*z+7),atol=1e-14,rtol=0)
    np.testing.assert_array_equal((.5*norm(z)+.5*norm(z)).argmax(1),z.argmax(1))
    with np.load(inputs[0]['native']) as a,np.load(inputs[0]['members']) as b:
        assert a['native_logits'].shape==(100,5)
        assert b['original'].shape==(5,75,5) and np.isfinite(b['original']).all()
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_probe_native_complementarity');run.mkdir();(run/'outputs').mkdir()
    sources=['scripts/probe_native_complementarity.py','scripts/audit_probe_native_complementarity.py',
             'scripts/probe_readout_recovery.py','scripts/response_function_readout.py','scripts/run_kd_readout_replication.py',
             str(CONFIG.relative_to(ROOT)),'docs/EXPERIMENT_RULES.md']
    for p in sources:
        target=run/'source'/p;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,target)
    write(run/'tasks.json',tasks);write(run/'inputs.json',inputs)
    m=dict(status='registered_before_fusion_outcomes',config=cfg,registered_UTC=datetime.now(timezone.utc).isoformat(),
           source_hashes={p:sha(ROOT/p) for p in sources},parent_hashes={str(p):sha(p) for p in parents},
           artifacts={p:sha(run/p) for p in ['tasks.json','inputs.json']},git_commit=pm['git_commit'],
           python=sys.version,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-start,
           prepare_command=[sys.executable,*sys.argv],GPU_seconds=0,new_fits=0,
           smoke='Historical normalization offset/scale invariance,identity combination,and real input shapes passed.')
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(run.relative_to(ROOT),flush=True)


def check(run,m):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/'source'/p)==h,p
    for p,h in m['parent_hashes'].items():assert sha(p)==h,p
    for p,h in m['artifacts'].items():assert sha(run/p)==h,p


def stats(episodes,cfg,values):
    ds=cfg['datasets'];arr=np.array([[values[e['task_id']] for e in episodes if e['dataset']==d] for d in ds]);assert arr.shape==(4,16)
    rng=np.random.default_rng(cfg['statistics']['seed']);draws=rng.integers(0,16,size=(cfg['statistics']['bootstrap_samples'],4,16))
    boot=np.stack([arr[i][draws[:,i]].mean(1) for i in range(4)]).mean(0)
    return dict(mean_pp=float(arr.mean()),descriptive_CI95_pp=np.quantile(boot,[.025,.975]).tolist(),by_dataset_pp={d:float(arr[i].mean()) for i,d in enumerate(ds)})


def analyze(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];bounded(cfg['budget']['CPU_analysis_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and m['status']=='registered_before_fusion_outcomes';check(run,m)
    inputs={i['task_id']:i for i in read(run/'inputs.json')};episodes=[];outputs=[];truth=np.arange(75)//15
    for t in read(run/'tasks.json'):
        tid=t['task_id'];r=inputs[tid]
        with np.load(r['native']) as z:native=z['native_logits'][25:].astype(float)
        with np.load(r['members']) as z:members={k:z[k].astype(float) for k in cfg['members']}
        scores={'native':np.repeat(native[None],5,axis=0)};un=norm(native)
        for k,v in members.items():
            scores[k]=.5*(un[None]+norm(v));agree=v.argmax(-1)==native.argmax(-1)[None]
            assert np.all(scores[k].argmax(-1)[agree]==v.argmax(-1)[agree])
        correct={k:v.argmax(-1)==truth for k,v in scores.items()}
        metrics={k:dict(accuracy_pp=float(v.mean()*100),correct_fold_events=int(v.sum()),
                       breaks_fold_events=int((correct['native']&~v).sum()),rescues_fold_events=int((~correct['native']&v).sum())) for k,v in correct.items()}
        p=run/'outputs'/(tid+'.npz');np.savez_compressed(p,**scores);outputs.append(dict(task_id=tid,path=str(p.relative_to(run)),sha256=sha(p)))
        episodes.append(dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],metrics=metrics))
    names=['native']+cfg['members'];accuracy={k:stats(episodes,cfg,{e['task_id']:e['metrics'][k]['accuracy_pp'] for e in episodes}) for k in names}
    contrasts={}
    for key,a,b in [('fixed_low_minus_fixed_high','fixed_low','fixed_high'),('refit_low_minus_refit_high','refit_low','refit_high')]+[(k+'_minus_'+base,k,base) for k in cfg['members'] for base in ['native','original'] if k!=base]:
        contrasts[key]=stats(episodes,cfg,{e['task_id']:e['metrics'][a]['accuracy_pp']-e['metrics'][b]['accuracy_pp'] for e in episodes})
    contrasts['fixed_gap_minus_refit_gap']=stats(episodes,cfg,{e['task_id']:(e['metrics']['fixed_low']['accuracy_pp']-e['metrics']['fixed_high']['accuracy_pp'])-(e['metrics']['refit_low']['accuracy_pp']-e['metrics']['refit_high']['accuracy_pp']) for e in episodes})
    s=dict(status='completed_pending_audit',accuracy=accuracy,contrasts=contrasts,episodes=episodes,data_role=cfg['data_role'],new_method_claim=False,new_fits=0,GPU_seconds=0)
    write(run/'outputs.json',outputs);write(run/'summary.json',s)
    m.update(status='completed_pending_audit',CPU_analysis_seconds=time.monotonic()-start,analysis_command=[sys.executable,*sys.argv],outputs_sha256=sha(run/'outputs.json'),summary_sha256=sha(run/'summary.json'))
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(dict(status=m['status'],accuracy=accuracy,primary={k:contrasts[k] for k in cfg['primary']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    prepare() if a.prepare else analyze(a.run.resolve())
