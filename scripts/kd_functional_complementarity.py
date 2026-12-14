"""One fixed, cache-only functional-complementarity test, with independent audit."""
import argparse
from datetime import datetime,timezone
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer

CONFIG=ROOT/'experiments/configs/kd_functional_complementarity.json'


def norm(z):
    z=np.asarray(z,dtype=np.float64)
    z=z-z.mean(1,keepdims=True);n=np.linalg.norm(z,axis=1,keepdims=True)
    if not np.isfinite(z).all() or (n<=1e-12).any():raise ValueError('Degenerate score; no substitution')
    return z/n


def smoke():
    rng=np.random.default_rng(84080);a=rng.normal(size=(30,5));b=rng.normal(size=(30,5))
    np.testing.assert_allclose(norm(a),norm(3*a+7),atol=1e-14,rtol=0)
    np.testing.assert_array_equal(((norm(a)+norm(a))/2).argmax(1),a.argmax(1))
    agree=a.argmax(1)==b.argmax(1);np.testing.assert_array_equal(((norm(a)+norm(b))/2).argmax(1)[agree],a.argmax(1)[agree])
    return dict(status='passed',positive_scaling_shift_invariance=True,duplicate_identity=True,shared_winner_preserved=True)


def stats(v,draw,ds,level=.95):
    boot=np.stack([v[j][draw[:,j]].mean(1) for j in range(4)]).mean(0)*100/75
    tail=(1-level)/2
    return dict(mean_pp=float(v.mean()*100/75),interval_level=level,CI_pp=np.quantile(boot,[tail,1-tail]).tolist(),
                by_dataset_pp={d:float(v[j].mean()*100/75) for j,d in enumerate(ds)})


def analyze():
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_analysis_seconds'])
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and all(os.environ[k]=='2' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'])
    synthetic=smoke();source=ROOT/cfg['source_run'];pm=read(source/'metadata.json')
    assert pm['status']=='completed_audited' and read(source/'audit.json')['status']=='passed'
    assert sha(source/'audit.json')==pm['audit_sha256']
    tasks=read(source/'tasks.json');inputs={r['task_id']:r for r in read(source/'outputs.json')}
    assert len(tasks)==72 and all(sum(t['dataset']==d for t in tasks)==18 for d in cfg['datasets'])
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_kd_functional_complementarity');run.mkdir();(run/'outputs').mkdir()
    paths=['scripts/kd_functional_complementarity.py','scripts/run_kd_readout_replication.py',str(CONFIG.relative_to(ROOT)),'docs/literature/kd_retention_and_compatibility_20261020.json','docs/EXPERIMENT_RULES.md']
    for p in paths:
        dest=run/'source'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,dest)
    write(run/'tasks.json',tasks);write(run/'smoke.json',synthetic)
    m=dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in paths},git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
           command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,GPU_seconds=0,new_training=0,encoder_forwards=0,
           external_teacher_query_features_or_scores_used=False,source_provenance=pm['original_provenance'],teacher_model_revision=pm['teacher_model_revision'])
    write(run/'metadata.json',m)
    parents=[source/p for p in ['metadata.json','audit.json','summary.json','tasks.json','outputs.json']]
    episodes=[];outputs=[];truth=np.arange(75)//15
    for t in tasks:
        tid=t['task_id'];ir=inputs[tid];p=source/ir['path'];assert sha(p)==ir['sha256'];parents.append(p)
        with np.load(p) as z:raw={c:z[c].copy() for c in ['joint']+cfg['student_conditions']}
        scores={'native':raw['joint'].astype(float),'duplicate_native':(norm(raw['joint'])+norm(raw['joint']))/2}
        agreement={}
        for c in cfg['student_conditions']:
            name='J_plus_'+c;scores[name]=(norm(raw['joint'])+norm(raw[c]))/2
            agree=raw['joint'].argmax(1)==raw[c].argmax(1)
            assert np.all(scores[name].argmax(1)[agree]==raw['joint'].argmax(1)[agree])
            agreement[name]=int(agree.sum())
        pred={c:s.argmax(1) for c,s in scores.items()};good={c:p==truth for c,p in pred.items()}
        np.testing.assert_array_equal(pred['native'],pred['duplicate_native'])
        episodes.append(dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],
                             correct={c:int(x.sum()) for c,x in good.items()},rescued={c:int(np.sum(x&~good['native'])) for c,x in good.items()},
                             broken={c:int(np.sum(~x&good['native'])) for c,x in good.items()},input_prediction_agreements=agreement))
        path=run/'outputs'/(tid+'.npz');np.savez_compressed(path,**scores);outputs.append(dict(task_id=tid,path=str(path.relative_to(run)),sha256=sha(path)))
    write(run/'episodes.json',episodes);write(run/'outputs.json',outputs)
    ds=cfg['datasets'];a={c:np.array([[r['correct'][c] for r in episodes if r['dataset']==d] for d in ds],float) for c in cfg['conditions']}
    draw=np.random.default_rng(cfg['statistics']['seed']).integers(18,size=(8000,4,18))
    result=dict(status='completed_pending_audit',run=str(run.relative_to(ROOT)),config=cfg,episodes=episodes,
                accuracy={c:stats(v,draw,ds) for c,v in a.items()},
                primary={l+'__minus__'+r:stats(a[l]-a[r],draw,ds,1-.05/3) for l,r in cfg['statistics']['primary']},
                secondary={l+'__minus__'+r:stats(a[l]-a[r],draw,ds) for l,r in cfg['secondary']},
                total_rescued={c:sum(e['rescued'][c] for e in episodes) for c in cfg['conditions']},
                total_broken={c:sum(e['broken'][c] for e in episodes) for c in cfg['conditions']})
    write(run/'summary.json',result)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    m.update(status='completed_pending_audit',parent_hashes={str(p):sha(p) for p in parents},
             artifacts={p:sha(run/p) for p in ['tasks.json','smoke.json','episodes.json','outputs.json']},CPU_analysis_seconds=time.monotonic()-start)
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(__import__('json').dumps(dict(run=str(run),status=m['status'],CPU_analysis_seconds=m['CPU_analysis_seconds'],GPU_seconds=0)),flush=True)


def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];timer(cfg['budget']['CPU_audit_seconds'])
    assert m['status']=='completed_pending_audit'
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/'source'/p)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifacts'].items():assert sha(run/p)==h
    tasks=read(run/'tasks.json');s=read(run/'summary.json');episodes=read(run/'episodes.json');assert s['episodes']==episodes
    assert [r['task_id'] for r in episodes]==[t['task_id'] for t in tasks]
    source=ROOT/cfg['source_run'];inp={r['task_id']:r for r in read(source/'outputs.json')};out={r['task_id']:r for r in read(run/'outputs.json')}
    counts={};maxerror=0.
    for t,e in zip(tasks,episodes):
        tid=t['task_id'];assert sha(run/out[tid]['path'])==out[tid]['sha256']
        with np.load(source/inp[tid]['path']) as z:raw={c:z[c].copy() for c in ['joint']+cfg['student_conditions']}
        with np.load(run/out[tid]['path']) as z:values={c:z[c].copy() for c in cfg['conditions']}
        expected={c:[] for c in cfg['conditions']};agrees={c:0 for c in cfg['student_conditions']}
        for i in range(75):
            def normalized(row):
                v=[float(x) for x in row];mu=math.fsum(v)/5;v=[x-mu for x in v];length=math.sqrt(math.fsum(x*x for x in v));assert length>1e-12
                return [x/length for x in v]
            native=[float(x) for x in raw['joint'][i]];n=normalized(native)
            expected['native'].append(native);expected['duplicate_native'].append(n)
            for c in cfg['student_conditions']:
                u=normalized(raw[c][i]);name='J_plus_'+c;expected[name].append([(aa+bb)/2 for aa,bb in zip(n,u)])
                if int(np.argmax(native))==int(np.argmax(raw[c][i])):
                    agrees[c]+=1;assert int(np.argmax(expected[name][-1]))==int(np.argmax(native))
        for c in expected:
            expected[c]=np.array(expected[c]);err=float(np.max(np.abs(expected[c]-values[c])));maxerror=max(maxerror,err)
            np.testing.assert_allclose(expected[c],values[c],atol=1e-12,rtol=0)
        pred={c:v.argmax(1) for c,v in expected.items()};truth=np.repeat(np.arange(5),15);good={c:v==truth for c,v in pred.items()}
        counts[tid]={c:int(np.count_nonzero(v)) for c,v in good.items()};assert e['correct']==counts[tid]
        assert e['rescued']=={c:int(np.count_nonzero(v&~good['native'])) for c,v in good.items()}
        assert e['broken']=={c:int(np.count_nonzero(~v&good['native'])) for c,v in good.items()}
        assert e['input_prediction_agreements']=={'J_plus_'+c:agrees[c] for c in agrees}
        np.testing.assert_array_equal(pred['native'],pred['duplicate_native'])
    ds=cfg['datasets'];a={c:np.array([[counts[t['task_id']][c] for t in tasks if t['dataset']==d] for d in ds],float) for c in cfg['conditions']}
    draw=np.random.default_rng(cfg['statistics']['seed']).integers(0,18,size=(8000,4,18))
    assert set(s['primary'])=={l+'__minus__'+r for l,r in cfg['statistics']['primary']}
    assert set(s['secondary'])=={l+'__minus__'+r for l,r in cfg['secondary']}
    todo=[('accuracy',c,v,.95) for c,v in a.items()]
    todo += [('primary',l+'__minus__'+r,a[l]-a[r],1-.05/3) for l,r in cfg['statistics']['primary']]
    todo += [('secondary',l+'__minus__'+r,a[l]-a[r],.95) for l,r in cfg['secondary']]
    for section,key,v,level in todo:
        boots=np.array([np.take(v[j],draw[:,j]).mean(1) for j in range(4)]).mean(0)*100/75
        saved=s[section][key];assert saved['interval_level']==level
        np.testing.assert_allclose(saved['mean_pp'],np.mean(v)*100/75,atol=1e-12,rtol=0)
        np.testing.assert_allclose(saved['CI_pp'],np.percentile(boots,[(1-level)*50,(1+level)*50]),atol=1e-12,rtol=0)
        for j,d in enumerate(ds):np.testing.assert_allclose(saved['by_dataset_pp'][d],v[j].mean()*100/75,atol=1e-12,rtol=0)
    for c in cfg['conditions']:
        assert s['total_rescued'][c]==sum(e['rescued'][c] for e in episodes) and s['total_broken'][c]==sum(e['broken'][c] for e in episodes)
    elapsed=time.monotonic()-start;cpu=elapsed+m['CPU_analysis_seconds'];assert cpu<=cfg['budget']['CPU_total_seconds']
    report=dict(status='passed',tasks=72,query_assignments=5400,independent_scalar_fusions=True,max_score_error=maxerror,
                duplicate_and_agreement_invariance=True,counts_and_statistics_replayed=True,GPU_seconds=0,new_training=0,
                external_teacher_query_features_or_scores_used=False,CPU_audit_seconds=elapsed,CPU_total_seconds=cpu,
                command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__),scope='Fixed two-CLIP-model functional diagnostic on reused development tasks,not new training,a single-model method,unique semantic attribution or independent confirmation.')
    write(run/'audit.json',report);m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'metadata.json',m)
    s['status']='completed_audited';write(run/'summary.json',s);signal.setitimer(signal.ITIMER_REAL,0)
    print(__import__('json').dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',type=Path);a=p.parse_args()
    if a.audit:audit(a.audit.resolve())
    else:analyze()
