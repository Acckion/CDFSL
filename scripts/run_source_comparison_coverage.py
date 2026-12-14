"""Paired source-task opportunity diagnostic using disjoint class-selection anchors."""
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
from run_observer_readout_match import processed,ridge,unit
from run_nonwinner_score_evidence import variants

ROOT=Path(__file__).resolve().parents[1];CONFIG=ROOT/'experiments/configs/source_comparison_coverage.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def limit(seconds):
    def timeout(*_):raise TimeoutError(f'Fixed CPU cap {seconds}s')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)
def rowunit(x):
    x=np.asarray(x,np.float64);return x/np.linalg.norm(x,axis=1,keepdims=True)

def cohort_rows(spec,shape):
    index=read(spec['index']);lookup={i:c for c,name in enumerate(spec['class_names']) for i in index['class_indices'][name]}
    labels=np.array([lookup[i] for i in spec['array_ids']]);positions=[np.flatnonzero(labels==c).tolist() for c in range(shape['classes'])]
    assert all(len(p)==shape['images_per_class'] for p in positions)
    return positions

def make_tasks(split,x,spec,cfg,split_id):
    shape=cfg['cohorts'][split];positions=cohort_rows(spec,shape);anchors=[p[:4] for p in positions];eligible=[p[4:] for p in positions]
    centroids=rowunit(np.stack([rowunit(x[p]).mean(0) for p in anchors]));cos=centroids@centroids.T;np.fill_diagonal(cos,-np.inf)
    focals=np.repeat(np.arange(shape['classes']),shape['focal_repeats_per_class']);np.random.default_rng(np.random.SeedSequence([83631,split_id])).shuffle(focals)
    tasks=[]
    for eid,focal in enumerate(focals.tolist()):
        rng=np.random.default_rng(np.random.SeedSequence([83632,split_id,eid]))
        image_rows={str(c):rng.permutation(p)[:10].tolist() for c,p in enumerate(eligible)}
        remaining=[c for c in range(shape['classes']) if c!=focal]
        uniform=np.random.default_rng(np.random.SeedSequence([83633,split_id,eid])).choice(remaining,4,replace=False).tolist()
        similar=sorted(remaining,key=lambda c:(-cos[focal,c],c))[:4]
        order=np.random.default_rng(np.random.SeedSequence([83634,split_id,eid])).permutation(5).tolist()
        modes={}
        for mode,others in [('uniform',uniform),('similar',similar)]:
            classes=np.array([focal,*others])[order].tolist();support=[image_rows[str(c)][:5] for c in classes];query=[image_rows[str(c)][5:] for c in classes]
            focal_local=classes.index(focal);flat=sum(support,[])+sum(query,[])
            assert len(flat)==len(set(flat))==50 and not set(flat)&set(sum(anchors,[]))
            modes[mode]=dict(classes=classes,support=support,query=query,rows=flat,focal_local=focal_local)
        assert modes['uniform']['focal_local']==modes['similar']['focal_local']
        tasks.append(dict(task_id=f'{split}_pair{eid:03d}',split=split,episode_id=eid,focal_class=focal,local_order=order,**modes))
    return tasks,dict(anchors=anchors,eligible=eligible,centroids=centroids.tolist(),class_names=spec['class_names'])

def smoke():
    x=np.random.default_rng(83630).normal(size=(50,13));z=processed(x);y=np.eye(5)[np.repeat(np.arange(5),5)]-.2
    u,s,vt=np.linalg.svd(z[:25],full_matrices=False);expected=z@(vt.T@((s/(s*s+1))[:,None]*(u.T@y)))+.2
    np.testing.assert_allclose(ridge(z),expected,atol=1e-10,rtol=0)
    permutation=np.array([2,0,4,1,3]);rows=np.r_[np.concatenate([np.arange(c*5,c*5+5) for c in permutation]),np.concatenate([np.arange(25+c*5,30+c*5) for c in permutation])]
    np.testing.assert_allclose(ridge(processed(x[rows])),ridge(z)[rows][:,permutation],atol=1e-10,rtol=0)
    np.testing.assert_allclose(ridge(processed(np.r_[x[:25],x[25:26]]))[-1],ridge(z)[25],atol=1e-10,rtol=0)
    return dict(status='passed',synthetic_SVD=True,class_permutation_equivariance=True,query_batch_independence=True)

def prepare():
    started=time.monotonic();cfg=read(CONFIG);limit(cfg['budget']['CPU_prepare_max_seconds']);math=smoke();source=ROOT/cfg['source_run'];parent=read(source/'metadata.json')
    assert parent['status']=='completed_audited' and read(source/'audit.json')['status']=='passed'
    assert sha(source/'source_features.npz')==parent['feature_sha256']
    specs=read(source/'source_images.json');tasks=[];cohorts={}
    with np.load(source/'source_features.npz') as z:
        for si,split in enumerate(['train','validation']):
            tt,cc=make_tasks(split,z[split+'_X'],specs[split],cfg,si);tasks+=tt;cohorts[split]=cc
    assert len(tasks)==224 and not set(specs['train']['class_names'])&set(specs['validation']['class_names'])
    parents=[source/f for f in ['metadata.json','audit.json','source_images.json','source_features.npz']]
    for spec in specs.values():
        assert sha(spec['index'])==spec['index_sha256'] and sha(spec['array_path'])==spec['array_sha256']
        parents += [Path(spec['index']),Path(spec['array_path'])]
    paths=['scripts/run_source_comparison_coverage.py','scripts/audit_source_comparison_coverage.py','scripts/run_observer_readout_match.py','scripts/run_nonwinner_score_evidence.py',str(CONFIG.relative_to(ROOT)),
           'docs/literature/source_comparison_coverage_20261020.json','docs/EXPERIMENT_RULES.md']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_comparison_coverage');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'cohorts.json',cohorts);write(run/'smoke.json',math)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'metadata.json',dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in paths},parent_hashes={str(p):sha(p) for p in parents},
          tasks_sha256=sha(run/'tasks.json'),cohorts_sha256=sha(run/'cohorts.json'),source_provenance=parent['source_provenance'],imported_source_sha256=parent['imported_source_sha256'],
          source_model_config=parent['config'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,numpy=np.__version__,
          prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-started,stages={},failures=[]))
    signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)

def summarize(rows,cfg):
    cohorts={}
    for si,split in enumerate(['train','validation']):
        rr=[r for r in rows if r['split']==split];shape=cfg['cohorts'][split];c=shape['classes'];rep=shape['focal_repeats_per_class']
        draws=np.random.default_rng(np.random.SeedSequence([83635,si])).integers(0,c,(4000,c))
        def stat(fn,queries=5):
            sums=np.array([sum(fn(r) for r in rr if r['focal_class']==k) for k in range(c)],np.int64)
            boot=sums[draws].mean(1)*100/(rep*queries*24)
            return dict(mean_pp=float(sums.mean()*100/(rep*queries*24)),CI95_pp=np.quantile(boot,[.025,.975]).tolist())
        accuracy={mode:{key:stat(lambda r:r[mode][key]) for key in ['CLIP','DINO','FUSION','PERMUTED']} for mode in ['uniform','similar']}
        full={mode:{key:stat(lambda r:r[mode][key+'_full'],25) for key in ['CLIP','DINO','FUSION']} for mode in ['uniform','similar']}
        delta={
            'difficulty':stat(lambda r:r['uniform']['CLIP']-r['similar']['CLIP']),
            'similar_fusion_gain':stat(lambda r:r['similar']['FUSION']-r['similar']['CLIP']),
            'similar_nonwinner_effect':stat(lambda r:r['similar']['FUSION']-r['similar']['PERMUTED']),
            'uniform_nonwinner_effect':stat(lambda r:r['uniform']['FUSION']-r['uniform']['PERMUTED']),
            'nonwinner_effect_increase':stat(lambda r:(r['similar']['FUSION']-r['similar']['PERMUTED'])-(r['uniform']['FUSION']-r['uniform']['PERMUTED']))}
        cohorts[split]=dict(accuracy=accuracy,full_episode_accuracy=full,deltas=delta)
    gates={}
    for key,threshold in [('difficulty',3),('similar_fusion_gain',.5),('similar_nonwinner_effect',.25),('nonwinner_effect_increase',.25)]:
        value=cohorts['validation']['deltas'][key];gates['validation_'+key+'_gain']=value['mean_pp']+1e-10>=threshold;gates['validation_'+key+'_CI']=value['CI95_pp'][0]>1e-10
    gates['train_similar_fusion_positive']=cohorts['train']['deltas']['similar_fusion_gain']['mean_pp']>1e-10
    gates['train_similar_nonwinner_available']=cohorts['train']['deltas']['similar_nonwinner_effect']['mean_pp']+1e-10>=.25
    return dict(cohorts=cohorts,gates=gates,continue_gate_met=all(gates.values()))

def execute(run):
    m=read(run/'metadata.json');assert m['status']=='registered';cfg=m['config'];started=time.monotonic();limit(cfg['budget']['CPU_diagnosis_max_seconds'])
    m['stages']['diagnosis']=dict(status='running',command=[sys.executable,*sys.argv]);write(run/'metadata.json',m)
    try:
        for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
        for p,h in m['parent_hashes'].items():assert sha(p)==h
        assert sha(run/'tasks.json')==m['tasks_sha256'] and sha(run/'cohorts.json')==m['cohorts_sha256']
        with np.load(ROOT/cfg['source_run']/'source_features.npz') as z:banks={k:z[k].copy() for k in z.files}
        rows=[];records=[];smoke_actual={};(run/'outputs').mkdir();truth=np.repeat(np.arange(5),5)
        for task in read(run/'tasks.json'):
            split=task['split'];outputs={};row={k:task[k] for k in ['task_id','split','episode_id','focal_class']}
            for mode in ['uniform','similar']:
                t=task[mode];ids=t['rows'];b=ridge(processed(banks[split+'_X'][ids]));teacher=ridge(processed(banks[split+'_T'][ids]));aa=unit(b)[25:];tt=unit(teacher)[25:];fusion=.5*(aa+tt)
                if task['episode_id']==0:
                    for key,feature,score in [('CLIP','X',b),('DINO','T',teacher)]:
                        x=processed(banks[split+'_'+feature][ids]);u,s,vt=np.linalg.svd(x[:25],full_matrices=False);y=np.eye(5)[np.repeat(np.arange(5),5)]-.2
                        expected=x@(vt.T@((s/(s*s+1))[:,None]*(u.T@y)))+.2;np.testing.assert_allclose(expected,score,atol=1e-10,rtol=0)
                    smoke_actual[split+'_'+mode]=True
                focal=np.arange(t['focal_local']*5,t['focal_local']*5+5);label=t['focal_local'];permuted=[];tie_count=0
                for qi in focal:
                    v,tie=variants(tt[qi],1);tie_count+=int(tie)
                    np.testing.assert_array_equal(np.sort(v,axis=1),np.repeat(np.sort(tt[qi])[None],24,0));assert np.all(v.argmax(1)==tt[qi].argmax())
                    permuted.append((aa[qi]+v).argmax(1))
                p=np.stack(permuted,axis=1);bp=b[25:].argmax(1);tp=teacher[25:].argmax(1);jp=fusion.argmax(1)
                row[mode]=dict(CLIP=int(sum(bp[focal]==label))*24,DINO=int(sum(tp[focal]==label))*24,FUSION=int(sum(jp[focal]==label))*24,PERMUTED=int(np.sum(p==label)),
                               CLIP_full=int(sum(bp==truth))*24,DINO_full=int(sum(tp==truth))*24,FUSION_full=int(sum(jp==truth))*24,ties=tie_count)
                for k,v in [('CLIP_scores',b),('DINO_scores',teacher),('FUSION_scores',fusion),('PERMUTED_predictions',p)]:outputs[mode+'_'+k]=v
            rows.append(row);path=run/'outputs'/f"{task['task_id']}.npz";np.savez_compressed(path,**outputs);records.append(dict(task_id=task['task_id'],path=str(path.relative_to(run)),sha256=sha(path)))
        result=summarize(rows,cfg);result.update(status='pending_independent_audit',run=str(run.relative_to(ROOT)),config=cfg,episodes=rows,actual_SVD_smoke=smoke_actual)
        write(run/'summary.json',result);write(run/'records.json',records);m['status']='completed_pending_audit';m['stages']['diagnosis'].update(status='completed',elapsed_seconds=time.monotonic()-started);write(run/'metadata.json',m)
        print(json.dumps({k:v for k,v in result.items() if k not in ['config','episodes']}),flush=True)
    except BaseException as e:
        m['status']='technical_failure';m['stages']['diagnosis'].update(status='failed',elapsed_seconds=time.monotonic()-started);m['failures'].append(dict(type=type(e).__name__,message=str(e)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args();prepare() if a.prepare else execute(a.run.resolve())
