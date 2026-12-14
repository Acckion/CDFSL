"""Independently reconstruct source tasks, source-only readouts and paired class CIs."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,(float,int)) and not isinstance(a,bool):np.testing.assert_allclose(a,b,atol=1e-9,rtol=0)
    else:assert a==b
def rowunit(x):
    x=np.asarray(x,np.float64);return x/np.sqrt((x*x).sum(1,keepdims=True))
def scoreunit(x):
    x=np.asarray(x,np.float64);return rowunit(x-x.mean(1,keepdims=True))
def readout(features):
    x=rowunit(features);x=x-x[:25].mean(0);x/=np.sqrt((x[:25]*x[:25]).sum()/25)
    u,s,vt=np.linalg.svd(x[:25],full_matrices=False);labels=np.eye(5)[np.repeat(np.arange(5),5)]-.2
    return x@(vt.T@((s/(s*s+1))[:,None]*(u.T@labels)))+.2

def audit(run):
    started=time.monotonic();root=Path(__file__).resolve().parents[1];m=read(run/'metadata.json');cfg=m['config']
    assert m['status']=='completed_pending_audit'
    def timeout(*_):raise TimeoutError('Source opportunity independent audit cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_max_seconds'])
    for p,h in m['source_hashes'].items():assert sha(root/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    assert sha(run/'tasks.json')==m['tasks_sha256'] and sha(run/'cohorts.json')==m['cohorts_sha256']
    assert read(run/'smoke.json')['status']=='passed'
    source=root/cfg['source_run'];specs=read(source/'source_images.json');source_cohorts=read(run/'cohorts.json')
    with np.load(source/'source_features.npz') as z:banks={k:z[k].copy() for k in z.files}
    for k,v in banks.items():assert np.isfinite(v).all()
    tasks=read(run/'tasks.json');assert len(tasks)==224
    for si,split in enumerate(['train','validation']):
        spec=specs[split];shape=cfg['cohorts'][split];index=read(spec['index']);rr=[t for t in tasks if t['split']==split]
        pos=[]
        for name in spec['class_names']:
            ids=set(index['class_indices'][name]);rows=[j for j,sid in enumerate(spec['array_ids']) if sid in ids]
            assert len(rows)==shape['images_per_class'];pos.append(rows)
        anchor=[p[:4] for p in pos];eligible=[p[4:] for p in pos];all_anchor=set(sum(anchor,[]))
        xx=rowunit(banks[split+'_X']);centers=rowunit(np.stack([xx[p].mean(0) for p in anchor]));sim=centers@centers.T
        compare(anchor,source_cohorts[split]['anchors']);compare(eligible,source_cohorts[split]['eligible'])
        np.testing.assert_allclose(centers,source_cohorts[split]['centroids'],atol=1e-12,rtol=0)
        focal=np.repeat(np.arange(shape['classes']),shape['focal_repeats_per_class']);np.random.default_rng(np.random.SeedSequence([83631,si])).shuffle(focal)
        assert len(rr)==shape['paired_tasks']
        for task,expected_focal in zip(rr,focal):
            eid=task['episode_id'];f=int(expected_focal);assert task['focal_class']==f
            rng=np.random.default_rng(np.random.SeedSequence([83632,si,eid]));image_rows={c:rng.permutation(p)[:10].tolist() for c,p in enumerate(eligible)}
            others=[c for c in range(shape['classes']) if c!=f]
            uniform=np.random.default_rng(np.random.SeedSequence([83633,si,eid])).choice(others,4,replace=False).tolist()
            close=sorted(others,key=lambda c:(-sim[f,c],c))[:4];order=np.random.default_rng(np.random.SeedSequence([83634,si,eid])).permutation(5).tolist()
            assert order==task['local_order']
            for mode,competitors in [('uniform',uniform),('similar',close)]:
                classes=[([f]+competitors)[i] for i in order];ss=[image_rows[c][:5] for c in classes];qq=[image_rows[c][5:] for c in classes]
                value=dict(classes=classes,support=ss,query=qq,rows=sum(ss,[])+sum(qq,[]),focal_local=classes.index(f));compare(value,task[mode])
                flat=value['rows'];assert len(set(flat))==50 and not all_anchor&set(flat)
                hashes=[spec['image_sha256'][j] for j in flat];assert len(set(hashes))==50
                assert not set(hashes)&{spec['image_sha256'][j] for j in all_anchor}
            fi=task['uniform']['focal_local'];assert fi==task['similar']['focal_local']
            for splitname in ['support','query']:assert task['uniform'][splitname][fi]==task['similar'][splitname][fi]
    assert not set(specs['train']['class_names'])&set(specs['validation']['class_names'])
    result=read(run/'summary.json');rows=[];max_error=0.;counterfactuals=0;svds=0;truth=np.repeat(np.arange(5),5)
    for task,record,oldrow in zip(tasks,read(run/'records.json'),result['episodes']):
        assert record['task_id']==oldrow['task_id']==task['task_id'] and sha(run/record['path'])==record['sha256']
        split=task['split'];row={k:task[k] for k in ['task_id','split','episode_id','focal_class']}
        with np.load(run/record['path']) as stored:
            for mode in ['uniform','similar']:
                item=task[mode];b=readout(banks[split+'_X'][item['rows']]);t=readout(banks[split+'_T'][item['rows']]);svds+=2
                aa=scoreunit(b)[25:];tt=scoreunit(t)[25:];j=.5*(aa+tt);fi=np.arange(item['focal_local']*5,item['focal_local']*5+5);label=item['focal_local']
                for key,v in [('CLIP_scores',b),('DINO_scores',t),('FUSION_scores',j)]:
                    max_error=max(max_error,float(abs(v-stored[mode+'_'+key]).max()));np.testing.assert_allclose(v,stored[mode+'_'+key],atol=1e-9,rtol=0)
                predictions=[];ties=0
                for qi in fi:
                    a=tt[qi];winner=int(a.argmax());top=sorted(a,reverse=True);tie=top[0]==top[1];ties+=int(tie);rest=[k for k in range(5) if k!=winner];pred=[]
                    for permutation in itertools.permutations(rest):
                        v=a.copy()
                        if not tie:
                            for dest,origin in zip(rest,permutation):v[dest]=a[origin]
                        assert np.array_equal(np.sort(v),np.sort(a)) and v.argmax()==winner
                        pred.append(int((aa[qi]+v).argmax()));counterfactuals+=1
                    predictions.append(pred)
                p=np.array(predictions).T;np.testing.assert_array_equal(p,stored[mode+'_PERMUTED_predictions'])
                bp=b[25:].argmax(1);tp=t[25:].argmax(1);jp=j.argmax(1)
                row[mode]=dict(CLIP=int(sum(bp[fi]==label))*24,DINO=int(sum(tp[fi]==label))*24,FUSION=int(sum(jp[fi]==label))*24,PERMUTED=int(sum((p==label).ravel())),CLIP_full=int(sum(bp==truth))*24,DINO_full=int(sum(tp==truth))*24,FUSION_full=int(sum(jp==truth))*24,ties=ties)
        compare(row,oldrow);rows.append(row)
    assert counterfactuals==53760 and svds==896
    cohorts={}
    for si,split in enumerate(['train','validation']):
        rr=[r for r in rows if r['split']==split];shape=cfg['cohorts'][split];c=shape['classes'];rep=shape['focal_repeats_per_class']
        draws=np.random.default_rng(np.random.SeedSequence([83635,si])).integers(0,c,(4000,c))
        def stat(fn,queries=5):
            values=np.array([[fn(r) for r in rr if r['focal_class']==cl] for cl in range(c)],np.int64);assert values.shape==(c,rep)
            class_means=values.mean(1);boot=class_means[draws].mean(1)*100/(queries*24)
            return dict(mean_pp=float(values.mean()*100/(queries*24)),CI95_pp=np.quantile(boot,[.025,.975]).tolist())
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
        v=cohorts['validation']['deltas'][key];gates['validation_'+key+'_gain']=v['mean_pp']+1e-10>=threshold;gates['validation_'+key+'_CI']=v['CI95_pp'][0]>1e-10
    gates['train_similar_fusion_positive']=cohorts['train']['deltas']['similar_fusion_gain']['mean_pp']>1e-10
    gates['train_similar_nonwinner_available']=cohorts['train']['deltas']['similar_nonwinner_effect']['mean_pp']+1e-10>=.25
    compare(cohorts,result['cohorts']);compare(gates,result['gates']);assert all(gates.values())==result['continue_gate_met']
    elapsed=time.monotonic()-started;cpu=m['CPU_prepare_seconds']+m['stages']['diagnosis']['elapsed_seconds']+elapsed;assert cpu<=300
    report=dict(status='passed',paired_tasks=224,conditions=448,source_readout_SVDs=svds,counterfactual_vectors=counterfactuals,max_score_error=max_error,source_task_generation_replayed=True,
                anchor_support_query_disjoint=True,focal_and_shared_class_assignments_paired=True,independent_metrics_and_class_bootstrap=True,
                CPU_audit_seconds=elapsed,CPU_total_seconds=cpu,GPU_seconds=0,auditor_sha256=sha(Path(__file__)),command=[sys.executable,*sys.argv])
    write(run/'audit.json',report);m['status']='completed_audited';m['audit']=report;write(run/'metadata.json',m);result['status']='completed_audited';result['audit']=report;write(run/'summary.json',result)
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);audit(p.parse_args().run.resolve())
