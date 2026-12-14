"""Cache-only decision-use audit; policy construction never receives labels."""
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
from run_kd_readout_replication import ROOT,read,write,sha,timer

CONFIG=ROOT/'experiments/configs/candidate_pair_execution.json'


def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]


def normalize(z):
    z=np.array(z,float);z-=z.mean(1,keepdims=True)
    return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)


def policies(native,second):
    pair=np.argsort(-native,axis=1,kind='stable')[:,:2]
    a,b=pair[:,0],pair[:,1];ii=np.arange(len(a))
    mean=normalize(native)+normalize(second)
    return pair,dict(full=second.argmax(1),pair=np.where(second[ii,b]>second[ii,a],b,a),
        mean=mean.argmax(1),mean_pair=np.where(mean[ii,b]>mean[ii,a],b,a))


def smoke():
    n=np.tile(np.array([2.,1.,0.,-1.,-2.]),(4,1))
    s=np.array([[1.,0.,3.,-2.,-3.],[0.,3.,2.,-2.,-3.],[2.,2.,1.,-2.,-3.],[0.,0.,0.,0.,0.]])
    p,pred=policies(n,s)
    np.testing.assert_array_equal(p,np.tile([0,1],(4,1)))
    np.testing.assert_array_equal(pred['pair'],[0,1,0,0])
    np.testing.assert_array_equal(pred['full'],[2,1,0,0])
    _,same=policies(n,n);np.testing.assert_array_equal(same['pair'],n.argmax(1));np.testing.assert_array_equal(same['mean'],n.argmax(1))
    # Identical scores with two different hypothetical labels exhibit both gain and loss.
    assert pred['pair'][0]==0 and pred['full'][0]!=0
    assert pred['full'][0]==2 and pred['pair'][0]!=2
    for k in pred:
        np.testing.assert_array_equal(policies(n[:1],s[:1])[1][k],pred[k][:1])
    return dict(status='passed',outside_pair_rescue_and_loss_checked=True,conservative_ties_checked=True,
        duplicate_native_checked=True,query_batch_independence_checked=True,scope='Synthetic scores,not measured results')


def prepare():
    started=time.monotonic();timer(120);assert os.environ['CUDA_VISIBLE_DEVICES']==''
    cfg=read(CONFIG);paths={k:ROOT/cfg[k] for k in ['binding_run','conditional_run','seed_run','teacher_run']}
    metas={k:read(p/'metadata.json') for k,p in paths.items()}
    for k,m in metas.items():
        assert m['status']=='completed_audited' and sha(paths[k]/'audit.json')==m['audit_sha256']
        assert read(paths[k]/'audit.json')['status']=='passed'
    tasks=read(paths['binding_run']/'tasks.json');assert len(tasks)==8
    taskmaps={k:{t['task_id']:t for t in read(p/'tasks.json')} for k,p in paths.items()}
    cr={(r['task_id'],r['condition']):r for r in rows(paths['conditional_run']/'full_conditions.jsonl')}
    br={r['task_id']:r for r in rows(paths['binding_run']/'full_conditions.jsonl')}
    sr={r['task_id']:r for r in rows(paths['seed_run']/'full_conditions.jsonl') if r['condition']=='new_seed'}
    inputs=[];parents=[p/f for p in paths.values() for f in ['metadata.json','audit.json','tasks.json']]
    for t in tasks:
        tid=t['task_id'];assert t['episode_id'] in [2,3]
        for tm in taskmaps.values():
            for key in ['dataset','episode_id','class_names','image_keys','assignments']:assert t[key]==tm[tid][key]
        items={'native':dict(path=t['cached']['output'],sha256=t['cached']['output_sha256'],key='native_logits')}
        for c,arm in [('original','unprojected_conditional'),('confidence','confidence_compensation')]:
            r=cr[tid,arm];items[c]=dict(path=str(paths['conditional_run']/r['output']),sha256=r['output_sha256'],key='logits')
            assert r['steps']==100
        r=br[tid];assert r['steps']==100
        items['shuffle']=dict(path=str(paths['binding_run']/r['output']),sha256=r['output_sha256'],key='logits')
        r=sr[tid];assert r['steps']==100 and r['initialization_seed']==t['episode_id']+104729 and r['optimizer_seed']==100000000+t['episode_id']+104729
        items['seed']=dict(path=str(paths['seed_run']/r['output']),sha256=r['output_sha256'],key='logits')
        tr='scores/'+tid+'.npz';items['teacher']=dict(path=str(paths['teacher_run']/tr),sha256=metas['teacher_run']['artifacts'][tr],key='folds4')
        for c,item in items.items():
            assert sha(item['path'])==item['sha256'];parents.append(Path(item['path']))
            with np.load(item['path']) as z:
                x=z[item['key']];assert x.shape==((5,100,5) if c=='teacher' else (100,5)) and np.isfinite(x).all()
        inputs.append(dict(task_id=tid,items=items))
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_candidate_pair_execution');run.mkdir()
    sources=['scripts/candidate_pair_execution.py','scripts/audit_candidate_pair_execution.py','scripts/run_kd_readout_replication.py',str(CONFIG.relative_to(ROOT)),
        'docs/EXPERIMENT_RULES.md','docs/literature/decision_execution_gap_20261021.json']
    for name in sources:
        dest=run/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
    for name,obj in [('tasks.json',tasks),('inputs.json',inputs),('smoke.json',smoke())]:write(run/name,obj)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    ref=metas['conditional_run']
    m=dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in sources},parent_hashes={str(p):sha(p) for p in parents},
        artifacts={p:sha(run/p) for p in ['tasks.json','inputs.json','smoke.json']},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,
        environment={k:os.environ[k] for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        weights_sha256=ref['weights_sha256'],imported_source_sha256=ref['imported_source_sha256'],source_provenance=ref['source_provenance'],
        CPU_prepare_seconds=time.monotonic()-started,GPU_seconds=0,command=[sys.executable,*sys.argv],failures=[])
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(run=str(run.relative_to(ROOT)),status='registered',CPU_prepare_seconds=m['CPU_prepare_seconds']),flush=True)


def check(run,m):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/'source'/p)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifacts'].items():assert sha(run/p)==h


def analyze(run):
    started=time.monotonic();timer(180);assert os.environ['CUDA_VISIBLE_DEVICES']==''
    m=read(run/'metadata.json');assert m['status']=='registered';check(run,m)
    cfg=m['config'];ii={r['task_id']:r for r in read(run/'inputs.json')};episodes=[];outputs=[]
    out=run/'outputs';out.mkdir()
    truth=np.arange(75)//15
    for t in read(run/'tasks.json'):
        tid=t['task_id'];data={}
        for c,item in ii[tid]['items'].items():
            with np.load(item['path']) as z:data[c]=z[item['key']].astype(float)
        n=data['native'][25:];pair=np.argsort(-n,axis=1,kind='stable')[:,:2];a,b=pair[:,0],pair[:,1];idx=np.arange(75)
        pref_b=data['teacher'][:,25:][np.arange(5)[:,None],idx[None],b[None]]>data['teacher'][:,25:][np.arange(5)[:,None],idx[None],a[None]]
        groups=np.where(pref_b.all(0),1,np.where((~pref_b).all(0),0,2))
        teacher_pair=np.where(pref_b,b[None],a[None])
        teacher_refs={k:[] for k in ['full','pair','mean','mean_pair']}
        for fold in data['teacher'][:,25:]:
            for k,v in policies(n,fold)[1].items():teacher_refs[k].append(int((v==truth).sum()))
        counts={'native':int((a==truth).sum())}
        decomposition={};predictions={'native':a};summaries={}
        for c in ['original','shuffle','confidence','seed']:
            s=data[c][25:];p,pp=policies(n,s);np.testing.assert_array_equal(p,pair)
            full,restricted=pp['full'],pp['pair'];nativegood=a==truth;fullgood=full==truth;pairgood=restricted==truth
            breaks=nativegood&~fullgood;outside=(full!=a)&(full!=b);strict=s[idx,full]>np.maximum(s[idx,a],s[idx,b])
            parts=dict(runnerup_wins=int(np.sum(breaks&(full==b))),outside_pair_keeps_native=int(np.sum(breaks&outside&(restricted==a))),outside_pair_selects_runnerup=int(np.sum(breaks&outside&(restricted==b))))
            assert sum(parts.values())==int(breaks.sum())
            parts.update(full_breaks=int(breaks.sum()),strict_outside_pair_rescues=int(np.sum(breaks&outside&(restricted==a)&strict)),
                outside_pair_tie_rescues=int(np.sum(breaks&outside&(restricted==a)&~strict)),
                pair_rescues_full=int(np.sum(pairgood&~fullgood)),pair_breaks_full=int(np.sum(fullgood&~pairgood)),
                full_corrections_lost_outside_pair=int(np.sum(~nativegood&fullgood&~pairgood&(truth!=b))),
                full_corrections_lost_pair_tie=int(np.sum(~nativegood&fullgood&~pairgood&(truth==b))),
                pair_student_score_ties=int(np.sum(s[idx,a]==s[idx,b])))
            decomposition[c]=parts
            for policy,pred in pp.items():
                key=c+'__'+policy;predictions[key]=pred;counts[key]=int((pred==truth).sum())
            summaries[c]={str(g):dict(n=int(np.sum(groups==g)),pair_flips_to_runnerup=int(np.sum((groups==g)&(restricted==b))),
                flip_corrects_native=int(np.sum((groups==g)&(restricted==b)&(truth==b))),
                flip_breaks_native=int(np.sum((groups==g)&(restricted==b)&(truth==a)))) for g in range(3)}
        path=out/(tid+'.npz');np.savez_compressed(path,pair=pair,teacher_pair=teacher_pair,teacher_vote_groups=groups,**predictions)
        outputs.append(dict(task_id=tid,path=str(path.relative_to(run)),sha256=sha(path)))
        episodes.append(dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],counts=counts,
            teacher_expected_pair_correct=float(np.mean(np.sum(teacher_pair==truth,axis=1))),teacher_expected_by_policy={k:float(np.mean(v)) for k,v in teacher_refs.items()},native_trueclass_in_pair=int(np.sum((truth==a)|(truth==b))),
            native_top1_ties=int(np.sum(n[idx,a]==n[idx,b])),decomposition=decomposition,teacher_vote_student_actions=summaries))
    names=list(episodes[0]['counts']);arrays={c:np.array([[e['counts'][c] for e in episodes if e['dataset']==d] for d in cfg['datasets']],float)*100/75 for c in names}
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(2,size=(8000,4,2))
    def stats(v):
        boot=np.stack([v[j][draws[:,j]].mean(1) for j in range(4)]).mean(0)
        return dict(mean_pp=float(v.mean()),descriptive_CI95_pp=np.quantile(boot,[.025,.975]).tolist(),by_dataset_pp={d:float(v[j].mean()) for j,d in enumerate(cfg['datasets'])})
    contrasts={'original_pair_minus_original_full_pp':arrays['original__pair']-arrays['original__full'],
        'original_pair_minus_native_pp':arrays['original__pair']-arrays['native'],
        'original_pair_minus_shuffle_pair_pp':arrays['original__pair']-arrays['shuffle__pair'],
        'original_pair_minus_seed_pair_pp':arrays['original__pair']-arrays['seed__pair']}
    extra={k:np.array([[e[k] for e in episodes if e['dataset']==d] for d in cfg['datasets']],float)*100/75 for k in ['teacher_expected_pair_correct','native_trueclass_in_pair']}
    factorial={c:{'scope_second':stats(arrays[c+'__pair']-arrays[c+'__full']),'scope_after_fusion':stats(arrays[c+'__mean_pair']-arrays[c+'__mean']),'interaction':stats((arrays[c+'__mean_pair']-arrays[c+'__mean'])-(arrays[c+'__pair']-arrays[c+'__full']))} for c in ['original','shuffle','confidence','seed']}
    teacher_ref_stats={k:stats(np.array([[e['teacher_expected_by_policy'][k] for e in episodes if e['dataset']==d] for d in cfg['datasets']],float)*100/75) for k in ['full','pair','mean','mean_pair']}
    summary=dict(status='completed_pending_audit',scope_fusion_factorial=factorial,teacher_reference_by_policy=teacher_ref_stats,accuracy={c:stats(v) for c,v in arrays.items()},primary={c:stats(v) for c,v in contrasts.items()},
        teacher_pair_reference=stats(extra['teacher_expected_pair_correct']),native_top2_oracle_coverage=stats(extra['native_trueclass_in_pair']),
        decomposition={c:{k:sum(e['decomposition'][c][k] for e in episodes) for k in episodes[0]['decomposition'][c]} for c in ['original','shuffle','confidence','seed']},
        episodes=episodes,data_role=cfg['data_role'],query_labels_in_policy=False,new_method_claim=False)
    write(run/'outputs.json',outputs);write(run/'summary.json',summary)
    m.update(status='completed_pending_audit',CPU_analysis_seconds=time.monotonic()-started,analysis_command=[sys.executable,*sys.argv],summary_sha256=sha(run/'summary.json'),outputs_sha256=sha(run/'outputs.json'))
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(status=m['status'],CPU_analysis_seconds=m['CPU_analysis_seconds']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    prepare() if a.prepare else analyze(a.run.resolve())
