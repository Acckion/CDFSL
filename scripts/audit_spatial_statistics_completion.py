"""Same independent audit with explicit two-phase resource accounting; formulas unchanged."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SEEDS=(2101,2102,2103)
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def independent_token_kernels(tokens,keys):
    t=np.asarray(tokens,np.float64);N,P,D=t.shape
    c=np.stack([image-image.mean(axis=0) for image in t])
    spatial=np.stack([image@image.T for image in c])
    channel=np.stack([image.T@image for image in c])
    def gram(x):
        vectors=x.reshape(N,-1);norm=np.sqrt(np.einsum('ij,ij->i',vectors,vectors))
        assert np.all(norm>1e-12);vectors=vectors/norm[:,None]
        return vectors@vectors.T
    result=dict(spatial=gram(spatial),channel=gram(channel),flat=gram(c),
                mean=gram(t.mean(axis=1)),diag=gram(np.diagonal(spatial,axis1=1,axis2=2)))
    result['flat_square']=result['flat']*result['flat']
    np.testing.assert_allclose(np.linalg.norm(spatial,axis=(1,2)),np.linalg.norm(channel,axis=(1,2)),atol=1e-9,rtol=0)
    for seed in SEEDS:
        values=[]
        for i,key in enumerate(keys):
            digest=hashlib.sha256((str(seed)+':'+key).encode()).digest()
            permutation=np.random.default_rng(int.from_bytes(digest[:8],'little')).permutation(P)
            values.append(spatial[i][np.ix_(permutation,permutation)])
        result['shuffle_'+str(seed)]=gram(np.stack(values))
    return result


def balanced(k,n):
    H=np.eye(n)-np.ones((n,n))/n;trace=float(np.trace(H@k[:n,:n]@H));assert trace>1e-10
    return k*n/trace


def solve(k,labels):
    n=len(labels);H=np.eye(n)-np.ones((n,n))/n
    cross=(k[:,:n]-k[:n,:n].mean(axis=0)[None,:])@H
    y=np.eye(5)[labels];mean=y.mean(axis=0)
    coefficient=np.linalg.lstsq(H@k[:n,:n]@H+np.eye(n),y-mean,rcond=None)[0]
    return cross@coefficient+mean


def independent_readouts(f,kernels,old,labels):
    n=len(labels);f=np.asarray(f,float);KF=f@f.T;F=balanced(KF,n)
    b=np.concatenate([np.asarray(old['adapted_'+key],float) for key in ['F','H','I','P8','P12']],axis=1)/np.sqrt(5)
    KB=b@b.T;matrices=dict(F_original=KF,F_balanced=F,B_original=KB,B_balanced=balanced(KB,n))
    for kind in ['spatial','mean','diag','channel','flat','flat_square',*['shuffle_'+str(seed) for seed in SEEDS]]:
        matrices[kind]=F/2+(balanced(kernels['frozen'][kind],n)+balanced(kernels['adapted'][kind],n))/4
    for state in ['frozen','adapted']:matrices['spatial_'+state+'_only']=F/2+balanced(kernels[state]['spatial'],n)/2
    scores={key:solve(matrix,labels) for key,matrix in matrices.items()}
    squared=np.maximum(np.sum(f*f,axis=1)[:,None]+np.sum(f*f,axis=1)[None,:]-2*KF,0)
    sigma=max(float(np.median(squared[:n,:n][~np.eye(n,dtype=bool)])),1e-6)
    scores['F_RBF']=solve(np.exp(-squared/(2*sigma)),labels)
    scores['shuffle_mean']=sum(scores['shuffle_'+str(seed)] for seed in SEEDS)/3
    return scores


def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');summary=read(run/'summary.json');cfg=m['config']
    remaining=900-sum(stage['elapsed_seconds'] for stage in m['CPU_stages'].values());assert remaining>0
    def timeout(*_):raise TimeoutError('Fixed900-second CPU summary/audit budget')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    try:
        for p,h in m['source_hashes'].items():assert sha(ROOT/p)==h==sha(run/Path(p).name)
        for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
        assert sha(run/'tasks.json')==m['tasks_sha256'] and sha(run/'images.json')==m['images_sha256']
        source=ROOT/cfg['source_run'];assert sha(source/'metadata.json')==m['source_metadata_sha256'] and sha(source/'audit.json')==m['source_audit_sha256']
        for item in read(run/'images.json').values():assert sha(item['path'])==item['sha256']
        for provenance in m['source_provenance'].values():
            folder=ROOT/'datasets'/provenance['disk'];assert sha(folder/'novel.json')==provenance['index_sha256']
            assert sha(folder/'episodes_5shot_seed0.json')==provenance['manifest_sha256']
        records=[json.loads(line) for line in (run/'full_tasks.jsonl').read_text().splitlines()];assert len(records)==80
        smoke=[json.loads(line) for line in (run/'smoke_tasks.jsonl').read_text().splitlines()];assert len(smoke)==4
        tasks={t['task_id']:t for t in read(run/'tasks.json')};per={r['task_id']:r for r in summary['per_episode']}
        labels=np.repeat(np.arange(5),5);yq=np.repeat(np.arange(5),15);maximum_kernel=0.;maximum_score=0.;ties=[];recomputed={}
        for record in records:
            task=tasks[record['task_id']];prior=task['cached'];expected_record=per[record['task_id']]
            assert sha(run/record['output'])==record['output_sha256'] and sha(prior['output'])==prior['output_sha256'] and sha(prior['adapters'])==prior['adapters_sha256']
            assert not record['query_labels_passed_to_model'] and record['new_neural_fits']==0
            for evidence in record['evidence'].values():assert evidence['all_parameter_hash_before']==evidence['all_parameter_hash_after'] and evidence['native_logits_and_global_features_exact']
            with np.load(run/record['output']) as z,np.load(prior['output']) as old,np.load(run/expected_record['scores']) as actual:
                assert sha(run/expected_record['scores'])==expected_record['scores_sha256'];kernels={}
                for state in ['frozen','adapted']:
                    tokens=z[state+'_tokens'];assert tokens.shape==(100,196,512)
                    np.testing.assert_allclose(np.linalg.norm(tokens,axis=2),1,atol=2e-6,rtol=0)
                    np.testing.assert_array_equal(z[state+'_F'],old[state+'_F'])
                    np.testing.assert_array_equal(z[state+'_logits'],old['initial_logits' if state=='frozen' else 'native_logits'])
                    kernels[state]=independent_token_kernels(tokens,task['image_keys'])
                    for name,k in kernels[state].items():
                        error=float(np.max(abs(k-z[state+'_kernel_'+name])));maximum_kernel=max(maximum_kernel,error);assert error<1e-9
                scores=independent_readouts(z['adapted_F'],kernels,old,labels);scores['native']=z['adapted_logits']
                accuracy={}
                for name,value in scores.items():
                    error=float(np.max(abs(value-actual[name])));maximum_score=max(maximum_score,error);assert error<1e-9,(record['task_id'],name,error)
                    changed=np.flatnonzero(value[25:].argmax(1)!=actual[name][25:].argmax(1))
                    for qi in changed:
                        gap=np.diff(np.sort(value[25+qi])[-2:])[0];original_gap=np.diff(np.sort(actual[name][25+qi])[-2:])[0]
                        assert max(gap,original_gap)<=1e-10
                        ties.append(dict(task_id=record['task_id'],method=name,query_index=int(qi),independent_gap=float(gap),stored_gap=float(original_gap)))
                    accuracy[name]=float(100*np.mean(actual[name][25:].argmax(1)==yq))
                    assert abs(accuracy[name]-expected_record['accuracy_pp'][name])<1e-10
                # An individual query must not depend on other query observations.
                for qi in [25,99]:
                    ids=np.r_[np.arange(25),qi]
                    single_k={state:{key:k[np.ix_(ids,ids)] for key,k in values.items()} for state,values in kernels.items()}
                    subset={key:old[key][ids] for key in old.files if key.startswith('adapted_')}
                    single=independent_readouts(z['adapted_F'][ids],single_k,subset,labels)
                    for name,value in single.items():np.testing.assert_allclose(value[-1],scores[name][qi],atol=1e-9,rtol=0)
                recomputed[record['task_id']]=accuracy
        ordered=[next(t['task_id'] for t in tasks.values() if t['dataset']==d and t['episode_id']==eid) for d in cfg['datasets'] for eid in cfg['episode_ids']]
        rng=np.random.default_rng(2090);ix=np.concatenate([rng.choice(np.arange(i*20,(i+1)*20),(4000,20)) for i in range(4)],axis=1);gates={}
        for ref,comparison in summary['comparisons'].items():
            delta=np.array([recomputed[tid]['spatial']-recomputed[tid][ref] for tid in ordered]);interval=np.percentile(delta[ix].mean(axis=1),[2.5,97.5])
            np.testing.assert_allclose(interval,comparison['paired95'],atol=1e-10,rtol=0);np.testing.assert_allclose(delta,comparison['per_episode_pp'],atol=1e-10,rtol=0)
            assert abs(delta.mean()-comparison['delta_pp'])<1e-10
            gates[ref]=bool(round(float(delta.mean()),12)>=(1 if ref in ['native','F_original','F_balanced'] else .5) and round(float(interval[0]),12)>0)
        for domain in cfg['datasets']:
            ids=[t['task_id'] for t in tasks.values() if t['dataset']==domain]
            for name in summary['macro_accuracy_pp']:assert abs(np.mean([recomputed[tid][name] for tid in ids])-summary['by_dataset'][domain][name])<1e-10
        for name,value in summary['macro_accuracy_pp'].items():assert abs(value-np.mean([acc[name] for acc in recomputed.values()]))<1e-10
        changes=[round(summary['by_dataset'][d]['spatial']-summary['by_dataset'][d]['native'],12) for d in cfg['datasets']]
        gates['positive_domains']=sum(v>0 for v in changes)>=2;gates['worst_domain']=min(changes)>=-1
        assert gates==summary['gates'] and all(gates.values())==summary['continue_gate_met'] and summary['GPU_seconds_including_smoke']<=m['resource_addendum']['total_GPU_cap_seconds']
        phases=m['resource_addendum']['extraction_phases']
        assert [p['completed_tasks'] for p in phases]==[77,3]
        assert [p['full_status'] for p in phases]==['failed','completed']
        assert [p['cap_seconds'] for p in phases]==[900,120]
        for phase in phases:
            source=Path(phase['run'])
            assert sha(source/'metadata.json')==phase['metadata_sha256']
            assert sha(source/'full_tasks.jsonl')==phase['records_sha256']
            assert phase['GPU_seconds']<=phase['cap_seconds']+1
        assert abs(sum(p['GPU_seconds'] for p in phases)-summary['GPU_seconds_including_smoke'])<1e-8
        for record in smoke:
            for evidence in record['evidence'].values():assert evidence['repeated_capture_exact']
        seconds=time.monotonic()-start;result=dict(status='passed',independent_token_kernel_max_error=maximum_kernel,independent_projected_SVD_score_max_error=maximum_score,
                all80_image_adapter_cache_lineages_and_native_replays_verified=True,inductive_single_query_readouts_verified=True,paired_statistics_and_fixed_gates_recomputed=True,
                near_tie_prediction_differences=ties,near_tie_policy='Declared before extraction: stored score argmax authoritative, replay differences require both gaps<=1e-10.',CPU_audit_seconds=seconds)
        write(run/'audit.json',result);m['CPU_stages']['audit']=dict(status='completed',elapsed_seconds=seconds,command=['python',*__import__('sys').argv]);m['status']='completed_audited';write(run/'metadata.json',m);print(json.dumps(result),flush=True)
    except BaseException as error:
        m['failures'].append(dict(stage='CPU_audit',type=type(error).__name__,message=str(error),elapsed_seconds=time.monotonic()-start));m['status']='audit_failed';write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);args=parser.parse_args();audit(args.run.resolve())
