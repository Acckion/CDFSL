"""Independent full-Gram centering and eigensystem ridge replay."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(path):return json.loads(Path(path).read_text())
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def centered(gram,n=25):
    return gram-gram[:,:n].mean(1)[:,None]-gram[:n].mean(0)[None,:]+gram[:n,:n].mean()
def scaled(gram,n=25):
    k=centered(gram,n);variance=sum(k[i,i] for i in range(n))/n;assert variance>1e-12
    return k/variance
def full_kernels(a,v):
    x=np.asarray(a,dtype=float);x/=np.sqrt(np.einsum('nd,nd->n',x,x))[:,None]
    y=np.asarray(v,dtype=float);y/=np.sqrt(np.einsum('nd,nd->n',y,y))[:,None]
    ka=scaled(x@x.T);kv=scaled(y@y.T);kx=scaled(ka*kv);kaa=scaled(ka*ka);kvv=scaled(kv*kv)
    blocks={'A':ka,'V':kv,'X':kx,'AA':kaa,'VV':kvv}
    identity=scaled(np.eye(len(x)))
    models=dict(A_only=ka,V_only=kv,ADD=(ka+kv)/2,ADD_scaled=(ka+kv)/3,ADD_NOISE=(ka+kv+identity)/3,CROSS=(ka+kv+kx)/3,
                SELF_A=(ka+kv+kaa)/3,SELF_V=(ka+kv+kvv)/3,SELF_AVG=(ka+kv+(kaa+kvv)/2)/3)
    return models,blocks
def predict(gram):
    eigenvalues,eigenbasis=np.linalg.eigh((gram[:25,:25]+gram[:25,:25].T)/2)
    targets=np.eye(5)[np.repeat(np.arange(5),5)]-.2
    coefficients=eigenbasis@((eigenbasis.T@targets)/(eigenvalues+1)[:,None])
    return gram[:,:25]@coefficients+.2


def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='completed_pending_audit'
    used=m['CPU_prepare_seconds']+m.get('CPU_registration_amendment_seconds',0)+m['stages']['diagnosis']['elapsed_seconds'];remaining=min(120,270-used);assert remaining>0
    def timeout(*_):raise TimeoutError('Registered crossview audit cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    try:
        for path,h in m['source_hashes'].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
        for path,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h
        source=ROOT/cfg['source_run']
        for path,h in m['parent_hashes'].items():assert sha(source/path)==h
        assert sha(run/'tasks.json')==m['tasks_sha256'];tasks=read(run/'tasks.json');records=read(run/'records.json');summary=read(run/'summary.json')
        assert len(tasks)==len(records)==len(summary['episodes'])==80;maximum=0.;truth=np.repeat(np.arange(5),15)
        for ti,(task,record,row) in enumerate(zip(tasks,records,summary['episodes'])):
            assert task['task_id']==record['task_id']==row['task_id'];assert sha(run/record['output'])==record['sha256'];assert sha(task['cached']['output'])==task['cached']['output_sha256']
            provenance=m['source_provenance'][task['dataset']];folder=ROOT/'datasets'/provenance['disk']
            assert sha(folder/'novel.json')==provenance['index_sha256'] and sha(folder/'episodes_5shot_seed0.json')==provenance['manifest_sha256']
            with np.load(task['cached']['output']) as z:a=z['adapted_F'].copy()
            with np.load(source/'features'/f"{task['task_id']}.npz") as z:v=z['V'].copy()
            models,blocks=full_kernels(a.copy(),v.copy());scores={key:predict(value)[25:] for key,value in models.items()}
            for seed in cfg['pairing_control']['seeds']:
                rng=np.random.default_rng(np.random.SeedSequence([seed,ti]));p=np.arange(100)
                for c in range(5):p[5*c:5*c+5]=rng.permutation(np.arange(5*c,5*c+5))
                assert p[:25].tolist()==record['support_permutations'][str(seed)]
                shuffled=v[p]
                for c in range(5):np.testing.assert_allclose(shuffled[c*5:c*5+5].astype(float).mean(0),v[c*5:c*5+5].astype(float).mean(0),atol=1e-10,rtol=0)
                sm,_=full_kernels(a.copy(),shuffled.copy())
                for key in ['A_only','V_only']:np.testing.assert_allclose(predict(sm[key])[25:],scores[key],atol=1e-8,rtol=0)
                for key in ['ADD','CROSS']:scores[f'shuffle_{seed}_{key}']=predict(sm[key])[25:]
            with np.load(source/'scores'/f"{task['task_id']}.npz") as old:
                scores.update(native=old['native'].copy(),J_V_ridge=old['J_V_ridge'].copy())
                np.testing.assert_allclose(scores['V_only'],old['V_ridge'],atol=1e-8,rtol=0)
            with np.load(run/record['output']) as actual:
                for key,block in blocks.items():
                    error=float(np.max(abs(block[:,:25]-actual['block_'+key]))/max(1.,np.max(abs(block))));maximum=max(maximum,error);assert error<=1e-8
                    assert np.linalg.eigvalsh(block[:25,:25]).min()>=-1e-8 and abs(np.trace(block[:25,:25])-25)<=1e-8
                counts={}
                for key,value in scores.items():
                    error=float(np.max(abs(value-actual[key])));maximum=max(maximum,error);assert error<=1e-8
                    prediction=value.argmax(1);assert prediction.tolist()==row['predictions'][key];counts[key]=int(sum(prediction==truth))
                for key in ['ADD','CROSS']:counts['shuffle_'+key+'_mean']=sum(counts[f'shuffle_{seed}_{key}'] for seed in cfg['pairing_control']['seeds'])/5
                assert counts==row['correct_counts']
        selected=[r for r in summary['episodes'] if r['episode_id'] in cfg['analysis_episode_ids']]
        assert len(selected)==72;draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,18,(4000,4,18))
        def check(obj,fn):
            counts=np.array([[round(5*fn(r)) for r in selected if r['dataset']==d] for d in cfg['datasets']],int)
            boot=np.stack([counts[i][draws[:,i]].mean(1) for i in range(4)],1).mean(1)*100/375
            assert abs(obj['mean_pp']-counts.mean()*100/375)<=1e-12
            np.testing.assert_allclose(obj['CI95_pp'],np.quantile(boot,[.025,.975]),atol=1e-12,rtol=0)
            assert obj['by_dataset_pp']=={d:float(counts[i].mean()*100/375) for i,d in enumerate(cfg['datasets'])}
        for key,obj in summary['accuracy'].items():check(obj,lambda r:r['correct_counts'][key])
        for key,obj in summary['comparisons'].items():check(obj,lambda r:r['correct_counts']['CROSS']-r['correct_counts'][key])
        check(summary['pairing_difference_of_differences'],lambda r:(r['correct_counts']['CROSS']-r['correct_counts']['ADD'])-(r['correct_counts']['shuffle_CROSS_mean']-r['correct_counts']['shuffle_ADD_mean']))
        gates={};g=cfg['utility_gates']
        for ref,delta in summary['comparisons'].items():
            threshold=g['CROSS_minus_native_min_pp'] if ref=='native' else g['CROSS_minus_each_late_additive_self_control_min_pp']
            gates['gain_'+ref]=delta['mean_pp']>=threshold;gates['CI_'+ref]=delta['CI95_pp'][0]>0
        values=list(summary['comparisons']['native']['by_dataset_pp'].values());gates['positive_domains']=sum(v>0 for v in values)>=g['positive_domains_vs_native_min'];gates['worst_domain']=min(values)>=g['worst_domain_vs_native_min_pp']
        assert gates==summary['utility_gates'] and all(gates.values())==summary['continue_gate_met']
        pair=summary['pairing_difference_of_differences'];g=cfg['pairing_diagnostic_gate'];assert (pair['mean_pp']>=g['difference_of_differences_min_pp'] and pair['CI95_pp'][0]>0)==summary['instance_pairing_diagnostic_passed']
        smoke=read(run/'smoke.json');assert smoke['status']=='passed' and len(smoke['real_feature_checks'])==4
        result=dict(status='passed',CPU_seconds=time.monotonic()-start,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],
                    maximum_kernel_or_score_error=maximum,independent_full_Gram_eigensystem_replay=True,
                    all80_task_predictions_and_withinclass_permutations_verified=True,allpaired_intervals_and_gates_verified=True,
                    baseline_preserved=True,GPU_seconds=0)
        assert used+result['CPU_seconds']<=270;write(run/'audit.json',result);m.update(status='completed_audited',audit=result);write(run/'metadata.json',m)
        summary.update(status='completed_audited',audit=result,git_commit=m['git_commit'],source_hashes=m['source_hashes'],source_provenance=m['source_provenance']);write(run/'summary.json',summary)
        curated=copy.deepcopy(summary)
        for row in curated['episodes']:row.pop('predictions')
        curated['full_prediction_record']=str(run/'summary.json');write(ROOT/'experiments/results/crossview_interaction_20261019.json',curated);print(json.dumps(result),flush=True)
    except BaseException as error:
        write(run/'audit_failure.json',dict(type=type(error).__name__,message=str(error),CPU_seconds=time.monotonic()-start));raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);audit(parser.parse_args().run.resolve())
