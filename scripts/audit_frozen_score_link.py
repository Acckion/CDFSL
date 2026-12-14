"""Independent thin-SVD and physical zero-padding replay of score links."""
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
def direction(value):
    a=np.asarray(value,dtype=float);a=a-a.mean(axis=1)[:,None]
    return a/np.sqrt(np.einsum('nc,nc->n',a,a))[:,None]
def posterior(value):
    a=np.asarray(value,dtype=float)/10;a=a-a.max(axis=1)[:,None]
    e=np.exp(a);return e/e.sum(axis=1)[:,None]
def raw_independent(features):
    x=np.asarray(features,dtype=float);x=x/np.linalg.norm(x,axis=1,keepdims=True)
    labels=np.repeat(np.arange(5),5);mu=np.array([x[:25][labels==c].mean(0) for c in range(5)])
    r=x[:25]-mu[labels];floor=np.sum(r*r)/24
    _,s,v=np.linalg.svd(r,full_matrices=False)
    p_mu=mu.T/floor-v.T@((s*s/(floor*(s*s+floor)))[:,None]*(v@mu.T))
    weights=x.shape[1]*p_mu
    return x@weights-.5*np.einsum('cd,dc->c',mu,weights)[None,:]+np.log(.2)


def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='completed_pending_audit'
    remaining=min(cfg['budget']['CPU_audit_max_seconds'],300-m['CPU_prepare_seconds']-m['stages']['diagnosis']['elapsed_seconds'])
    assert remaining>0
    def timeout(*_):raise TimeoutError('Registered score-link audit cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    try:
        for path,expected in m['source_hashes'].items():assert sha(ROOT/path)==expected==sha(run/Path(path).name)
        for path,expected in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==expected
        source=ROOT/cfg['source_run']
        for path,expected in m['parent_hashes'].items():assert sha(source/path)==expected
        assert sha(run/'tasks.json')==m['tasks_sha256'];tasks=read(run/'tasks.json');records=read(run/'records.json');s=read(run/'summary.json')
        assert len(tasks)==len(records)==len(s['episodes'])==80
        max_error=0.;pad_error=0.;combined={b:{} for b in ['V','F0']};truth=np.repeat(np.arange(5),15)
        for task,record,row in zip(tasks,records,s['episodes']):
            assert task['task_id']==record['task_id']==row['task_id'];assert sha(run/record['output'])==record['sha256']
            assert sha(task['cached']['output'])==task['cached']['output_sha256']
            provenance=m['source_provenance'][task['dataset']];folder=ROOT/'datasets'/provenance['disk']
            assert sha(folder/'novel.json')==provenance['index_sha256']
            assert sha(folder/'episodes_5shot_seed0.json')==provenance['manifest_sha256']
            with np.load(task['cached']['output']) as z:frozen=z['frozen_F'].copy();native=z['native_logits'].copy()
            with np.load(source/'features'/f"{task['task_id']}.npz") as z:visual=z['V'].copy()
            with np.load(run/record['output']) as actual:
                for bank,x in [('V',visual),('F0',frozen)]:
                    raw=raw_independent(x);padded=raw_independent(np.pad(x,((0,0),(0,x.shape[1]))))
                    identity=2*(raw-np.log(.2))+np.log(.2)
                    pe=float(np.max(abs(padded-identity))/max(1.,np.max(abs(identity))));pad_error=max(pad_error,pe);assert pe<=1e-8
                    relative=float(np.max(abs(raw-actual[bank+'_raw']))/max(1.,np.max(abs(raw))))
                    max_error=max(max_error,relative);assert relative<=1e-8
                    prob=posterior(raw);padded_prob=posterior(padded);hard=np.eye(5)[raw.argmax(1)]
                    score={name:(direction(native)+direction(value))/2 for name,value in [('probability',prob),('logit',raw),('hard',hard),('padded_probability',padded_prob),('padded_logit',padded)]}
                    for name,value in score.items():
                        key='J_'+bank+'_'+name;err=float(np.max(abs(value[25:]-actual[key])));max_error=max(max_error,err);assert err<=1e-8
                        prediction=value[25:].argmax(1);assert prediction.tolist()==row['predictions'][key];assert int(sum(prediction==truth))==row['correct_counts'][key]
                    for value in [prob,padded,padded_prob,hard]:np.testing.assert_array_equal(value.argmax(1),raw.argmax(1))
                    geo=dict(max_probability=prob.max(1),zero_entries=np.sum(prob==0,axis=1),
                             probability_logit_cosine=np.sum(direction(prob)*direction(raw),axis=1),
                             probability_hard_cosine=np.sum(direction(prob)*direction(hard),axis=1),
                             probability_hard_fusion_agreement=score['probability'].argmax(1)==score['hard'].argmax(1),
                             padding_probability_flips=score['probability'].argmax(1)!=score['padded_probability'].argmax(1),
                             padding_logit_flips=score['logit'].argmax(1)!=score['padded_logit'].argmax(1))
                    for name,value in geo.items():
                        np.testing.assert_allclose(value,actual[bank+'_geometry_'+name],atol=1e-8,rtol=0)
                        if task['episode_id'] in cfg['analysis_episode_ids']:combined[bank].setdefault(name,[]).extend(value[25:].tolist())
                with np.load(source/'scores'/f"{task['task_id']}.npz") as old:
                    for name in ['native','J_V_ridge','J_F0_ridge']:
                        np.testing.assert_array_equal(actual[name],old[name]);pred=old[name].argmax(1)
                        assert pred.tolist()==row['predictions'][name] and int(sum(pred==truth))==row['correct_counts'][name]
        rows=[r for r in s['episodes'] if r['episode_id'] in cfg['analysis_episode_ids']]
        draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,18,(4000,4,18))
        def check(obj,left,right=None):
            counts=np.array([[r['correct_counts'][left]-(r['correct_counts'][right] if right else 0)
                              for r in rows if r['dataset']==d] for d in cfg['datasets']],int)
            samples=np.stack([counts[i][draws[:,i]].mean(1) for i in range(4)],1).mean(1)*100/75
            assert abs(obj['mean_pp']-counts.mean()*100/75)<=1e-12
            np.testing.assert_allclose(obj['CI95_pp'],np.quantile(samples,[.025,.975]),atol=1e-12,rtol=0)
            assert obj['by_dataset_pp']=={d:float(counts[i].mean()*100/75) for i,d in enumerate(cfg['datasets'])}
        for key,obj in s['accuracy'].items():check(obj,key)
        for key,obj in s['comparisons'].items():check(obj,'J_V_logit',key)
        for bank,data in combined.items():
            expected={key:float(np.mean(value)) for key,value in data.items() if key not in ['max_probability','zero_entries']}
            expected.update(probability_at_least_099_fraction=float(np.mean(np.asarray(data['max_probability'])>=.99)),
                            mean_max_probability=float(np.mean(data['max_probability'])),
                            zeroentry_fraction=float(np.sum(data['zero_entries'])/27000))
            for key,value in expected.items():assert abs(value-s['geometry'][bank][key])<=1e-8
        delta=s['comparisons']['J_V_probability'];geom=s['geometry']['V'];g=cfg['mechanism_gates']
        mechanism=dict(link_gain=delta['mean_pp']>=g['V_logit_minus_probability_min_pp'],link_CI=delta['CI95_pp'][0]>0,
                       positive_domains=sum(v>0 for v in delta['by_dataset_pp'].values())>=g['positive_domains_min'],
                       saturation=geom['probability_at_least_099_fraction']>=g['V_probability_at_least_099_fraction_min'],
                       hard_agreement=geom['probability_hard_fusion_agreement']>=g['V_probability_hard_fusion_agreement_min'])
        utility={};g=cfg['utility_gates']
        for ref,threshold in [('native',g['gain_over_native_min_pp']),('J_V_ridge',g['gain_over_J_V_ridge_min_pp']),('J_F0_logit',g['gain_over_J_F0_logit_min_pp'])]:
            utility['gain_'+ref]=s['comparisons'][ref]['mean_pp']>=threshold;utility['CI_'+ref]=s['comparisons'][ref]['CI95_pp'][0]>0
        values=list(s['comparisons']['native']['by_dataset_pp'].values());utility['positive_domains']=sum(v>0 for v in values)>=g['positive_domains_vs_native_min'];utility['worst_domain']=min(values)>=g['worst_domain_vs_native_min_pp']
        assert mechanism==s['mechanism_gates'] and utility==s['utility_gates']
        assert all(mechanism.values())==s['mechanism_passed'] and all(utility.values())==s['utility_passed']
        assert (all(mechanism.values()) and all(utility.values()))==s['continue_gate_met']
        assert read(run/'smoke.json')['status']=='passed'
        result=dict(status='passed',CPU_seconds=time.monotonic()-start,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],
                    independent_SVD_and_scores_max_error=max_error,actual_zero_padding_max_relative_error=pad_error,
                    all80_predictions_geometry_and_bootstraps_replayed=True,baseline_preserved=True,GPU_seconds=0)
        assert result['CPU_seconds']+m['CPU_prepare_seconds']+m['stages']['diagnosis']['elapsed_seconds']<=300
        write(run/'audit.json',result);m.update(status='completed_audited',audit=result);write(run/'metadata.json',m)
        s.update(status='completed_audited',audit=result,git_commit=m['git_commit'],source_hashes=m['source_hashes'],source_provenance=m['source_provenance'])
        write(run/'summary.json',s);curated=copy.deepcopy(s)
        for row in curated['episodes']:row.pop('predictions')
        curated['full_prediction_record']=str(run/'summary.json');write(ROOT/'experiments/results/frozen_score_link_20261019.json',curated)
        print(json.dumps(result),flush=True)
    except BaseException as error:
        write(run/'audit_failure.json',dict(type=type(error).__name__,message=str(error),CPU_seconds=time.monotonic()-start));raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);audit(parser.parse_args().run.resolve())
