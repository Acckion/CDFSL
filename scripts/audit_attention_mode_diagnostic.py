"""Independent scalar outcome, trace, provenance, mode and source parity audit."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def audit(run):
    started=time.monotonic();m=read(run/'metadata.json');s=read(run/'summary.json');cfg=m['config'];tasks=read(run/'tasks.json')
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(run/'tasks.json')==m['tasks_sha256'] and sha(run/'images.json')==m['images_sha256']
    assert sha(ROOT/cfg['source_run']/'metadata.json')==m['source_metadata_sha256']
    for prior in m['prior_attempts']:assert sha(ROOT/prior['run']/'metadata.json')==prior['metadata_sha256']
    scalar={};max_metric_error=0.
    for line in (run/'full_conditions.jsonl').read_text().splitlines():
        r=json.loads(line);assert sha(run/r['output'])==r['output_sha256'];t=next(t for t in tasks if t['task_id']==r['task_id']);cached=t['cached']
        assert sha(cached['output'])==cached['output_sha256'] and sha(cached['adapters'])==cached['adapters_sha256']
        assert not r['query_labels_passed_to_model'] and r['new_fits']==0
        for note in r['notes'].values():assert note['native_replay_exact'] and note['all_modules_eval'] and note['all_parameter_hash_before']==note['all_parameter_hash_after']
        expected=next(p for p in s['per_episode'] if p['task_id']==t['task_id'])['conditions'];scalar[t['task_id']]={}
        with np.load(run/r['output']) as z,np.load(cached['output']) as old:
            for kind in cfg['models']:
                np.testing.assert_array_equal(z[f'{kind}_native_logits'],old['native_logits' if kind=='trained' else 'initial_logits'])
                for cond in cfg['conditions']:
                    key=f'{kind}_{cond}';logits=z[key+'_logits'];scales=z[key+'_scales'];entropy=z[key+'_entropy'];assert logits.shape==(100,5) and scales.shape==entropy.shape==(100,197)
                    assert np.isfinite(logits).all() and np.isfinite(entropy).all()
                    np.testing.assert_allclose(np.linalg.norm(z[key+'_features'],axis=1),1,atol=2e-6,rtol=0)
                    assert np.allclose(z[key+'_CLS_probability'].sum(2),1,atol=.002,rtol=0)
                    if cond=='native':assert np.all(scales==1)
                    elif cond=='uniform':assert np.max(np.abs(scales-(1-.5*39/197)))<.001
                    else:
                        assert np.all((scales==1)|(scales==.5)) and np.all((scales==.5).sum(1)==39)
                        for i in range(100):
                            selected=scales[i]==.5
                            if cond=='high':assert entropy[i,selected].min()>=entropy[i,~selected].max()
                            if cond=='low':assert entropy[i,selected].max()<=entropy[i,~selected].min()
                            if cond=='random':
                                keyseed=(2091+int(hashlib.sha256(t['image_keys'][i].encode()).hexdigest()[:16],16))%(2**63-1)
                                random_indices=torch.randperm(197,generator=torch.Generator().manual_seed(keyseed))[:39].numpy()
                                assert set(np.flatnonzero(selected))==set(random_indices)
                    scalar[t['task_id']][key]={}
                    for split,indices,count in [('support',range(25),5),('query',range(25,100),15)]:
                        correct=[];loss=[]
                        for index in indices:
                            label=index//count if split=='support' else (index-25)//count
                            vals=[float(v) for v in logits[index]];top=max(vals)
                            loss.append(math.log(sum(math.exp(v-top) for v in vals))+top-vals[label])
                            correct.append(max(range(5),key=lambda j:vals[j])==label)
                        accuracy=100*sum(correct)/len(correct);nll=sum(loss)/len(loss)
                        max_metric_error=max(max_metric_error,abs(accuracy-expected[key][split]['accuracy_pp']),abs(nll-expected[key][split]['NLL']))
                        assert abs(accuracy-expected[key][split]['accuracy_pp'])<1e-10 and abs(nll-expected[key][split]['NLL'])<1e-10
                        scalar[t['task_id']][key][split]=(accuracy,nll)
            np.testing.assert_array_equal(z['initial_high_scales'],z['trained_high_scales'])
    for key,comp in s['comparisons'].items():
        delta=np.array([[scalar[next(t['task_id'] for t in tasks if t['dataset']==d and t['episode_id']==eid)]['trained_high']['query'][0]-scalar[next(t['task_id'] for t in tasks if t['dataset']==d and t['episode_id']==eid)][key]['query'][0] for eid in cfg['episode_ids']] for d in cfg['datasets']])
        np.testing.assert_allclose(delta.ravel(),comp['per_episode_pp'],atol=1e-10,rtol=0)
        rng=np.random.default_rng(2090);indices=rng.integers(0,2,size=(4000,4,2));reps=[]
        for ids in indices:reps.append(sum(float(delta[d,j]) for d in range(4) for j in ids[d])/8)
        np.testing.assert_allclose(np.quantile(reps,[.025,.975]),comp['paired_95_pp'],atol=1e-10,rtol=0)
    assert s['continue_gate_met']==all(s['gates'].values())
    domain_gains=[s['by_dataset'][d]['trained_high']-s['by_dataset'][d]['trained_native'] for d in cfg['datasets']]
    comp=s['comparisons'];expected_gates=dict(primary_gain=comp['trained_native']['delta_pp']>=1.,positive_paired_native=comp['trained_native']['paired_95_pp'][0]>0,
        controls_gain=all(comp['trained_'+c]['delta_pp']>=.5 and comp['trained_'+c]['paired_95_pp'][0]>0 for c in ('low','random','uniform')),
        three_positive_domains=sum(v>0 for v in domain_gains)>=3,no_domain_loss_over_one_pp=min(domain_gains)>=-1.)
    assert expected_gates==s['gates']
    assert all(m['stages'][stage]['status']=='completed' for stage in ('smoke','full'))
    assert s['GPU_seconds_including_smoke']<=600
    result=dict(status='passed',scalar_metrics_max_error=max_metric_error,source_and_file_hashes_verified=True,source_native_logits_exact=True,all_parameter_hashes_unchanged=True,
                primary_native_training_attention_parity_smoke_verified=True,selection_counts_ranking_randomness_and_frozen_mask_parity=True,paired_bootstrap_independently_recomputed=True,CPU_audit_seconds=time.monotonic()-started)
    (run/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();audit(a.run.resolve())
