"""Audit actual optimizer counts and re-solve ridge without the analysis helper."""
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
def adapter_hash(x):
    h=hashlib.sha256()
    for n in sorted(x):
        t=x[n].contiguous();h.update(n.encode());h.update(str(t.dtype).encode());h.update(t.numpy().tobytes())
    return h.hexdigest()


def audit(run):
    begin=time.monotonic();m=read(run/'metadata.json');s=read(run/'summary.json');cfg=m['config'];tasks=read(run/'tasks.json')
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(run/'tasks.json')==m['tasks_sha256'] and sha(run/'images.json')==m['images_sha256']
    assert sha(ROOT/cfg['source_run']/'metadata.json')==m['source_metadata_sha256']
    allrows=[json.loads(l) for l in (run/'full_conditions.jsonl').read_text().splitlines()];assert len(allrows)==26
    assert {r['condition'] for r in allrows}=={'prefix','tail','spread','joint'}
    for r in allrows:
        t=next(t for t in tasks if t['task_id']==r['task_id']);source=t['cached']
        for f in ['output','adapters','trajectory']:assert sha(run/r[f])==r[f+'_sha256']
        assert sha(source['adapters'])==source['adapters_sha256'] and sha(source['output'])==source['output_sha256']
        assert r['frozen_parameters_exact'] and r['source_initial_tensor_parity'] and not r['query_labels_passed_to_model'] and not r['query_images_used_for_training']
        assert r['training_support_indices']==list(range(25)) and r['steps']==100 and r['pause_steps']==20
        assert r['options']==source['options'] and not r['options']['use_sdr'] and r['options']['encoder']=='both'
        assert r['initialization_seed']==t['initialization_seed'] and r['optimizer_seed']==t['optimizer_seed']
        a=torch.load(run/r['adapters'],map_location='cpu',weights_only=True);original=torch.load(source['adapters'],map_location='cpu',weights_only=True)
        assert adapter_hash(a['initial'])==r['initial_adapters_sha256']==source['initial_adapters_sha256'];assert adapter_hash(a['trained'])==r['trained_adapters_sha256']
        for n in a['initial']:assert torch.equal(a['initial'][n],original['initial'][n])
        trace=read(run/r['trajectory']);condition=r['condition'];assert len(trace['trajectory'])==100
        for step,row in enumerate(trace['trajectory']):
            skip=(step<20 if condition=='prefix' else step>=80 if condition=='tail' else (step+1)%5==0 if condition=='spread' else False)
            assert row['step']==step and row['visual_update']==(not skip) and math.isfinite(row['loss'])
        expected=100 if condition=='joint' else 80
        assert trace['visual_update_steps']==expected and trace['text_update_steps']==trace['CoOp_update_steps']==100
        for n,count in trace['actual_lora_optimizer_steps'].items():assert count==(expected if n.startswith('image_encoder.') else 100)
        if condition=='joint':
            for n in a['trained']:assert torch.equal(a['trained'][n],original['trained'][n])
            with np.load(run/r['output']) as new,np.load(source['output']) as old:
                np.testing.assert_array_equal(new['logits'],old['native_logits']);np.testing.assert_array_equal(new['F'],old['adapted_F'])
    max_ridge=0.;scalar={};ys=np.repeat(np.arange(5),5);labels=np.r_[ys,np.repeat(np.arange(5),15)]
    with np.load(run/'ridge_scores.npz') as expected:
        for t in tasks:
            record=next(r for r in s['per_episode'] if r['task_id']==t['task_id']);scalar[t['task_id']]={}
            for c in ['baseline',*cfg['conditions']]:
                if c=='baseline':p=Path(t['cached']['output']);lk,fk='native_logits','adapted_F'
                else:p=run/next(r['output'] for r in allrows if r['task_id']==t['task_id'] and r['condition']==c);lk,fk='logits','F'
                with np.load(p) as z:
                    logits=z[lk];f=z[fk].astype(float);assert f.shape==(100,512) and logits.shape==(100,5)
                    mean=f[:25].mean(0);x=f[:25]-mean;y=np.eye(5)[ys];ym=y.mean(0)
                    U,D,Vt=np.linalg.svd(x,full_matrices=False);W=(Vt.T*(D/(D*D+1)))@U.T@(y-ym)
                    ridge=(f-mean)@W+ym;err=float(np.max(abs(ridge-expected[t['task_id']+'_'+c])));max_ridge=max(max_ridge,err);assert err<1e-10
                    for suffix,values in [('',logits),('ridge_',ridge)]:
                        for split,ids in [('support',range(25)),('query',range(25,100))]:
                            right=0;loss=0.
                            for i in ids:
                                vals=[float(v) for v in values[i]];top=max(vals);right+=max(range(5),key=lambda k:vals[k])==labels[i]
                                loss+=math.log(sum(math.exp(v-top) for v in vals))+top-vals[labels[i]]
                            metric=record['conditions'][c][suffix+split];acc=right/len(ids)*100
                            assert abs(acc-metric['accuracy_pp'])<1e-10 and abs(loss/len(ids)-metric['NLL'])<1e-10
                            if not suffix and split=='query':scalar[t['task_id']][c]=acc
    for c,comparison in s['comparisons'].items():
        delta=np.array([[scalar[next(t['task_id'] for t in tasks if t['dataset']==d and t['episode_id']==eid)]['prefix']-scalar[next(t['task_id'] for t in tasks if t['dataset']==d and t['episode_id']==eid)][c] for eid in cfg['episode_ids']] for d in cfg['datasets']])
        rng=np.random.default_rng(2090);ix=rng.integers(0,2,size=(4000,4,2));sample=[sum(float(delta[d,j]) for d in range(4) for j in ids[d])/8 for ids in ix]
        np.testing.assert_allclose(np.quantile(sample,[.025,.975]),comparison['paired_95_pp'],atol=1e-10,rtol=0);assert abs(delta.mean()-comparison['delta_pp'])<1e-10
    comparisons=s['comparisons'];gains=[s['by_dataset'][d]['prefix']-s['by_dataset'][d]['baseline'] for d in cfg['datasets']]
    gates=dict(baseline_gain=comparisons['baseline']['delta_pp']>=1 and comparisons['baseline']['paired_95_pp'][0]>0,matched_count_controls=all(comparisons[c]['delta_pp']>=.5 and comparisons[c]['paired_95_pp'][0]>0 for c in ['tail','spread']),two_positive_domains=sum(v>0 for v in gains)>=2,no_domain_loss_over_one_pp=min(gains)>=-1)
    assert gates==s['gates'] and all(gates.values())==s['continue_gate_met'] and s['GPU_seconds_including_smoke']<=900
    assert m['stages']['smoke']['status']=='completed' and m['stages']['smoke']['completed_fits']==8
    result=dict(status='passed',source_hashes_and_all26_adapter_archives=True,actual_visual80_text100_optimizer_counts=True,native100step_training_replay_exact_two_datasets=True,
                scalar_metrics_and_paired_statistics_recomputed=True,independent_SVD_ridge_max_error=max_ridge,CPU_audit_seconds=time.monotonic()-begin)
    (run/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();audit(a.run.resolve())
