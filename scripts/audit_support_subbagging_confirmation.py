"""Audit independent-episode fits, immutable provenance and scalar classification."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(l) for l in Path(p).read_text().splitlines()]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def tensor_hash(state):
    h=hashlib.sha256()
    for n in sorted(state):
        x=state[n].contiguous();h.update(n.encode());h.update(str(x.dtype).encode());h.update(x.numpy().tobytes())
    return h.hexdigest()


def probability(x):
    out=[]
    for row in x:
        v=[math.exp(float(a-max(row))) for a in row];s=math.fsum(v);out.append([a/s for a in v])
    return np.array(out)


def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');r=read(run/'results.json');cfg=m['config'];tasks=read(run/'tasks.json')
    rs=rows(run/'full_conditions.jsonl');assert len(rs)==48 and len(tasks)==len(r['episodes'])==8
    assert m['stages']['smoke']['completed_fits']==4 and m['stages']['full']['status']=='completed'
    assert sha(run/'tasks.json')==m['tasks_sha256'] and sha(run/'images.json')==m['images_sha256']
    assert sha(ROOT/cfg['weights'])==cfg['weights_sha256'] and sha(ROOT/cfg['development_result'])==m['development_result_sha256']
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    manifests={}
    for d,p in m['sources'].items():
        folder=ROOT/'datasets'/p['disk'];assert sha(folder/'novel.json')==p['index_sha256']
        assert sha(folder/cfg['manifest'])==p['manifest_sha256'];manifests[d]=read(folder/cfg['manifest'])
    for im in read(run/'images.json').values():assert sha(im['path'])==im['sha256']
    truth=np.repeat(np.arange(5),15);accuracy=[];maxerror=0.
    for t,e in zip(tasks,r['episodes']):
        assert t['task_id']==e['task_id'] and t['episode_id'] in [100,101]
        assert t['assignments']==manifests[t['dataset']]['episodes'][t['episode_id']]
        ids=[i for split in ['support','query'] for row in t['assignments'][split] for i in row];assert len(ids)==len(set(ids))==100
        logits={};common=None
        for row in [x for x in rs if x['task_id']==t['task_id']]:
            condition=row['condition'];num=int(condition.rsplit('_',1)[1]);subset=condition.startswith('subset')
            train=[i for i in range(25) if not subset or i%5!=num];expected_seed=t['episode_id']+(0 if subset else 1000000*num)
            assert row['training_support_indices']==train and row['actual_training_images']==len(train)
            assert row['initialization_seed']==expected_seed and row['optimizer_seed']==expected_seed+100000000
            assert row['steps']==100 and row['original_logit_scale']==4 and not row['SDR']
            assert row['fresh_model_and_optimizers'] and row['frozen_parameters_exact']
            assert not row['query_labels_passed_to_model'] and not row['query_images_passed_to_training']
            if subset:assert set(train).isdisjoint(row['held_support_indices'])
            assert sha(run/row['adapters'])==row['adapters_sha256'] and sha(run/row['output'])==row['output_sha256']
            cp=torch.load(run/row['adapters'],map_location='cpu',weights_only=True)
            assert tensor_hash(cp['initial'])==row['initial_adapters_sha256'] and tensor_hash(cp['trained'])==row['trained_adapters_sha256']
            changed=[n for n in cp['initial'] if not torch.equal(cp['initial'][n],cp['trained'][n])]
            assert 'prompt_learner.ctx' in changed
            assert any('image_encoder' in n and 'lora_' in n for n in changed)
            assert any('text_encoder' in n and 'lora_' in n for n in changed)
            if subset or num==0:
                if common is None:common=row['initial_adapters_sha256']
                assert common==row['initial_adapters_sha256']
            with np.load(run/row['output']) as f:
                logits[condition]=f['query_logits'].astype(float);assert f['held_logits'].shape==(5,5)
            assert logits[condition].shape==(75,5) and np.isfinite(logits[condition]).all()
            assert row['peak_GPU_reserved_bytes']<=5*1024**3
        assert len(logits)==6
        full=np.stack([probability(logits[f'full_{i}']) for i in range(3)])
        subset=np.stack([probability(logits[f'subset_{i}']) for i in range(3)])
        scores={'primary':subset.sum(0)/3,'full_seed0':full[0],'full_seed_ensemble':full.sum(0)/3,
                'duplicate_subset':subset[0],'secondary_mean_logits':np.stack([logits[f'subset_{i}'] for i in range(3)]).sum(0)/3}
        for i in range(3):scores[f'full_member{i}']=full[i];scores[f'subset_member{i}']=subset[i]
        path=run/(t['task_id']+'_scores.npz');assert sha(path)==e['scores_sha256'];acc={}
        with np.load(path) as stored:
            for name,x in scores.items():
                maxerror=max(maxerror,float(np.max(np.abs(x-stored[name]))));np.testing.assert_allclose(x,stored[name],atol=1e-12,rtol=0)
                np.testing.assert_array_equal(x.argmax(1),stored[name].argmax(1))
                acc[name]=100*sum(int(np.argmax(row))==int(y) for row,y in zip(x,truth))/75
                assert abs(acc[name]-e['accuracy'][name])<1e-10
        for kind in ['full','subset']:
            acc[kind+'_mean_member']=math.fsum(acc[f'{kind}_member{i}'] for i in range(3))/3
            assert abs(acc[kind+'_mean_member']-e['accuracy'][kind+'_mean_member'])<1e-10
        accuracy.append(acc)
    rng=np.random.default_rng(2090);groups={};draws={}
    for d in cfg['datasets']:
        ids=np.array([i for i,e in enumerate(r['episodes']) if e['dataset']==d]);groups[d]=ids;draws[d]=rng.choice(ids,(4000,2),replace=True)
    groups['macro']=np.arange(8);draws['macro']=np.hstack(list(draws.values()))
    for ref,c in r['comparisons'].items():
        x=np.array([a['primary']-a[ref] for a in accuracy])
        for d,ids in groups.items():
            assert abs(x[ids].mean()-c[d]['mean'])<1e-10
            np.testing.assert_allclose(np.percentile(x[draws[d]].mean(1),[2.5,97.5]),c[d]['paired95'],atol=1e-10,rtol=0)
    gates={}
    for ref,threshold in [('full_seed0',1),('full_seed_ensemble',1),('subset_mean_member',.5)]:
        v=r['comparisons'][ref]['macro'];gates['beats_'+ref]=v['mean']>=threshold and v['paired95'][0]>0
    c=r['comparisons']['full_seed0'];gates['positive_domains']=sum(c[d]['mean']>0 for d in cfg['datasets'])>=2
    gates['worst_domain']=min(c[d]['mean'] for d in cfg['datasets'])>=-1
    assert gates==r['gate_components'] and all(gates.values())==r['continue_gate_met']
    gpu=sum(s['elapsed_seconds'] for s in m['stages'].values());assert gpu<=2700
    duration=time.monotonic()-start;assert duration+m['CPU_prepare_seconds']+r['CPU_summary_seconds']<120
    out={'status':'passed','all48initial_and_trained_checkpoint_hashes_verified':True,'same_original_support_and_query_assignments':True,
         'independent_scalar_probability_max_error':maxerror,'classifications_statistics_and_gates_recomputed':True,
         'imported_baseline_preserved':True,'GPU_seconds':gpu,'CPU_audit_seconds':duration,'command':[sys.executable,*sys.argv]}
    (run/'audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();audit(a.run.resolve())
