"""Independent recomputation of cached-path statistics, controls and provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def audit(run):
    started=time.monotonic();meta=read(run/'metadata.json');result=read(run/'results.json');source=ROOT/meta['config']['source_run']
    assert meta['stages']['full']['status']=='completed'
    for p,h in meta['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in meta['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    tasks=read(run/'tasks.json');image_meta=read(source/'images.json');old_meta=read(source/'metadata.json')
    assert sha(source/'images.json')==old_meta['images_sha256']
    rows=[json.loads(l) for l in (run/'full_tasks.jsonl').read_text().splitlines()]
    labels=np.r_[np.repeat(np.arange(5),5),np.repeat(np.arange(5),15)]
    splits={'train':np.array([i for i in range(25) if i%5]),'audit':np.arange(0,25,5),'query':np.arange(25,100)}
    for task,row,episode in zip(tasks,rows,result['episodes']):
        assert task['task_id']==row['task_id']==episode['task_id']
        prov=meta['source_provenance'][task['dataset']];folder=ROOT/'datasets'/prov['disk']
        assert sha(folder/'novel.json')==prov['index_sha256'] and sha(folder/'episodes_5shot_seed0.json')==prov['manifest_sha256']
        for key in task['image_keys']:
            image=image_meta[key];assert sha(image['path'])==image['sha256']
        for key in ['prefix','adapters','output']:assert sha(source/task['cached'][key])==task['cached'][key+'_sha256']
        assert sha(run/row['output'])==row['output_sha256'] and sha(run/row['trace'])==row['trace_sha256']
        assert not row['trained_new_parameters'] and not row['labels_passed_to_model']
        with np.load(run/row['output']) as data:s={k:data[k] for k in data.files}
        with np.load(source/task['cached']['output']) as original:
            np.testing.assert_array_equal(s['base'],original['no_amplify']);np.testing.assert_array_equal(s['full'],original['full'])
        for a,b in [('zero','base'),('native_full','full'),('native_base','base')]:np.testing.assert_array_equal(s[a],s[b])
        s['value_random_mean']=sum(s[f'value_random_{seed}'].astype(np.float64) for seed in range(2091,2111))/20
        # Saved ensemble uses float32 averaging; accuracy can differ at exact ties.
        s['value_random_mean']=np.mean([s[f'value_random_{seed}'] for seed in range(2091,2111)],axis=0)
        for name,v in s.items():
            for split,ids in splits.items():
                z=v[ids].astype(float);y=labels[ids];maxv=z.max(1)
                nll=(np.log(np.exp(z-maxv[:,None]).sum(1))+maxv-z[np.arange(len(y)),y]).mean()
                expected=episode['metrics'][name][split]
                assert abs(expected['accuracy_pct']-100*np.mean(z.argmax(1)==y))<1e-10
                assert abs(expected['nll']-nll)<1e-10
        for split in splits:
            for metric in ['accuracy_pct','nll']:
                avg=sum(episode['metrics'][f'value_random_{seed}'][split][metric] for seed in range(2091,2111))/20
                assert abs(avg-episode['metrics']['mean_individual_random'][split][metric])<1e-10
        total=max(float(np.linalg.norm(s['full']-s['base'])),1e-12)
        for key,a,b in [('direct_attention_to_total_ratio','attention_only','base'),('residual_only_full_error_ratio','residual_only','full')]:
            assert abs(float(np.linalg.norm(s[a]-s[b]))/total-episode['path'][key])<1e-7
        with np.load(run/row['trace']) as t:
            assert np.max(t['attention_reconstruction_error'])==0
            for g in meta['config']['value_groups']:
                valid=t['valid_'+g]>0;target=t['target_'+g];actual=t['realized_'+g]
                assert np.all(actual[~valid]==0)
                assert np.max(np.abs(actual[valid]-target[valid])/target[valid],initial=0)<.005
        assert row['peak_GPU_reserved_bytes']<=5*1024**3
    rng=np.random.default_rng(2090);groups={};draws={}
    for d in meta['config']['datasets']:
        ids=np.array([i for i,e in enumerate(result['episodes']) if e['dataset']==d]);groups[d]=ids;draws[d]=rng.choice(ids,(4000,2),replace=True)
    groups['macro']=np.arange(8);draws['macro']=np.hstack(list(draws.values()))
    for key,comparisons in result['comparisons'].items():
        ref=key.removeprefix('value_high_minus_')
        for split in splits:
            for metric in ['accuracy_pct','nll']:
                values=np.array([e['metrics']['value_high'][split][metric]-e['metrics'][ref][split][metric] for e in result['episodes']])
                for d,ids in groups.items():
                    output=comparisons[split][metric][d]
                    assert abs(values[ids].mean()-output['mean'])<1e-10
                    np.testing.assert_allclose(np.percentile(values[draws[d]].mean(1),[2.5,97.5]),output['paired_95'],atol=1e-10,rtol=0)
    mechanism=sum(np.mean([result['episodes'][i]['path']['direct_attention_to_total_ratio'] for i in ids])<=.05 and np.mean([result['episodes'][i]['path']['residual_only_full_error_ratio'] for i in ids])<=.05 for d,ids in groups.items() if d!='macro')>=3
    assert mechanism==result['residual_mediation_gate_met']
    checks=[]
    for ref in ['value_uniform','mean_individual_random']:
        c=result['comparisons']['value_high_minus_'+ref];q=c['query']['accuracy_pct']
        checks += [q['macro']['mean']>=.5 and q['macro']['paired_95'][0]>0,
                   c['audit']['nll']['macro']['mean']<0,
                   sum(q[d]['mean']>0 for d in meta['config']['datasets'])>=2 and min(q[d]['mean'] for d in meta['config']['datasets'])>=-1]
    assert all(checks)==result['selector_continue_gate_met']
    gpu_seconds=sum(s['elapsed_seconds'] for s in meta['stages'].values())+sum(p['GPU_seconds'] for p in meta['prior_attempts'])
    assert gpu_seconds<=600
    out={'status':'passed','episodes':len(rows),'raw_predictions_metrics_and_bootstraps_recomputed':True,
         'data_source_and_checkpoint_hashes_verified':True,'native_and_cached_scores_exact':True,
         'delivered_mass_and_zero_controls_verified':True,'mechanism_and_selector_gates_rebuilt':True,
         'GPU_seconds_including_failed_smoke':gpu_seconds,'CPU_audit_seconds':time.monotonic()-started}
    (run/'audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();audit(a.run.resolve())
