"""Rebuild actual Adam steps and matched-norm counterfactual directions independently."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import time
import numpy as np
from PIL import Image
import torch
from optimizer_direction import candidates

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**22),b''):h.update(b)
    return h.hexdigest()


def independent_match(q,d,a):
    radius=np.linalg.norm(a)
    if radius==0:return np.zeros_like(a)
    length=np.linalg.norm(q)
    if length==0:return a.copy()
    axis=q/length;parallel=axis@d;perp=d-parallel*axis
    disc=radius**2-perp@perp
    if disc<0:return a.copy()
    length_new=np.sqrt(disc)-parallel
    if length_new<0:return a.copy()
    return length_new*axis+d


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path);args=parser.parse_args();run=args.run.resolve();begin=time.monotonic()
    m=read(run/'metadata.json');cfg=m['config'];torch.set_num_threads(2)
    def timeout(*_):raise TimeoutError('Fixed180second CPU audit cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,180)
    assert m['stages']['smoke']['status']==m['stages']['full']['status']=='completed'
    assert m['stages']['smoke']['completed_fits']==4 and m['stages']['full']['completed_fits']==8
    assert m['stages']['smoke']['completed_tasks']==2 and m['stages']['full']['completed_tasks']==8
    assert sum(s['elapsed_seconds'] for s in m['stages'].values())<=900
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==h==sha(run/Path(p).name)
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(run/'tasks.json')==m['tasks_sha256'] and sha(run/'images.json')==m['images_sha256']
    parent=ROOT/cfg['parent'];assert sha(parent/'metadata.json')==m['parent_metadata_sha256'] and sha(parent/'audit.json')==m['parent_audit_sha256']
    tasks={t['task_id']:t for t in read(run/'tasks.json')};images=read(run/'images.json')
    for item in images.values():
        assert sha(item['path'])==item['sha256']
        with Image.open(item['path']) as image:image.verify()
    records=[];max_error=0.;max_reconstruction=0.;min_coverage=1.;unit=lambda v:v/np.linalg.norm(v)
    for stage in ['smoke','full']:
        rs=[json.loads(s) for s in (run/(stage+'_tasks.jsonl')).read_text().splitlines()]
        for r in rs:
            assert sha(run/r['output'])==r['output_sha256']
            assert r['trained_adapters_replay_bitexact'] and r['frozen_native_parameters_unchanged'] and r['parameters_unchanged_after_probe'] and r['no_assigned_gradients']
            assert not r['original_query_observations_used'] and r['new_method_fits']==0 and r['peak_GPU_reserved_bytes']<=5*1024**3
            if stage=='smoke':
                fd=r['finite_difference'];assert fd['absolute_error']<=max(.0002,.01*fd['exact'])
            with np.load(run/r['output']) as z:
                data={k:z[k].copy() for k in ['before','after','native_gradient','moment','denominator','decay']}
                gA=z['gradient_A'].copy();gB=z['gradient_B'].copy();gC=z['gradient_C'].copy()
                assert all(v.shape==(1476608,) and np.isfinite(v).all() for v in [*data.values(),gA,gB,gC])
                if stage=='full':
                    old=tasks[r['task_id']]['cached'];archive=torch.load(old['adapters'],map_location='cpu',weights_only=True)
                    expected=np.concatenate([archive['trained'][item['name']].double().numpy().ravel() for item in r['parameter_metadata']]);np.testing.assert_array_equal(data['after'],expected)
                    with np.load(old['output']) as zz:np.testing.assert_array_equal(z['native_support_logits'],zz['native_logits'][:25])
            result,checks=candidates(data,r['parameter_metadata']);actual=data['before']-data['after'];expected={c:actual.copy() for c in cfg['conditions']}
            rng=np.random.default_rng(2162);offset=0;groups={'image':[],'text':[]};reconstructed=actual.copy()
            for item in r['parameter_metadata']:
                n=int(np.prod(item['shape']));sl=slice(offset,offset+n);offset+=n
                if item['kind']=='SGD':
                    assert item['parameter_dtype']=='torch.float16'
                    for c in cfg['conditions']:np.testing.assert_array_equal(result[c][sl],actual[sl])
                    continue
                assert item['step']==r['steps'] and item['parameter_dtype']=='torch.float32'
                d=item['lr']*item['weight_decay']*data['before'][sl];np.testing.assert_allclose(d,data['decay'][sl],atol=1e-18)
                moment=data['moment'][sl];denom=data['denominator'][sl];assert (denom>0).all()
                qs={'moment_tensor':moment,'permuted_denominator':moment/denom[rng.permutation(n)],'current_gradient':data['native_gradient'][sl]}
                for c,q in qs.items():expected[c][sl]=independent_match(q,d,actual[sl]);np.testing.assert_allclose(np.linalg.norm(expected[c][sl]),np.linalg.norm(actual[sl]),atol=1e-11)
                reconstructed[sl]=item['lr']*moment/denom+d
                groups['image' if item['name'].startswith('image_encoder.') else 'text'].extend(range(sl.start,sl.stop))
            for ids in groups.values():
                ids=np.array(ids);expected['moment_modality'][ids]=independent_match(data['moment'][ids],data['decay'][ids],actual[ids])
            ix=np.array(groups['image']+groups['text']);error=float(np.linalg.norm(reconstructed[ix]-actual[ix])/np.linalg.norm(actual[ix]));max_reconstruction=max(max_reconstruction,error);assert error<.005
            min_coverage=min(min_coverage,checks['primary_nonfallback_LoRA_energy_fraction'])
            metrics={};modality={}
            for c in cfg['conditions']:
                err=float(np.linalg.norm(result[c]-expected[c])/np.linalg.norm(expected[c]));max_error=max(max_error,err);assert err<1e-8
                quality=float(.5*(unit(expected[c])@unit(gB)+unit(expected[c])@unit(gC)));metrics[c]=quality
                assert abs(quality-r['metrics'][c]['heldout_descent_cosine'])<1e-10
                modality[c]={name:float(.5*(unit(expected[c][ids])@unit(gB[ids])+unit(expected[c][ids])@unit(gC[ids]))) for name,ids in groups.items()}
            if stage=='full':records.append(dict(task_id=r['task_id'],dataset=r['dataset'],episode_id=r['episode_id'],heldout_descent_cosine=metrics,modality_partial_cosine=modality,
                                               primary_coverage=checks['primary_nonfallback_LoRA_energy_fraction'],LoRA_reconstruction_error=error))
    records.sort(key=lambda r:(cfg['datasets'].index(r['dataset']),r['episode_id']))
    means={c:float(np.mean([r['heldout_descent_cosine'][c] for r in records])) for c in cfg['conditions']}
    by={d:{c:float(np.mean([r['heldout_descent_cosine'][c] for r in records if r['dataset']==d])) for c in cfg['conditions']} for d in cfg['datasets']}
    rng=np.random.default_rng(cfg['statistics']['seed']);draw=rng.integers(0,2,(4000,4,2));comparisons={}
    for c in cfg['conditions'][1:]:
        values=np.array([r['heldout_descent_cosine']['moment_tensor']-r['heldout_descent_cosine'][c] for r in records]).reshape(4,2)
        comparisons[c]=dict(mean_delta=float(values.mean()),CI95=np.quantile(values[np.arange(4)[None,:,None],draw].mean((1,2)),[.025,.975]).tolist(),per_episode=values.ravel().tolist())
    g=cfg['gates_all_required'];a=comparisons['actual'];b=comparisons['permuted_denominator'];gains=[v['moment_tensor']-v['actual'] for v in by.values()]
    gates=dict(primary_above_actual=a['mean_delta']>=g['primary_minus_actual_min_cosine'] and a['CI95'][0]>0,primary_above_permuted=b['mean_delta']>=g['primary_minus_permuted_min_cosine'] and b['CI95'][0]>0,
               two_positive_domains=sum(v>0 for v in gains)>=g['minimum_positive_domains_vs_actual'],worst_domain=min(gains)>=g['worst_domain_delta_vs_actual_min'],
               positive_descent=means['moment_tensor']>0,coverage=min_coverage>=g['minimum_primary_nonfallback_LoRA_energy_fraction'])
    summary=dict(status='audited',run=str(run.relative_to(ROOT)),config=cfg,per_episode=records,macro_descent_cosine=means,by_dataset=by,comparisons=comparisons,gates=gates,continue_gate_passed=all(gates.values()),
                 GPU_seconds=sum(s['elapsed_seconds'] for s in m['stages'].values()),formal_baseline_replay_fits=8,smoke_fits=4,new_method_fits=0,original_query_observations_used=False)
    write(run/'summary.json',summary)
    audit=dict(status='passed',CPU_seconds=time.monotonic()-begin,all_inputs_parent_and_imported_hashes_verified=True,raw_support_images_verified=len(images),all_full_native_states_reproduced=True,
               independent_counterfactual_max_relative_error=max_error,maximum_LoRA_step_reconstruction_relative_error=max_reconstruction,minimum_primary_nonfallback_energy=min_coverage,
               summary_sha256=sha(run/'summary.json'))
    write(run/'audit.json',audit);m['status']='completed_audited';m['audit_sha256']=sha(run/'audit.json');write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({k:summary[k] for k in ['macro_descent_cosine','comparisons','gates','continue_gate_passed','GPU_seconds']}),flush=True)


if __name__=='__main__':main()
