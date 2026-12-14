"""Independently rebuild mask means, cosine contrasts and fixed continuation gates."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import time
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**22),b''):h.update(b)
    return h.hexdigest()
def unit(v):
    v=np.asarray(v,dtype=np.float64);return v/np.sqrt(np.einsum('i,i->',v,v))
def score(v,b,c):return float(np.einsum('i,i->',unit(v),(unit(b)+unit(c))/2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();run=a.run.resolve();begin=time.monotonic();m=read(run/'metadata.json');cfg=m['config']
    def timeout(*_):raise TimeoutError('Fixed180secondCPUauditcap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,180)
    assert m['stages']['smoke']['status']==m['stages']['full']['status']=='completed'
    assert m['stages']['smoke']['completed_tasks']==2 and m['stages']['full']['completed_tasks']==8
    assert sum(v['elapsed_seconds'] for v in m['stages'].values())<=900
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==h==sha(run/Path(p).name)
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    for key in ['tasks','images']:assert sha(run/(key+'.json'))==m[key+'_sha256']
    parent=ROOT/cfg['parent'];assert sha(parent/'metadata.json')==m['parent_metadata_sha256'] and sha(parent/'audit.json')==m['parent_audit_sha256']
    for item in read(run/'images.json').values():
        assert sha(item['path'])==item['sha256']
        with Image.open(item['path']) as im:im.verify()
    records=[];errmax=0.
    for stage in ['smoke','full']:
        for r in map(json.loads,(run/(stage+'_tasks.jsonl')).read_text().splitlines()):
            assert sha(run/r['output'])==r['output_sha256'] and not r['original_query_observations_used'] and r['new_fits']==0
            assert r['peak_GPU_reserved_bytes']<=5*1024**3 and r['checks']['parameters_unchanged'] and r['checks']['no_assigned_gradients'] and r['checks']['deterministic_repeat_bitexact']
            if stage=='smoke':assert r['checks']['native_wrapper_bitexact'] and r['checks']['eval_half_wrapper_bitexact']
            else:assert max(r['checks']['FP32_parent_'+k+'_relative_error'] for k in ['A','B','C'])<=.0002
            expected={}
            with np.load(run/r['output']) as z:
                b=z['eval_half_B'];c=z['eval_half_C'];assert b.shape==c.shape==(1476608,)
                for condition in cfg['conditions']:
                    draws=z[condition].astype('float64');assert draws.shape==(1 if condition in ['dropout_off','eval_half'] else (2 if stage=='smoke' else 8),1476608)
                    assert np.isfinite(draws).all();mean=draws.sum(0)/len(draws);quality=score(mean,b,c);expected[condition]=quality
                    errmax=max(errmax,abs(quality-r['metrics'][condition]['mean_gradient_quality']));assert errmax<1e-10
                    np.testing.assert_allclose([score(v,b,c) for v in draws],r['metrics'][condition]['individual_quality'],atol=1e-10)
                    if len(draws)>1:
                        half=len(draws)//2;f=draws[:half].mean(0);l=draws[half:].mean(0)
                        assert abs(score(f,b,c)-r['metrics'][condition]['first_half_quality'])<1e-10 and abs(score(l,b,c)-r['metrics'][condition]['last_half_quality'])<1e-10
                        assert abs(float(unit(f)@unit(l))-r['metrics'][condition]['half_split_cosine'])<1e-10
                        se=float(np.sqrt(np.sum((draws-mean)**2)/(len(draws)-1)/len(draws))/np.linalg.norm(mean))
                        assert abs(se-r['metrics'][condition]['MC_standard_error_relative_L2'])<1e-10
                cosine=float(unit(z['eval_half'][0])@unit(z['eval_float_A']));assert abs(cosine-r['precision']['half_vs_FP32_eval_A_cosine'])<1e-10
            if stage=='full':records.append(dict(task_id=r['task_id'],dataset=r['dataset'],episode_id=r['episode_id'],qualities=expected,native_first_half_quality=r['metrics']['native']['first_half_quality'],native_last_half_quality=r['metrics']['native']['last_half_quality'],native_split_cosine=r['metrics']['native']['half_split_cosine'],native_MCSE_relative=r['metrics']['native']['MC_standard_error_relative_L2'],precision=r['precision'],mean_losses={k:v['mean_loss'] for k,v in r['metrics'].items()}))
    records.sort(key=lambda r:(cfg['datasets'].index(r['dataset']),r['episode_id']))
    macro={k:float(np.mean([r['qualities'][k] for r in records])) for k in cfg['conditions']}
    by={d:{k:float(np.mean([r['qualities'][k] for r in records if r['dataset']==d])) for k in cfg['conditions']} for d in cfg['datasets']}
    rng=np.random.default_rng(cfg['statistics']['bootstrap_seed']);draw=rng.integers(0,2,(4000,4,2));contrasts={}
    pairs=[('eval_vs_native','eval_half','native'),('dropout_combined','dropout_off','native'),('legacy_deterministic','eval_half','dropout_off'),('image_dropout','image_dropout_off','native'),('text_dropout','text_dropout_off','native'),('legacy_stochastic','legacy_off','native')]
    for name,l,r in pairs:
        vals=np.array([v['qualities'][l]-v['qualities'][r] for v in records]).reshape(4,2)
        contrasts[name]=dict(mean_delta=float(vals.mean()),CI95=np.quantile(vals[np.arange(4)[None,:,None],draw].mean((1,2)),[.025,.975]).tolist(),per_episode=vals.ravel().tolist())
    g=cfg['gates_all_required'];x=contrasts['eval_vs_native'];gains=[v['eval_half']-v['native'] for v in by.values()]
    halfgaps=[float(np.mean([r['qualities']['eval_half']-r['native_'+h+'_half_quality'] for r in records])) for h in ['first','last']]
    split=float(np.mean([r['native_split_cosine'] for r in records]));precision=float(np.mean([r['precision']['half_vs_FP32_eval_A_cosine'] for r in records]))
    gates=dict(gap=x['mean_delta']>=g['eval_half_minus_native_mean_min_cosine'] and x['CI95'][0]>0,two_domains=sum(v>0 for v in gains)>=g['minimum_positive_domains'],worst_domain=min(gains)>=g['worst_domain_delta_min'],both_half_gaps=min(halfgaps)>=g['each_native_half_mean_macro_gap_min'],MC_split_stability=split>=g['minimum_macro_native_half_split_cosine'],precision_concordance=precision>=g['minimum_macro_half_vs_FP32_eval_A_cosine'])
    summary=dict(status='audited',run=str(run.relative_to(ROOT)),config=cfg,per_episode=records,macro_quality=macro,by_dataset=by,contrasts=contrasts,half_macro_gaps=halfgaps,macro_native_split_cosine=split,macro_half_vs_FP32_eval_A_cosine=precision,gates=gates,continue_gate_passed=all(gates.values()),GPU_seconds=sum(v['elapsed_seconds'] for v in m['stages'].values()),new_fits=0,original_query_observations_used=False)
    write(run/'summary.json',summary);audit=dict(status='passed',CPU_seconds=time.monotonic()-begin,max_metric_absolute_error=errmax,all_hashes_verified=True,raw_support_registry_verified=True,independent_mask_mean_and_bootstrap_reconstruction=True)
    write(run/'audit.json',audit);m['status']='completed_audited';m['audit_sha256']=sha(run/'audit.json');m['summary_sha256']=sha(run/'summary.json');write(run/'metadata.json',m)
    print(json.dumps(dict(audit=audit,macro_quality=macro,contrasts=contrasts,gates=gates,continue_gate_passed=all(gates.values()),GPU_seconds=summary['GPU_seconds'])),flush=True)


if __name__=='__main__':main()
