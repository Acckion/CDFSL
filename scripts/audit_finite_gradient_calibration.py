"""Reconstruct support directions, all CE responses and gates independently."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
import compare_adaptation as base
from run_relation_teacher_signal_utility_native import read,write,rows,timer,check


def ce(raw,text):
    x=raw[25:].astype(np.float64);x=x/np.sqrt(np.sum(x*x,axis=1,keepdims=True));z=np.einsum('nd,kd->nk',x,text.astype(np.float64))*4;y=np.repeat(np.arange(5),15)
    return float(np.mean(torch.logsumexp(torch.from_numpy(z),dim=1).numpy()-z[np.arange(75),y]))


def audit(run):
    start=time.monotonic();timer(90);m=read(run/'metadata.json');assert m['status']=='computed_pending_audit';check(run,m);s=read(run/'summary.json');tasks=read(run/'tasks.json');rr={r['task_id']:r for r in rows(run/'full_records.jsonl')};directions=np.load(run/'locked_support_directions.npz');errors=[];reconstructed=[]
    for t in tasks:
        tid=t['task_id'];r=rr[tid];assert base.sha256(run/r['path'])==r['sha256'];assert r['support_only_directions'] and r['optimizer_steps']==0 and r['no_assigned_gradients'];assert r['peak_GPU_reserved_bytes']<=5*1024**3
        for precision in ['native','fp32']:
            a=r[precision];assert a['parameter_hash_before']==a['parameter_hash_after'] and a['zero_repeat_bitexact'] and a['all_parameters_exactly_restored']
        with np.load(t['H_source']['path']) as h,np.load(t['support_VJP']['path']) as b,np.load(t['query_evaluation']['path']) as q,np.load(run/r['path']) as z:
            vv=np.stack([h['parameter_support_gradient'],(b['parameter_plus']+b['parameter_minus'])/2,(b['parameter_plus']-b['parameter_minus'])/2]).astype(np.float64);vv/=np.linalg.norm(vv,axis=1,keepdims=True);np.testing.assert_array_equal(vv,directions[tid]);np.testing.assert_array_equal(vv,z['directions']);np.testing.assert_array_equal(z['native_raw_zero'],q['raw']);np.testing.assert_array_equal(z['text'],q['text'])
            state=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True)['trained'];theta=np.concatenate([state[a['name']].numpy().ravel() for a in r['parameter_metadata']]).astype(np.float64);np.testing.assert_array_equal(theta,z['theta']);np.testing.assert_allclose(np.linalg.norm(theta),r['factor_norm'],rtol=1e-14)
            np.testing.assert_allclose(z['fp32_batch_query_gradient'].astype(np.float64).sum(0),z['fp32_parameter_query_gradient'],rtol=0,atol=0)
            raw=z['fp32_raw_zero'][25:].astype(np.float64);text=z['text'].astype(np.float64);n=np.linalg.norm(raw,axis=1,keepdims=True);f=raw/n;logits=4*f@text.T;lse=torch.logsumexp(torch.from_numpy(logits),dim=1).numpy();prob=np.exp(logits-lse[:,None]);prob[np.arange(75),np.repeat(np.arange(5),15)]-=1;gf=(4/75)*prob@text;gr=(gf-np.sum(gf*f,axis=1,keepdims=True)*f)/n;np.testing.assert_allclose(gr,z['fp32_query_raw_gradient'],rtol=1e-10,atol=1e-14)
            for precision in ['native','fp32']:
                assert np.max(z[precision+'_displacement_errors'])<=.001;g=q['parameter_query_gradient'] if precision=='native' else z['fp32_parameter_query_gradient'];gn=np.sqrt(np.sum(g*g));l0=ce(z[precision+'_raw_zero'],z['text'])
                for j,name in enumerate(['H','C','B']):
                    pred=np.sum(g*vv[j]);pc=pred/gn
                    for k,rad in enumerate(m['config']['relative_radii']):
                        hstep=rad*r['factor_norm'];lp=ce(z[precision+'_raw_plus'][j,k],z['text']);lm=ce(z[precision+'_raw_minus'][j,k],z['text']);central=(lp-lm)/(2*hstep);descent=(lm-l0)/hstep;c=next(c for c in s['cases'] if c['task_id']==tid and c['precision']==precision and c['direction']==name and c['relative_radius']==rad);v=dict(loss_zero=l0,loss_plus=lp,loss_minus=lm,predicted_slope=pred,predicted_cosine=pc,central_slope=central,central_normalized_error=abs(central-pred)/gn,descent_slope=descent,descent_normalized_error=abs(descent+pred)/gn,even_response=(lp+lm-2*l0)/(2*hstep*gn))
                        for key,value in v.items():errors.append(abs(value-c[key]));assert np.isclose(value,c[key],rtol=1e-8,atol=1e-10),(tid,key,value,c[key])
                        assert c['eligible']==(abs(pc)>=.02);assert c['central_sign_correct']==(np.sign(central)==np.sign(pred));assert c['descent_sign_correct']==(np.sign(descent)==np.sign(-pred));reconstructed.append({**c,**v})
            if 'fp32_smoke_direct' in z:
                e=np.linalg.norm(z['fp32_smoke_direct'].astype(np.float64)-z['fp32_smoke_chain'])/np.linalg.norm(z['fp32_smoke_direct']);assert e<=.0002
    assert len(reconstructed)==96
    for precision in ['native','fp32']:
        for rad in m['config']['relative_radii']:
            group=[c for c in reconstructed if c['precision']==precision and c['relative_radius']==rad];eligible=[c for c in group if c['eligible']]
            for kind in ['central','descent']:
                er=np.array([c[kind+'_normalized_error'] for c in group]);med=float(np.median(er));p90=float(np.quantile(er,.9));sign=float(np.mean([c[kind+'_sign_correct'] for c in eligible])) if eligible else 0.;a=s['groups'][precision][str(rad)][kind];assert np.isclose(med,a['median_normalized_error']) and np.isclose(p90,a['p90_normalized_error']);assert sign==a['sign_agreement'];assert a['passed']==(med<=.02 and p90<=.1 and sign>=.8 and len(eligible)>=8)
    for precision in ['native','fp32']:
        for kind,label in [('central','central_calibration'),('descent','finite_descent')]:assert s[precision+'_'+label+'_passed']==all(v[kind]['passed'] for v in s['groups'][precision].values())
    total=sum(v['elapsed_seconds'] for v in m['stages'].values());assert total<=600
    a=dict(status='passed',tasks=8,finite_response_cases=96,support_only_directions_reconstructed=True,all_native_zero_raw_bitexact=True,all_restoration_and_direction_checks=True,independent_CE_and_raw_gradient_reconstruction=True,maximum_independent_scalar_difference=max(errors),GPU_seconds=total,peak_GPU_reserved_bytes=max(r['peak_GPU_reserved_bytes'] for r in rr.values()),CPU_seconds=time.monotonic()-start,command=[sys.executable,*sys.argv]);write(run/'audit.json',a);s['status']='completed_audited';write(run/'summary.json',s);m['status']='completed_audited';m['CPU_audit_seconds']=a['CPU_seconds'];write(run/'metadata.json',m);print(json.dumps(a),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);audit(p.parse_args().run.resolve())
