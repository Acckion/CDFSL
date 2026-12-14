"""Preanalysis-registered controls to separate added information from ridge rescaling."""
import argparse
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from tangent_information import factors_kernel,unit_kernel
from layer_information import centered_kernel_ridge
from run_tangent_information_diagnostic import read,write

ROOT=Path(__file__).resolve().parents[1]


def run_controls(run):
    begin=time.monotonic();m=read(run/'metadata.json');s=read(run/'summary.json');registration=read(run/'scale_controls_registration.json');cfg=read(run/'tangent_information_scale_controls.json')
    assert hashlib.sha256((ROOT/'scripts/tangent_information_scale_controls.py').read_bytes()).hexdigest()==registration['script_sha256']
    tasks=read(run/'tasks.json');rows=[json.loads(l) for l in (run/'full_tasks.jsonl').read_text().splitlines()];ys=np.repeat(np.arange(5),5);yq=np.repeat(np.arange(5),15);results=[]
    ordered=[next(t for t in tasks if t['dataset']==d and t['episode_id']==eid) for d in m['config']['datasets'] for eid in m['config']['episode_ids']]
    def variance(k):return float(np.diag(k[:25,:25]).mean()-k[:25,:25].mean())
    for t in ordered:
        row=next(r for r in rows if r['task_id']==t['task_id'])
        with np.load(run/row['output']) as z:
            f=z['F'].astype(float);F=f@f.T;T=unit_kernel(factors_kernel(z['a'],z['delta'])[2]);vf,vt=variance(F),variance(T);assert vf>1e-20
            scale=(vf+vt)/(2*vf);ks=dict(Fscaled=F*scale,Fhalf=F*.5,Fquadratic=(F+unit_kernel(F*F))*.5)
            assert abs(variance(ks['Fscaled'])-variance((F+T)*.5))<1e-12
            scores={k:centered_kernel_ridge(v,ys,1.) for k,v in ks.items()};acc={k:float(100*np.mean(v[25:].argmax(1)==yq)) for k,v in scores.items()}
            # Independent dual formulation with explicit centering matrix and lstsq.
            H=np.eye(25)-np.ones((25,25))/25;Y=np.eye(5)[ys];ym=Y.mean(0)
            for name,k in ks.items():
                beta=np.linalg.lstsq(H@k[:25,:25]@H+np.eye(25),Y-ym,rcond=None)[0]
                cross=(k[:,:25]-k[:25,:25].mean(0,keepdims=True))@H
                np.testing.assert_allclose(cross@beta+ym,scores[name],atol=1e-10,rtol=0)
            results.append(dict(task_id=t['task_id'],dataset=t['dataset'],scale=scale,F_variance=vf,T_variance=vt,accuracy_pp=acc))
    rng=np.random.default_rng(2090);indices=np.concatenate([rng.choice(np.arange(d*20,(d+1)*20),(4000,20)) for d in range(4)],axis=1);comparisons={}
    primary={t['task_id']:t['accuracy_pp']['tangent'] for t in s['per_episode']}
    for key in ['Fscaled','Fhalf','Fquadratic']:
        delta=np.array([primary[r['task_id']]-r['accuracy_pp'][key] for r in results]);comparisons[key]=dict(delta_pp=float(delta.mean()),paired95=np.percentile(delta[indices].mean(1),[2.5,97.5]).tolist())
    gates={k:r['delta_pp']>=.5 and r['paired95'][0]>0 for k,r in comparisons.items()}
    result=dict(status='completed_independent_dual_replay_verified',config=cfg,per_episode=results,macro_accuracy_pp={k:float(np.mean([r['accuracy_pp'][k] for r in results])) for k in ['Fscaled','Fhalf','Fquadratic']},comparisons=comparisons,additional_gates=gates,
                original_gate=bool(s['continue_gate_met']),combined_gate=bool(s['continue_gate_met'] and all(gates.values())),CPU_seconds=time.monotonic()-begin,new_fits=0,new_GPU_seconds=0)
    write(run/'scale_control_summary.json',result);print(json.dumps({k:result[k] for k in ['macro_accuracy_pp','comparisons','additional_gates','original_gate','combined_gate']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();run_controls(a.run.resolve())
