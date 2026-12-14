"""Preanalysis diagnostic: distinguish image-specific sensitivity from fixed head weights."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from tangent_information import unit_kernel
from layer_information import centered_kernel_ridge
from run_tangent_information_diagnostic import read,write


def diagnose(run):
    started=time.monotonic();m=read(run/'metadata.json');s=read(run/'summary.json');reg=read(run/'marginal_control_registration.json')
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==reg['script_sha256']
    tasks=read(run/'tasks.json');rows=[json.loads(l) for l in (run/'full_tasks.jsonl').read_text().splitlines()];ys=np.repeat(np.arange(5),5);yq=np.repeat(np.arange(5),15);out=[]
    for domain in m['config']['datasets']:
        for eid in m['config']['episode_ids']:
            t=next(t for t in tasks if t['dataset']==domain and t['episode_id']==eid);row=next(r for r in rows if r['task_id']==t['task_id'])
            with np.load(run/row['output']) as z:
                a=z['a'].astype(float);d=z['delta'].astype(float);f=z['F'].astype(float);F=f@f.T
                G=np.stack([a[:,h]@a[:,h].T for h in range(12)])
                mu=d[:25].mean(0);mean_weights=np.square(mu).sum((0,2));energy_weights=np.square(d[:25]).sum((1,3)).mean(0)
                ks=dict(mean_sensitivity=(F+unit_kernel((G*mean_weights[:,None,None]).sum(0)))/2,mean_energy=(F+unit_kernel((G*energy_weights[:,None,None]).sum(0)))/2)
                accuracy={}
                for name,k in ks.items():
                    pred=centered_kernel_ridge(k,ys,1.);H=np.eye(25)-np.ones((25,25))/25;ym=np.eye(5)[ys].mean(0);coef=np.linalg.lstsq(H@k[:25,:25]@H+np.eye(25),np.eye(5)[ys]-ym,rcond=None)[0]
                    np.testing.assert_allclose((k[:,:25]-k[:25,:25].mean(0,keepdims=True))@H@coef+ym,pred,atol=1e-10,rtol=0)
                    accuracy[name]=float(100*np.mean(pred[25:].argmax(1)==yq))
                out.append(dict(task_id=t['task_id'],dataset=domain,accuracy_pp=accuracy))
    rng=np.random.default_rng(2090);ix=np.concatenate([rng.choice(np.arange(d*20,(d+1)*20),(4000,20)) for d in range(4)],axis=1);primary={r['task_id']:r['accuracy_pp']['tangent'] for r in s['per_episode']};comparisons={}
    for name in ['mean_sensitivity','mean_energy']:
        delta=np.array([primary[r['task_id']]-r['accuracy_pp'][name] for r in out]);ci=np.percentile(delta[ix].mean(1),[2.5,97.5]).tolist();comparisons[name]=dict(primary_minus_control_pp=float(delta.mean()),paired95=ci,equivalence95_within_half_pp=ci[0]>-.5 and ci[1]<.5)
    result=dict(status='completed_independent_dual_replay_verified',per_episode=out,macro_accuracy_pp={k:float(np.mean([r['accuracy_pp'][k] for r in out])) for k in ['mean_sensitivity','mean_energy']},comparisons=comparisons,
                interpretation='Descriptive mechanism controls only, cannot rescue a failed originalgate or be promoted to a method. Mean weights fit only25support observations. Lack of significance is not equivalence.',CPU_seconds=time.monotonic()-started,new_GPU_seconds=0,new_fits=0)
    write(run/'marginal_control_summary.json',result);print(json.dumps({k:result[k] for k in ['macro_accuracy_pp','comparisons','CPU_seconds']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();diagnose(a.run.resolve())
