"""Exact normalization accounting on the already fixed changed inputs."""
import argparse
import numpy as np
import sys
import time
from pathlib import Path
from run_kd_readout_replication import ROOT,read,write,sha,timer

CONFIG=ROOT/'experiments/configs/teacher_contrast_normalization.json'


def execute(run):
    started=time.monotonic();timer(10);m=read(run/'metadata.json');assert m['status'] in ['completed_pending_audit','completed_audited']
    registration=read(run/'normalization_addendum_registration.json')
    for p,h in registration['source_hashes'].items():assert sha(ROOT/p)==h
    inputs={e['task_id']:e for e in read(run/'inputs.json')};outputs={e['task_id']:e for e in read(run/'outputs.json')};episodes=[];maximum=0.
    for t in read(run/'tasks.json'):
        tid=t['task_id'];o=outputs[tid];assert sha(run/o['path'])==o['sha256'] and sha(run/o['response_path'])==o['response_sha256']
        with np.load(run/inputs[tid]['head_path']) as h,np.load(run/o['path']) as z,np.load(run/o['response_path']) as response:
            h={k:h[k] for k in h.files};z={'changed':z['changed']};response={'gap':response['gap']}
            rows=[]
            for i,(a,b) in enumerate(h['pair']):
                fs=[i%5] if i<25 else list(range(5));coefficient=4*h['direction'][i]*np.mean([(h['w'][f,:,a]-h['w'][f,:,b])/h['scale'][f] for f in fs],axis=0)
                high,low=z['changed'][i].astype(float);uh=float(high@coefficient);ul=float(low@coefficient)
                rh=1/np.linalg.norm(high);rl=1/np.linalg.norm(low)
                feature=.5*(rl+rh)*(ul-uh);normalization=.5*(ul+uh)*(rl-rh)
                total=ul*rl-uh*rh;error=max(abs(feature+normalization-total),abs(total-response['gap'][i,1]));maximum=max(maximum,error);assert error<3e-11
                rows.append([feature,normalization,total])
            rows=np.array(rows);q=rows[25:];path=run/'outputs'/(tid+'_normalization.npz');np.savez_compressed(path,contributions=rows)
            episodes.append(dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],query_mean_feature=float(q[:,0].mean()),query_mean_normalization=float(q[:,1].mean()),query_mean_total=float(q[:,2].mean()),
                                 query_feature_positive=int((q[:,0]>0).sum()),query_normalization_reverses_positive_feature=int(((q[:,0]>0)&(q[:,2]<0)).sum()),path=str(path.relative_to(run)),sha256=sha(path)))
    datasets=m['config']['datasets'];cfg=m['config']['statistics'];draws=np.random.default_rng(cfg['seed']).integers(2,size=(8000,4,2))
    def stats(key):
        values=np.array([[e[key] for e in episodes if e['dataset']==d] for d in datasets]);boot=np.array([values[np.arange(4)[:,None],s].mean() for s in draws])
        return dict(mean=float(values.mean()),descriptive_CI95=np.quantile(boot,[.025,.975]).tolist(),by_dataset={d:float(values[i].mean()) for i,d in enumerate(datasets)})
    result=dict(status='completed_pending_independent_audit',query_feature=stats('query_mean_feature'),query_normalization=stats('query_mean_normalization'),query_total=stats('query_mean_total'),episodes=episodes,max_identity_error=maximum,
                GPU_seconds=0,CPU_seconds=time.monotonic()-started,command=[sys.executable,*sys.argv],query_labels_used=False,new_method_claim=False)
    write(run/'normalization_addendum.json',result);print({k:v for k,v in result.items() if k not in ['episodes','command']},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();execute(a.run.resolve())
