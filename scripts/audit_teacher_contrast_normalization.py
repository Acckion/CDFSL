"""Independent fold-wise product accounting; no new model calls."""
import argparse
import math
import sys
import time
from pathlib import Path
import numpy as np
from run_kd_readout_replication import read,write,sha,timer


def audit(run):
    started=time.monotonic();timer(10);m=read(run/'metadata.json');assert m['status']=='completed_audited' and read(run/'audit.json')['status']=='passed'
    result=read(run/'normalization_addendum.json');assert result['status']=='completed_pending_independent_audit'
    inputs={e['task_id']:e for e in read(run/'inputs.json')};outputs={e['task_id']:e for e in read(run/'outputs.json')};records={e['task_id']:e for e in result['episodes']};episodes=[];maximum=0.
    for task in read(run/'tasks.json'):
        tid=task['task_id'];rec=records[tid];assert sha(run/rec['path'])==rec['sha256']
        with np.load(run/inputs[tid]['head_path']) as h,np.load(run/outputs[tid]['path']) as z,np.load(run/rec['path']) as saved:
            h={k:h[k] for k in h.files};z={'changed':z['changed']};saved={'contributions':saved['contributions']}
            rows=[]
            for i,(a,b) in enumerate(h['pair']):
                high,low=z['changed'][i].astype(float);rh=1/math.sqrt(float(np.dot(high,high)));rl=1/math.sqrt(float(np.dot(low,low)))
                folds=[i%5] if i<25 else list(range(5));fparts=[];nparts=[];totals=[]
                for f in folds:
                    coefficient=(h['w'][f,:,a]-h['w'][f,:,b])*(4*h['direction'][i]/h['scale'][f])
                    uh=float(np.dot(coefficient,high));ul=float(np.dot(coefficient,low))
                    fparts.append((ul-uh)*(rl+rh)/2);nparts.append((rl-rh)*(ul+uh)/2)
                    totals.append(float(np.dot(coefficient,low*rl-high*rh)))
                rows.append([sum(fparts)/len(folds),sum(nparts)/len(folds),sum(totals)/len(folds)])
            rows=np.array(rows);maximum=max(maximum,float(np.max(abs(rows-saved['contributions']))));assert maximum<3e-11
            q=rows[25:]
            assert int((q[:,0]>0).sum())==rec['query_feature_positive']
            assert int(((q[:,0]>0)&(q[:,2]<0)).sum())==rec['query_normalization_reverses_positive_feature']
            episodes.append(dict(dataset=task['dataset'],means=q.mean(0)))
    cfg=m['config'];draws=np.random.default_rng(cfg['statistics']['seed']).integers(2,size=(8000,4,2))
    for j,key in enumerate(['query_feature','query_normalization','query_total']):
        a=np.array([[e['means'][j] for e in episodes if e['dataset']==d] for d in cfg['datasets']]);boot=[]
        for sample in draws:boot.append(sum(sum(float(a[d,i]) for i in sample[d]) for d in range(4))/8)
        assert abs(result[key]['mean']-a.mean())<3e-11
        np.testing.assert_allclose(result[key]['descriptive_CI95'],np.quantile(boot,[.025,.975]),rtol=0,atol=3e-11)
    report=dict(status='passed',tasks=8,rows=800,max_independent_error=maximum,GPU_seconds=0,CPU_seconds=time.monotonic()-started,command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__))
    write(run/'normalization_addendum_audit.json',report);result['status']='completed_audited';result['audit_sha256']=sha(run/'normalization_addendum_audit.json');write(run/'normalization_addendum.json',result)
    print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
