"""Independent scalar normalized-score fusion, predictions andstatistics."""
import argparse
import json
import math
from pathlib import Path
import signal
import sys
import time
import numpy as np
from run_kd_readout_replication import read,write,sha,timer
from response_function_readout import check


def normalized(values):
    mean=math.fsum(float(v) for v in values)/5;centered=[float(v)-mean for v in values];scale=math.sqrt(math.fsum(v*v for v in centered));assert scale>1e-12
    return [v/scale for v in centered]


def audit(run):
    started=time.monotonic();timer(60);m=read(run/'metadata.json');assert m['status']=='completed_pending_audit';check(run,m);cfg=m['config'];s=read(run/'summary.json');by={e['task_id']:e for e in s['episodes']};inputs={(r['task_id'],r['member']):r for r in read(run/'inputs.json')};maxerr=0.;predcount=0
    for task in read(run/'tasks.json'):
        tid=task['task_id'];raw={}
        for c in ['native']+cfg['members']:
            r=inputs[tid,c];assert sha(r['path'])==r['sha256']
            with np.load(r['path']) as z:raw[c]=z[r['key']][25:].astype(float)
        r=next(v for v in read(run/'outputs.json') if v['task_id']==tid);assert sha(run/r['path'])==r['sha256']
        with np.load(run/r['path']) as z:cached={k:z[k] for k in z.files}
        correct={c:0 for c in cached};breaks={c:0 for c in cached};rescues={c:0 for c in cached};coverage={c:0 for c in cfg['members']}
        for i in range(75):
            truth=i//15;native=int(np.argmax(raw['native'][i]));native_correct=native==truth;scores={c:raw[c][i] for c in raw};un=normalized(raw['native'][i])
            for c in cfg['members']:
                other=normalized(raw[c][i]);combined=[(a+b)/2 for a,b in zip(un,other)];scores['native_plus_'+c]=combined
                err=float(np.max(abs(np.array(combined)-cached['native_plus_'+c][i])));maxerr=max(maxerr,err);assert err<1e-12
                coverage[c]+=int(native_correct or np.argmax(raw[c][i])==truth)
            for c,z in scores.items():
                ok=int(np.argmax(z))==truth;correct[c]+=ok;breaks[c]+=native_correct and not ok;rescues[c]+=not native_correct and ok;predcount+=1
        assert correct==by[tid]['correct'] and coverage==by[tid]['oracle_coverage_count']
        assert by[tid]['native_changes']=={c:dict(breaks=int(breaks[c]),rescues=int(rescues[c])) for c in correct}
    ds=cfg['datasets'];draws=np.random.default_rng(cfg['statistics']['seed']).integers(2,size=(8000,4,2))
    def arr(c):return np.array([[e['correct'][c]*100/75 for e in s['episodes'] if e['dataset']==d] for d in ds])
    def verify(v,r):
        assert abs(float(v.mean())-r['mean_pp'])<1e-11
        bs=np.mean(np.array([v[i][draws[:,i]].mean(1) for i in range(4)]),axis=0);np.testing.assert_allclose(np.quantile(bs,[.025,.975]),r['descriptive_CI95_pp'],atol=1e-11,rtol=0)
        for i,d in enumerate(ds):assert abs(float(v[i].mean())-r['by_dataset_pp'][d])<1e-11
    for c,r in s['accuracy'].items():verify(arr(c),r)
    for c,r in s['response_fusion_contrasts'].items():verify(arr('native_plus_response')-arr(c),r)
    report=dict(status='passed',scalar_predictions_checked=predcount,maximum_fusion_score_error=maxerr,all_counts_changes_and_bootstraps_verified=True,CPU_seconds=time.monotonic()-started,GPU_seconds=0,command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__))
    write(run/'audit.json',report);m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
