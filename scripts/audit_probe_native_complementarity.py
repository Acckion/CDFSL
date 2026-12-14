"""Independent scalar normalization and paired-bootstrap audit; no driver import."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def unit(z):
    center=[float(v)-sum(float(a) for a in z)/5 for v in z]
    radius=math.sqrt(sum(v*v for v in center));assert radius>1e-12
    return [v/radius for v in center]


def main(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config']
    def stop(*_):raise TimeoutError('CPU audit cap')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and m['status']=='completed_pending_audit'
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/'source'/p)==h,p
    for p,h in m['parent_hashes'].items():assert sha(p)==h,p
    for p,h in m['artifacts'].items():assert sha(run/p)==h,p
    for p in ['summary','outputs']:assert sha(run/(p+'.json'))==m[p+'_sha256']
    s=read(run/'summary.json');inputs={i['task_id']:i for i in read(run/'inputs.json')};outputs={i['task_id']:i for i in read(run/'outputs.json')};maximum=0.;checked=0;ties=[]
    for e in s['episodes']:
        tid=e['task_id'];r=inputs[tid];o=outputs[tid];assert sha(run/o['path'])==o['sha256']
        with np.load(r['native']) as z:n=z['native_logits'][25:].astype(float)
        with np.load(r['members']) as z:members={k:z[k] for k in cfg['members']}
        with np.load(run/o['path']) as z:stored={k:z[k] for k in ['native']+cfg['members']}
        counters={k:dict(correct=0,breaks=0,rescues=0) for k in stored}
        for f in range(5):
            for i in range(75):
                un=unit(n[i]);base=int(np.argmax(n[i]));y=i//15
                for k in stored:
                    values=n[i] if k=='native' else [.5*(a+b) for a,b in zip(un,unit(members[k][f,i]))]
                    err=max(abs(float(a)-float(b)) for a,b in zip(values,stored[k][f,i]));maximum=max(maximum,err);assert err<2e-12
                    pred=int(np.argmax(stored[k][f,i]));other=int(np.argmax(values))
                    if pred!=other:
                        gap=sorted(stored[k][f,i])[-1]-sorted(stored[k][f,i])[-2];assert gap<2e-12;ties.append((tid,k,f,i))
                    counters[k]['correct']+=int(pred==y);counters[k]['breaks']+=int(base==y and pred!=y);counters[k]['rescues']+=int(base!=y and pred==y);checked+=1
        for k,v in counters.items():
            out=e['metrics'][k];assert v['correct']==out['correct_fold_events'] and v['breaks']==out['breaks_fold_events'] and v['rescues']==out['rescues_fold_events']
            assert abs(v['correct']*100/375-out['accuracy_pp'])<1e-12
    for group,entries in [('accuracy',s['accuracy']),('contrasts',s['contrasts'])]:
        for name,entry in entries.items():
            per={}
            for e in s['episodes']:
                q={k:v['accuracy_pp'] for k,v in e['metrics'].items()}
                if group=='accuracy':value=q[name]
                elif name=='fixed_gap_minus_refit_gap':value=q['fixed_low']-q['fixed_high']-q['refit_low']+q['refit_high']
                else:
                    a,b=name.split('_minus_');value=q[a]-q[b]
                per[e['task_id']]=value
            rng=np.random.default_rng(cfg['statistics']['seed']);draws=rng.integers(0,16,size=(cfg['statistics']['bootstrap_samples'],4,16));boot=np.zeros(len(draws));macro=0.
            for i,d in enumerate(cfg['datasets']):
                values=np.array([per[e['task_id']] for e in s['episodes'] if e['dataset']==d]);assert len(values)==16
                mean=float(values.mean());macro+=mean/4;assert abs(mean-entry['by_dataset_pp'][d])<1e-10
                boot+=sum(values[draws[:,i,j]] for j in range(16))/64
            assert abs(macro-entry['mean_pp'])<1e-10
            np.testing.assert_allclose(np.quantile(boot,[.025,.975]),entry['descriptive_CI95_pp'],atol=1e-10,rtol=0)
    report=dict(status='passed',scalar_predictions=checked,max_score_error=maximum,near_tie_argmax_disagreements=ties,all_counts_and_bootstraps_verified=True,new_fits=0,GPU_seconds=0,CPU_seconds=time.monotonic()-start,command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__))
    (run/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));(run/'metadata.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();main(a.run.resolve())
