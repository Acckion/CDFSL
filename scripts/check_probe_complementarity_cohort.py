"""Post-outcome scope addendum: identical fixed readout on exact training cohort."""
import argparse
from datetime import datetime,timezone
import math
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np
from probe_readout_recovery import ROOT,read,write,sha
from response_function_readout import norm


def main(run):
    start=time.monotonic()
    def stop(*_):raise TimeoutError('45second addendum cap')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,45)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    pilot=ROOT/'experiments/runs/20261020T224203_358183Z_probe_readout_recovery'
    trained=ROOT/'experiments/runs/20261020T203300_386901Z_evidence_response_intervention'
    pm=read(pilot/'metadata.json');tm=read(trained/'metadata.json')
    assert pm['status']==tm['status']=='completed_audited'
    tasks=read(pilot/'tasks.json');other={t['task_id']:t for t in read(trained/'tasks.json')}
    for t in tasks:
        z=other[t['task_id']]
        for key in ['image_keys','class_names','initialization_seed','optimizer_seed']:assert t[key]==z[key],(t['task_id'],key)
    raw=ROOT/pm['config']['source_run'];rm=read(raw/'metadata.json');assert rm['status']=='completed_audited'
    inputs={v['task_id']:v for v in read(raw/'inputs.json')};outputs={v['task_id']:v for v in read(pilot/'outputs.json')}
    members=['original','fixed_high','fixed_low','refit_high','refit_low'];sources=[pilot/'metadata.json',pilot/'audit.json',pilot/'tasks.json',pilot/'outputs.json',trained/'metadata.json',trained/'audit.json',trained/'tasks.json',raw/'metadata.json',raw/'inputs.json']
    for t in tasks:
        p=Path(inputs[t['task_id']]['native']);q=pilot/outputs[t['task_id']]['path']
        assert sha(p)==rm['parent_hashes'][str(p)] and sha(q)==outputs[t['task_id']]['sha256'];sources.extend([p,q])
    registration=dict(status='registered_before_pilot_fusion_outputs',registered_UTC=datetime.now(timezone.utc).isoformat(),
        purpose='64task outcomes motivated a same-cohort scope check;do not combine its teacher evidence with a different8task student cohort as if matched.',
        relation_to_primary='Post-primary-outcome development addendum,not new confirmation or a new method. No pooled8+64 primary.',
        formula='Exactly historical .5*norm(native)+.5*norm(member);five individual functions evaluated separately.',
        source_hashes={str(p):sha(p) for p in sources},script_sha256=sha(__file__),CPU_seconds_cap=45,GPU_seconds=0,new_fits=0)
    reg=run/'cohort_addendum_registration.json';assert not reg.exists();write(reg,registration)
    episodes=[];maximum=0.;predictions=0
    for t in tasks:
        tid=t['task_id']
        with np.load(inputs[tid]['native']) as a:n=a['native_logits'][25:].astype(float)
        with np.load(pilot/outputs[tid]['path']) as a:values={k:a[k] for k in members}
        correct={'native':int(5*np.sum(n.argmax(1)==np.arange(75)//15))}
        for key,v in values.items():
            combined=.5*(norm(n)[None]+norm(v));count=0
            for f in range(5):
                for j in range(75):
                    nn=[float(x)-sum(float(x) for x in n[j])/5 for x in n[j]];tt=[float(x)-sum(float(x) for x in v[f,j])/5 for x in v[f,j]]
                    dn=math.sqrt(sum(x*x for x in nn));dt=math.sqrt(sum(x*x for x in tt));assert min(dn,dt)>1e-12
                    score=[.5*(x/dn+y/dt) for x,y in zip(nn,tt)];maximum=max(maximum,max(abs(a-b) for a,b in zip(score,combined[f,j])));assert maximum<2e-12
                    pred=int(np.argmax(combined[f,j]));alt=int(np.argmax(score));assert pred==alt
                    count+=int(pred==j//15);predictions+=1
            correct[key]=count
        episodes.append(dict(task_id=tid,dataset=t['dataset'],accuracy_pp={k:100*v/375 for k,v in correct.items()}))
    domains=read(run/'metadata.json')['config']['datasets'];names=['native']+members
    def stats(values):
        arr=np.array([[values[e['task_id']] for e in episodes if e['dataset']==d] for d in domains]);assert arr.shape==(4,2)
        draws=np.random.default_rng(84382).integers(0,2,size=(8000,4,2));boot=np.mean(np.stack([arr[i][draws[:,i]].mean(1) for i in range(4)]),axis=0)
        return dict(mean_pp=float(arr.mean()),descriptive_CI95_pp=np.quantile(boot,[.025,.975]).tolist(),by_dataset_pp={d:float(arr[i].mean()) for i,d in enumerate(domains)})
    accuracy={k:stats({e['task_id']:e['accuracy_pp'][k] for e in episodes}) for k in names}
    contrast={k:stats({e['task_id']:e['accuracy_pp'][a]-e['accuracy_pp'][b] for e in episodes}) for k,a,b in [('fixed_low_minus_fixed_high','fixed_low','fixed_high'),('refit_low_minus_refit_high','refit_low','refit_high')]}
    result=dict(status='completed_dual_arithmetic_check',accuracy=accuracy,contrasts=contrast,episodes=episodes,
        matched_training_task_image_class_seed_identity=True,pilot_not_pooled=True,scalar_predictions=predictions,max_score_error=maximum,
        no_query_label_selection=True,new_fits=0,GPU_seconds=0,CPU_seconds=time.monotonic()-start,
        command=[sys.executable,*sys.argv],registration_sha256=sha(reg),scope=registration['relation_to_primary'])
    write(run/'cohort_addendum.json',result);signal.setitimer(signal.ITIMER_REAL,0);print(dict(status=result['status'],accuracy=accuracy,contrasts=contrast),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();main(a.run.resolve())
