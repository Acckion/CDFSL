"""Post-outcome descriptive endpoint fit and prespecified secondary directions."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import signal
import time
import numpy as np
from run_kd_readout_replication import read,write,sha
from audit_evidence_response_intervention import probabilities
from check_response_target_feasibility import project


def main(run):
    started=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU appendix cap')));signal.alarm(30)
    meta=read(run/'metadata.json');assert meta['status']=='completed_audited' and read(run/'audit.json')['status']=='passed'
    cfg=meta['config'];summary=read(run/'summary.json');tasks=read(run/'tasks.json');denoms=read(run/'targets.json')
    with np.load(run/'targets.npz') as z:targets={k:z[k] for k in z.files}
    rows=[json.loads(s) for s in (run/'full_conditions.jsonl').read_text().splitlines()];episodes=[]
    for task in tasks:
        tid=task['task_id'];metrics={};m=.5*np.eye(5)[np.arange(25)//5]+.5*targets[tid+'__point_q']
        for condition in cfg['conditions']:
            row=next(r for r in rows if (r['task_id'],r['condition'])==(tid,condition));assert sha(run/row['output'])==row['output_sha256']
            with np.load(run/row['output']) as z:p=probabilities(z['original'][:25]);pv=probabilities(z['changed'][:25])
            own=targets[tid+'__'+condition];delta=pv-p[:,None];loss=float(np.mean((delta-own)**2)/denoms[tid]['denominator'])
            v=p[:,None]+own;projection=np.array([[project(a) for a in image] for image in v]);floor=float(np.mean((v-projection)**2)/denoms[tid]['denominator'])
            assert loss+1e-12>=floor
            kl=float(np.mean(np.sum(m*(np.log(m)-np.log(p)),axis=-1)))
            source=next(e for e in summary['episodes'] if e['task_id']==tid)['metrics'][condition]
            assert abs(kl-source['support_mixed_target_KL'])<1e-12
            if condition=='response':assert abs(loss-source['support_response_MSE'])<1e-12
            metrics[condition]=dict(own_endpoint_support_response_MSE=loss,support_mixed_target_KL=kl,
                support_accuracy_pp=float(np.mean(p.argmax(1)==np.arange(25)//5)*100),
                minimum_response_MSE_at_actual_original_predictions=floor,
                excess_above_conditional_outputspace_floor=loss-floor)
        episodes.append(dict(task_id=tid,dataset=task['dataset'],metrics=metrics))
    ds=cfg['datasets'];draws=np.random.default_rng(cfg['statistics']['seed']).integers(2,size=(8000,4,2))
    def stats(v):
        bs=np.stack([v[i][draws[:,i]].mean(1) for i in range(4)]).mean(0)
        return dict(mean=float(v.mean()),descriptive_CI95=np.quantile(bs,[.025,.975]).tolist(),by_dataset={d:float(v[i].mean()) for i,d in enumerate(ds)})
    ownfit={c:{k:stats(np.array([[e['metrics'][c][k] for e in episodes if e['dataset']==d] for d in ds])) for k in episodes[0]['metrics'][c]} for c in cfg['conditions']}
    secondary={}
    for c in ['RAW_full','native','response_shuffled','invariance']:
        secondary[c]={}
        for key in ['support_logit_response_cosine','query_logit_response_cosine','query_probability_response_cosine']:
            values=np.array([[e['metrics']['response'][key]-e['metrics'][c][key] for e in summary['episodes'] if e['dataset']==d] for d in ds])
            secondary[c][key]=stats(values)
    output=dict(status='completed_descriptive_post_outcome_appendix',episodes=episodes,own_endpoint_fit=ownfit,secondary_paired_direction_contrasts=secondary,
        scope='Own-target fit andconditional simplex floor calculatedafter primaryoutcomes as adescriptive optimization audit. Direction metrics were prespecified secondary;no alternateprimary promotion. All8tasksaredevelopmentdata.',
        limits='Outputspace floors do not guarantee encoder attainability. Low ownfit is not an optimization equivalence test. No newtraining or selection.',
        CPU_seconds=time.monotonic()-started,GPU_seconds=0,source_summary_sha256=sha(run/'summary.json'),source_audit_sha256=sha(run/'audit.json'),script_sha256=sha(__file__),recorded_UTC=datetime.now(timezone.utc).isoformat())
    write(run/'endpoint_fit_appendix.json',output);signal.alarm(0)
    print(json.dumps({'ownfit':{c:{k:round(v['mean'],7) for k,v in m.items()} for c,m in ownfit.items()},'query_direction_vsRAW':secondary['RAW_full']['query_logit_response_cosine'],'CPU_seconds':output['CPU_seconds']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();main(a.run.resolve())
