"""Descriptive prediction preservation: registered before new formal outcomes, no truth strata."""
import argparse
import os
from pathlib import Path
import resource
import signal
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer

def arrays(path):
    with np.load(path,allow_pickle=False) as z:return z['original'].astype(float)
def logp(z):
    a=z-z.max(-1,keepdims=True);return a-np.log(np.exp(a).sum(-1,keepdims=True))

def report(run):
    start=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';timer(30)
    m=read(run/'metadata.json');assert m['status']=='completed_audited'
    guard=read(run/'original_prediction_reporting_guard.json')
    assert sha(Path(__file__))==guard['reporting_source_sha256']
    assert sha(run/'reporting_source'/Path(__file__).name)==guard['reporting_source_sha256']
    summary=read(run/'summary.json');assert sha(run/'summary.json')==m['summary_sha256']
    ins={r['task_id']:r for r in read(run/'inputs.json')};splits=read(run/'splits.json')
    import json
    rows=[json.loads(s) for s in (run/'full_conditions.jsonl').read_text().splitlines()]
    full={(r['task_id'],r['condition']):r for r in rows};episodes=[]
    for ep in summary['episodes']:
        tid=ep['task_id'];item=ins[tid];nz=arrays(item['native']['path']);nq=np.exp(logp(nz))
        ordered=np.sort(nq,axis=1);margin=ordered[:,-1]-ordered[:,-2];metrics={}
        for c in ep['metrics']:
            if c=='native':z=nz
            elif c in m['config']['archived_conditions']:z=arrays(item['controls'][c]['path'])
            else:
                row=full[tid,c];assert sha(run/row['output'])==row['output_sha256'];z=arrays(run/row['output'])
            p=np.exp(logp(z));l1=np.abs(p-nq).sum(1);agree=z.argmax(1)==nz.argmax(1)
            # If native a beats every b by >=margin, then p[a]-p[b]>=margin-L1>0.
            sufficient=l1<margin;assert np.all(agree[sufficient])
            metrics[c]={}
            for group,ids in [('S',np.arange(25)),('U',np.array(splits[tid]['U40'])),('E',np.array(splits[tid]['E']))]:
                metrics[c][group]=dict(count=len(ids),prediction_agreement_pp=float(agree[ids].mean()*100),
                    prediction_changes=int((~agree[ids]).sum()),L1_sufficient_preservation_count=int(sufficient[ids].sum()),
                    uncertified_but_agree_count=int((agree[ids]&~sufficient[ids]).sum()),native_tie_count=int((margin[ids]==0).sum()),
                    mean_probability_L1=float(l1[ids].mean()),mean_native_top2_probability_gap=float(margin[ids].mean()))
        episodes.append(dict(task_id=tid,dataset=ep['dataset'],metrics=metrics))
    macro={c:{g:dict(prediction_agreement_pp=float(np.mean([e['metrics'][c][g]['prediction_agreement_pp'] for e in episodes])),
                    prediction_changes=sum(e['metrics'][c][g]['prediction_changes'] for e in episodes),
                    sufficient_preservation_count=sum(e['metrics'][c][g]['L1_sufficient_preservation_count'] for e in episodes))
              for g in ['S','U','E']} for c in episodes[0]['metrics']}
    result=dict(status='completed_descriptive_prediction_preservation_report',macro=macro,episodes=episodes,
        timing='Metric/reporting source registered duringfulltraining before newformaloutcomes opened;no change to primary analysis orfit references.',
        scope='Agreement withfrozen native isnot ground-truthcorrectness. SmallmeanKL doesnotguarantee argmaxpreservation. TheL1boundisonlysufficient;uncertifieddoesnotmeanflipped.',
        new_query_truth_read=False,new_label_conditioned_strata=False,new_model_fits=0,new_GPU_forwards=0,
        CPU_seconds=time.monotonic()-start,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        provenance=dict(reporting_source_sha256=sha(Path(__file__)),guard_sha256=sha(run/'original_prediction_reporting_guard.json'),
                        summary_sha256=sha(run/'summary.json'),command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__))
    write(run/'original_prediction_preservation.json',result);signal.setitimer(signal.ITIMER_REAL,0);print(macro,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();report(a.run.resolve())
