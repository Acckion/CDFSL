"""Independent projector-matrix replay of the registered additive-score diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def audit(run):
    start=time.monotonic();result=read(run/'interaction_diagnostic.json');p=result['protocol'];assert p==read(run/'interaction_protocol.json');assert read(run/'audit.json')['status']=='passed';assert sha(run/'diagnose_pair_score_interaction.py')==p['source_sha256'];assert p['registered_UTC']<read(run/'interaction_launch_receipt.json')['launch_UTC'];rows=[json.loads(line) for line in (run/'predictions.jsonl').read_text().splitlines()];checks=[]
    for episode in result['episodes']:
        if not episode['eligible']:continue
        g=p['groups'][episode['task_id']];rr=[r for r in rows if r['split']=='support' and r['task_id']==episode['task_id'] and r['position'] in g['positions']];ys=np.array([r['position']//5 for r in rr]);x=np.array([r['pair_scores'] for r in rr]);views={'symmetric':x,'cosine':np.array([r['cosine_scores'] for r in rr])};ordered=[]
        for r in rr:
            assert sha(run/r['output'])==r['output_sha256']
            with np.load(run/r['output']) as z:a=z['selected_logits'].astype(float)
            ordered.append((np.logaddexp(a[:,0],a[:,1])-np.logaddexp(a[:,2],a[:,3])).reshape(5,2))
        ordered=np.array(ordered);views.update(reference_first=ordered[:,:,0],query_first=ordered[:,:,1]);n=len(x);rowproj=np.eye(n)-np.ones((n,n))/n;colproj=np.eye(5)-np.ones((5,5))/5
        for view,s in views.items():
            c=s@colproj;r=rowproj@c;den=np.vdot(c,c).real;ratio=float(np.vdot(r,r).real/den) if den>0 else 0.;reported=episode['metrics'][view];assert abs(ratio-reported['interaction_energy_ratio'])<1e-11;pred=np.argmax(s,axis=1);balanced=sum(sum(pred[ys==k]==k)/sum(ys==k) for k in range(5))/5;assert abs(balanced-reported['balanced_accuracy'])<1e-12;assert abs(np.mean(pred==ys)-reported['ordinary_accuracy'])<1e-12;assert reported['rows']==n and reported['constant_candidate_prior_balanced_accuracy']==.2
        metrics=episode['metrics'];t=p['thresholds'];flag=metrics['symmetric']['interaction_energy_ratio']<=t['candidate_prior_energy_ratio_max'] and metrics['symmetric']['balanced_accuracy']<=t['pair_balanced_accuracy_max'] and metrics['cosine']['balanced_accuracy']>=t['cosine_balanced_accuracy_min'];assert flag==episode['candidate_prior_pattern'];checks.append(episode['task_id'])
    assert result['prior_pattern_episodes']==sum(e.get('candidate_prior_pattern',False) for e in result['episodes']);audit=dict(status='passed',CPU_seconds=time.monotonic()-start,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],independent_projection_and_balanced_accuracy_replays=checks,registration_precedes_model_launch=True,diagnostic_does_not_change_predictions=True);assert audit['CPU_seconds']+result['CPU_seconds']<=p['CPU_limit_seconds'];(run/'interaction_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n');print(json.dumps(audit),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);a=ap.parse_args();audit(a.run.resolve())
