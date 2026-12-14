"""Pre-inference registered observational test of candidate-specific score priors."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np

def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def register(run):
    m=read(run/'metadata.json');assert m['status']=='registered' and not m['stages'];plan=read(run/'plan.json');groups={}
    for task in read(run/'tasks.json'):
        by=defaultdict(list)
        for c in plan:
            if c['task_id']==task['task_id'] and c['split']=='support':by[tuple(c['representatives'])].append(c['position'])
        # Geometric group chosen before model scores, no selection by outcome.
        refs,pos=min(by.items(),key=lambda item:(-len(item[1]),item[0]));groups[task['task_id']]=dict(representatives=list(refs),positions=pos,eligible=len(pos)>=10 and set(i//5 for i in pos)==set(range(5)))
    protocol=dict(registered_UTC=datetime.now(timezone.utc).isoformat(),source_sha256=sha(__file__),plan_sha256=sha(run/'plan.json'),CPU_limit_seconds=60,GPU_seconds=0,scope='Observational support-only mechanism probe; no correction, new inference, changed main gate or novelty claim.',groups=groups,metric='On the fixed largest identical-reference group, class-center score matrix S. Candidate prior is its mean across rows. Interaction residual is S-rowmean-colmean+grandmean. Energy ratio is squared residual divided by squared class-centered scores. Compute symmetric and both image-order views, plus same-reference cosine.',interpretation='Low interaction energy and low balanced accuracy relative to cosine support a candidate-prior explanation for this interface. High interaction energy with low accuracy does not identify the missing semantic criterion. All-class balanced accuracy requires every class in the fixed group.',thresholds=dict(candidate_prior_energy_ratio_max=.25,pair_balanced_accuracy_max=.30,cosine_balanced_accuracy_min=.50),global_promotion=False)
    write(run/'interaction_protocol.json',protocol);Path(run/'diagnose_pair_score_interaction.py').write_bytes(Path(__file__).read_bytes());print(json.dumps(dict(registered=True,eligible_tasks=sum(g['eligible'] for g in groups.values()))),flush=True)


def diagnose(run):
    start=time.monotonic();m=read(run/'metadata.json');p=read(run/'interaction_protocol.json');assert m['status']=='completed_audited' and read(run/'audit.json')['status']=='passed';assert p['source_sha256']==sha(__file__)==sha(run/'diagnose_pair_score_interaction.py') and p['plan_sha256']==sha(run/'plan.json');assert p['registered_UTC']<read(run/'interaction_launch_receipt.json')['launch_UTC']
    def timeout(*_):raise TimeoutError('Fixed60second CPU diagnostic cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,60);rows=[json.loads(line) for line in (run/'predictions.jsonl').read_text().splitlines() if json.loads(line)['split']=='support'];out=[]
    try:
        for task in read(run/'tasks.json'):
            tid=task['task_id'];g=p['groups'][tid]
            if not g['eligible']:out.append(dict(task_id=tid,dataset=task['dataset'],eligible=False,group=g));continue
            rr=[r for r in rows if r['task_id']==tid and r['position'] in g['positions']];assert [r['position'] for r in rr]==g['positions'];truth=np.array([r['position']//5 for r in rr]);views={'symmetric':np.array([r['pair_scores'] for r in rr]),'cosine':np.array([r['cosine_scores'] for r in rr])};contrasts=[]
            for r in rr:
                assert r['representatives']==g['representatives']
                with np.load(run/r['output']) as z:a=z['selected_logits'].astype(float)
                contrasts.append((np.logaddexp(a[:,0],a[:,1])-np.logaddexp(a[:,2],a[:,3])).reshape(5,2))
            contrasts=np.array(contrasts);views['reference_first']=contrasts[:,:,0];views['query_first']=contrasts[:,:,1];metrics={}
            for name,x in views.items():
                centered=x-x.mean(1,keepdims=True);prior=centered.mean(0,keepdims=True);res=centered-prior;den=float(np.sum(centered**2));ratio=float(np.sum(res**2)/den) if den>0 else 0.;pred=x.argmax(1);ba=float(np.mean([np.mean(pred[truth==c]==c) for c in range(5)]));baseline=np.broadcast_to(prior,x.shape).argmax(1);baseline_ba=float(np.mean([np.mean(baseline[truth==c]==c) for c in range(5)]));assert abs(baseline_ba-.2)<1e-12
                # Independently verify orthogonal two-way centering and Pythagoras.
                reference=x-x.mean(1,keepdims=True)-x.mean(0,keepdims=True)+x.mean();np.testing.assert_allclose(res,reference,atol=1e-11,rtol=0);np.testing.assert_allclose(np.sum(res**2)+len(x)*np.sum(prior**2),den,atol=1e-8,rtol=1e-12)
                metrics[name]=dict(interaction_energy_ratio=ratio,balanced_accuracy=ba,constant_candidate_prior_balanced_accuracy=baseline_ba,ordinary_accuracy=float(np.mean(pred==truth)),rows=len(x))
            t=p['thresholds'];flag=metrics['symmetric']['interaction_energy_ratio']<=t['candidate_prior_energy_ratio_max'] and metrics['symmetric']['balanced_accuracy']<=t['pair_balanced_accuracy_max'] and metrics['cosine']['balanced_accuracy']>=t['cosine_balanced_accuracy_min'];out.append(dict(task_id=tid,dataset=task['dataset'],eligible=True,metrics=metrics,candidate_prior_pattern=bool(flag),group=g))
        result=dict(status='completed',protocol=p,episodes=out,CPU_seconds=time.monotonic()-start,command=[sys.executable,*sys.argv],prior_pattern_episodes=sum(e.get('candidate_prior_pattern',False) for e in out),GPU_seconds=0,no_prediction_or_main_gate_changes=True);write(run/'interaction_diagnostic.json',result);write(Path(__file__).resolve().parents[1]/'experiments/results/pair_score_interaction_20261019.json',result);print(json.dumps(dict(eligible=sum(e['eligible'] for e in out),prior_pattern=result['prior_pattern_episodes'],CPU_seconds=result['CPU_seconds'])),flush=True)
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--register',action='store_true');a=ap.parse_args()
    if a.register:register(a.run.resolve())
    else:diagnose(a.run.resolve())
