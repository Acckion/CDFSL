"""Exhaustive binary logistic counterexample;no data,features,accuracy or GPU work."""
import argparse
from datetime import datetime,timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def sigmoid(z):return 1/(1+math.exp(-z))
def moment(v):
    mean=sum(v)/len(v);return mean,sum((x-mean)**2 for x in v)/len(v)
def main(run):
    start=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('five second analytic verification cap')));signal.setitimer(signal.ITIMER_REAL,5)
    eta=.1;delta=.5;cases=[];fresh=[];g1s=[];g2s=[];bias={}
    q=lambda s:.5+delta*s/2
    grad=lambda theta,s,t:(sigmoid(theta*s)-q(t))*s
    for a,c in itertools.product([-1,1],repeat=2):
        g1=grad(0,a,c);g2_fixed=grad(0,c,a);assert g1==g2_fixed
        theta1=-eta*g1;g2=grad(theta1,c,a);theta2=theta1-eta*g2
        population_gradient=sigmoid(theta1)-.5
        b=g2-population_gradient;assert abs(b+theta1/eta)<1e-15
        cases.append(dict(A=a,C=c,gradient_first=g1,swapped_gradient_same_state=g2_fixed,theta1=theta1,gradient_second=g2,
            population_gradient_at_theta1=population_gradient,second_gradient_bias_conditioned_on_theta1=b,theta2=theta2))
        g1s.append(g1);g2s.append(g2_fixed);bias.setdefault(theta1,[]).append(b)
    for a,c,d,e in itertools.product([-1,1],repeat=4):
        theta1=-eta*grad(0,a,c);fresh.append(theta1-eta*grad(theta1,d,e))
    mean1,var1=moment(g1s);mean2,var2=moment(g2s)
    covariance=sum((a-mean1)*(b-mean2) for a,b in zip(g1s,g2s))/4
    paired_mean,paired_variance=moment([c['theta2'] for c in cases]);fresh_mean,fresh_variance=moment(fresh)
    h=sigmoid(eta*delta/2)-.5
    expected_paired=(eta*delta-eta*h)**2
    expected_fresh=(eta*delta/2-eta*h)**2+(eta*delta/2)**2
    assert abs(paired_mean)<1e-15 and abs(fresh_mean)<1e-15
    assert abs(paired_variance-expected_paired)<1e-15 and abs(fresh_variance-expected_fresh)<1e-15
    assert abs(covariance/math.sqrt(var1*var2)-1)<1e-15
    note=ROOT/'docs/literature/independent_reference_optimization_scope_20261025.json'
    result=dict(UTC=datetime.now(timezone.utc).isoformat(),status='exhaustively_verified_analytic_counterexample',eta=eta,delta=delta,
        probabilities=[q(-1),q(1)],first_gradient_mean=mean1,fixed_state_swapped_gradient_covariance=covariance,
        fixed_state_swapped_gradient_correlation=covariance/math.sqrt(var1*var2),paired_two_step_mean=paired_mean,paired_two_step_variance=paired_variance,
        fresh_two_step_mean=fresh_mean,fresh_two_step_variance=fresh_variance,variance_ratio=paired_variance/fresh_variance,
        closed_form_variance_max_error=max(abs(paired_variance-expected_paired),abs(fresh_variance-expected_fresh)),paired_cases=cases,
        conditional_bias_by_theta1=[dict(theta1=t,bias=sum(v)/len(v)) for t,v in sorted(bias.items())],
        resources=dict(CPU_seconds=time.monotonic()-start,CPU_cap_seconds=5,GPU_seconds=0,new_neural_fits=0,new_visual_forwards=0,new_target_fits=0),
        command=[sys.executable,*sys.argv],python=sys.version,git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        code_sha256=digest(Path(__file__).resolve()),reading_scope=str(note.relative_to(ROOT)),reading_scope_sha256=digest(note),
        random_seed='No sampling;all4paired and16fresh sign combinations enumerated with equal probability.',
        registered_experimental_settings_changed=False,classification_accuracy_computed=False,
        boundary='PureforwardKL binarylogistic mathematical example,not the actualCE+KD visualLoRA/AdamWprogram. No groundtruthclassification task or dataset result. Demonstrates lack of an independence guarantee,not actualgradientcorrelation,accuracy harm or a new remedy.',
        new_method_claim=False,major_progress_claim=False,goal_complete=False)
    out=run/'pre_outcome_optimizer_dependence.json'
    with out.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps({k:result[k] for k in ['status','fixed_state_swapped_gradient_correlation','variance_ratio','resources','goal_complete']}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();main((ROOT/a.run).resolve())
