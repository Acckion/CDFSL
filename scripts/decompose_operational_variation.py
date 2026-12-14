"""Descriptive risk accounting after the registered operational comparison."""
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import time
import numpy as np
from run_response_order_compatibility import read, write, sha, prob, timer

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'experiments/runs/20261021T082613_100007Z_response_operational_readout'


def main():
    begin = time.monotonic(); parent = read(RUN / 'summary.json'); reg = read(RUN / 'registration.json')
    assert parent['status'] == 'completed_arithmetic_audited' and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    timer(90 - sum(v for k,v in parent['resources'].items() if k.startswith('CPU_')))
    assert not (RUN / 'variation_summary.json').exists()
    for p,h in reg['parent_hashes'].items(): assert sha(p) == h
    card = dict(registered_UTC=datetime.now(timezone.utc).isoformat(),primary_outcomes_already_opened=True,
        status='descriptive_posthoc_accounting_not_independent_hypothesis_test',primary_summary_sha256=sha(RUN/'summary.json'),
        source_sha256=sha(__file__),question='Why does the episode support mean outperform the finite response model on the operational teacher comparison?',
        identity='MSE(student)-MSE(support_constant)=Var(student)-2Cov(student,mean_teacher)+(mean_student-mean_teacher)^2-(support_constant-mean_teacher)^2. All means are within a fixed episode and shared query group;fold variance cancels.',
        scope='Terms are descriptive,not causal shares. Positive covariance can coexist with worse risk than a constant. Excess variance isnot proof of missing semantic information or irreducible noise. No query statistic is used to fit,calibrate,route or select a model.',
        statistics=dict(draws=8000,seed=84399,interval=.95,unit='Paired episode bootstrap within4domains;pooled image denominators per domain;empty denominators make intervals undefined.'),
        resources='Remainder of parent90second CPU budget;2threads,2GiB host,0GPU,no newfits orforwards.')
    shutil.copyfile(__file__,RUN/'variation_source.py');write(RUN/'variation_registration.json',card)
    old = {e['task_id']:e for e in read(RUN/'episodes.json')}; ep=[]; maximum_error=0.; checked=0
    for item in read(RUN/'inputs.json'):
        with np.load(item['teacher']) as t:
            q=prob(t['changed']);pair=t['pair'];direction=t['direction'];original=t['original']
        pref=np.where(direction>0,pair[:,0],pair[:,1]);opp=np.where(direction>0,pair[:,1],pair[:,0]);ix=np.arange(100)
        # Independent per-image/per-fold path rather than the parent's tensor gather.
        gap=np.empty((5,100))
        for f in range(5):
            for i in range(100):
                pp=[float(q[f,i,j,pref[i]]/(q[f,i,j,pref[i]]+q[f,i,j,opp[i]])) for j in range(2)]
                gap[f,i]=pp[1]-pp[0]
        constant=float(np.mean([gap[i%5,i] for i in range(25)]));tmean=gap[:,25:].mean(0)
        assert abs(constant-old[item['task_id']]['teacher_support_mean'])<1e-15
        with np.load(item['outputs']['native']) as z:native=z['original'].argmax(1)
        truth=np.arange(75)//15
        masks={'all_query':np.ones(75,bool),'correct_query':(native[25:]==truth)&(original[:,25:].argmax(2)==truth[None]).all(0)}
        values={}
        for condition,path in item['outputs'].items():
            with np.load(path) as z:p=prob(z['changed'][25:])
            s=[]
            for i in range(75):
                j=i+25;pp=[float(p[i,v,pref[j]]/(p[i,v,pref[j]]+p[i,v,opp[j]])) for v in range(2)];s.append(pp[1]-pp[0])
            s=np.array(s);values[condition]={}
            for g,mask in masks.items():
                n=int(mask.sum());assert n==old[item['task_id']]['groups'][g]['n']
                if n:
                    a=s[mask];b=tmean[mask];ma=float(a.mean());mb=float(b.mean())
                    variance=float(np.mean((a-ma)**2));covariance=float(np.mean((a-ma)*(b-mb)))
                    bias=(ma-mb)**2-(constant-mb)**2
                    excess=float(np.mean((a[None]-gap[:,25:][:,mask])**2)-np.mean((constant-gap[:,25:][:,mask])**2))
                    archived=(old[item['task_id']]['metrics'][condition][g]['error_sum']-old[item['task_id']]['metrics']['episode_mean'][g]['error_sum'])/n
                    error=max(abs(excess-(variance-2*covariance+bias)),abs(excess-archived));maximum_error=max(maximum_error,error);assert error<1e-14
                    values[condition][g]=dict(n=n,excess_sum=n*excess,student_variance_sum=n*variance,covariance_sum=n*covariance,bias_difference_sum=n*bias)
                else:values[condition][g]=dict(n=0,excess_sum=0.,student_variance_sum=0.,covariance_sum=0.,bias_difference_sum=0.)
                checked+=1
        ep.append(dict(task_id=item['task_id'],dataset=item['dataset'],in_finite16=item['in_finite16'],metrics=values))
    cohorts={}
    for co,n,conditions in [('replication64',16,['native','RAW_full','response']),('finite16',4,['native','RAW_full','response','common_reference','probability_normmatched'])]:
        selected=[e for e in ep if co=='replication64' or e['in_finite16']];draws=np.random.default_rng(84399).integers(n,size=(8000,4,n));out={}
        for group in ['all_query','correct_query']:
            out[group]={}
            for condition in conditions:
                def matrix(k):return np.array([[e['metrics'][condition][group][k] for e in selected if e['dataset']==d] for d in reg['config']['datasets']])
                den=matrix('n');bd=np.stack([den[i,draws[:,i]].sum(1) for i in range(4)]);invalid=int((bd<=0).any(0).sum());values={}
                for field in ['excess_sum','student_variance_sum','covariance_sum','bias_difference_sum']:
                    a=matrix(field);points=a.sum(1)/den.sum(1);ci=None
                    if not invalid:
                        bs=np.stack([a[i,draws[:,i]].sum(1)/bd[i] for i in range(4)]).mean(0)
                        scalar=sum(sum(a[i,draws[:,i,j]] for j in range(n))/bd[i] for i in range(4))/4
                        np.testing.assert_allclose(bs,scalar,atol=1e-12,rtol=0);ci=np.quantile(bs,[.025,.975]).tolist()
                    values[field]=dict(mean=float(points.mean()),CI95=ci,by_dataset=dict(zip(reg['config']['datasets'],points.tolist())),invalid_bootstrap_draws=invalid)
                assert abs(values['excess_sum']['mean']-values['student_variance_sum']['mean']+2*values['covariance_sum']['mean']-values['bias_difference_sum']['mean'])<1e-14
                out[group][condition]=values
        cohorts[co]=out
    assert sha(RUN/'summary.json')==card['primary_summary_sha256']
    for p,h in reg['parent_hashes'].items():assert sha(p)==h
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;assert peak<2*1024**3
    write(RUN/'variation_episodes.json',ep)
    result=dict(status='completed_arithmetic_audited',registration=card,registration_sha256=sha(RUN/'variation_registration.json'),cohorts=cohorts,
        episodes_sha256=sha(RUN/'variation_episodes.json'),audit=dict(status='passed',episode_group_model_identities=checked,maximum_identity_and_parent_error=maximum_error,scalar_bootstraps_verified=True),
        resources=dict(CPU_analysis_seconds=time.monotonic()-begin,peak_host_RSS_bytes=peak,GPU_seconds=0,new_neural_fits=0))
    write(RUN/'variation_summary.json',result);signal.setitimer(signal.ITIMER_REAL,0)
    import json
    print(json.dumps(dict(response=cohorts['replication64']['all_query']['response'],audit=result['audit'],resources=result['resources'])),flush=True)


if __name__=='__main__':main()
