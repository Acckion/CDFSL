"""Posthoc finite risk-head coefficient ablations; no learned classifier change."""
from datetime import datetime,timezone
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer
from teacher_reference_span import hwm


def sig(x):return np.exp(-np.logaddexp(0,-x))


def main():
    start=time.monotonic();timer(120);run=Path(sys.argv[1]).resolve();parent=read(run/'summary.json');assert read(run/'audit.json')['status']=='passed'
    cfg=read(run/'registration.json')['config'];source=Path(__file__).resolve();shutil.copy2(source,run/'channel_analysis_source.py')
    write(run/'channel_registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),command=[sys.executable,*sys.argv],
        source_sha256=sha(source),parent_summary_sha256=sha(run/'summary.json'),model_sha256=sha(run/'models.npz'),prediction_sha256=sha(run/'predictions.npz'),
        posthoc_parent_outcomes_already_opened=True,
        failure='Addinghonestteachercontext greatlyincreases risk optimism inweakmedicalteacherstates.',
        mechanisms=['Globalcompetence term in r can overstate baselineerror.','Same term in c can overstate rescue.','Classskill/other coefficients or domainshift maystilldominate.'],
        intervention='In fixed U_class and M_class,zero globalteacherOOFaccuracy coefficient independently in r and c;retain learned intercept,allothercoefficients,allrealinputs andteacher. Enumerate all4combinations;never choose a winner as amethod.',
        falsifier='If removingglobaltermsdoesnotreduceoverconfidence,theglobal-profile explanation isinsufficient. Evena correctedprobabilitydoesnotestablish actionranking orstudentlearning.',
        scope='Validfiniteparameterablations,not an intervention on image semantics or true teacher ability. No refit,source/taskselection,thresholdsearch ornewtargetdata.',
        budget=dict(CPU_wall_seconds=120,host_memory_MiB=512,GPU_seconds=0,new_fits=0)))
    with np.load(run/'models.npz',allow_pickle=False) as z:m={k:z[k] for k in z.files}
    with np.load(run/'predictions.npz',allow_pickle=False) as z:b={k:z[k] for k in z.files}
    desc=read(run/'prediction_descriptors.json');bank={};replay=0.
    for d in desc:
        key=d['key'];x=b[key+'__X'];n=len(x)
        for model in ['U_class','M_class']:
            cols=m[model+'__columns'];z=np.column_stack([np.ones(n),(x[:,cols]-m['mean'][cols])/m['std'][cols]])
            j=1+int(np.flatnonzero(cols==11)[0]);r0=z@m[model+'__beta0'];c0=z@m[model+'__beta1']
            dr=z[:,j]*m[model+'__beta0'][j];dc=z[:,j]*m[model+'__beta1'][j]
            bank[key+'__'+model+'__global_logit_contribution']=np.column_stack([dr,dc])
            for keep_r in [0,1]:
                for keep_c in [0,1]:
                    label=model+f'__r{keep_r}c{keep_c}';rr=sig(r0-(1-keep_r)*dr);cc=sig(c0-(1-keep_c)*dc)
                    bank[key+'__'+label]=np.column_stack([rr,cc])
                    if keep_r and keep_c:
                        err=float(np.max(np.abs(bank[key+'__'+label]-b[key+'__'+model+'_rc'])));replay=max(replay,err);assert err<1e-12
                    # Independent coefficient-zero construction must agree with subtraction.
                    wr=m[model+'__beta0'].copy();wc=m[model+'__beta1'].copy();wr[j]*=keep_r;wc[j]*=keep_c
                    np.testing.assert_allclose(rr,sig(z@wr),rtol=0,atol=1e-12);np.testing.assert_allclose(cc,sig(z@wc),rtol=0,atol=1e-12)
    np.savez_compressed(run/'channel_predictions.npz',**bank)
    write(run/'channel_predictions_frozen_before_outcome_recount.json',dict(prediction_sha256=sha(run/'channel_predictions.npz'),UTC=datetime.now(timezone.utc).isoformat(),new_fits=0,all4masks_retained=True))
    records=[]
    for d in desc:
        key=d['key'];y=np.repeat(np.arange(5),d['n']//5);a=b[key+'__A'];bb=b[key+'__B'];ch=a!=bb;aw=a!=y;resc=bb==y
        bad=ch&~aw;typ=np.where(~aw[ch],0,np.where(resc[ch],1,2));actual=np.eye(3)[typ]
        for model in ['U_class','M_class']:
            contribution=bank[key+'__'+model+'__global_logit_contribution'][ch]
            for kr in [0,1]:
                for kc in [0,1]:
                    label=model+f'__r{kr}c{kc}';rr,cc=bank[key+'__'+label].T
                    gain=rr*cc-(1-rr);p=np.column_stack([1-rr,rr*cc,rr*(1-cc)]);select=ch&(gain>0);pred=np.where(select,bb,a)
                    # Exact decomposition; not a causal partition of the training history.
                    term_r=(rr-aw)*(1+cc);term_c=aw*cc-(aw&resc)
                    realized=(bb==y).astype(int)-(a==y).astype(int)
                    np.testing.assert_allclose((gain-realized)[ch],(term_r+term_c)[ch],rtol=0,atol=1e-12)
                    records.append(dict(**d,model=model,keep_global_r=kr,keep_global_c=kc,n_changed=int(ch.sum()),
                        correct=int((pred==y).sum()),accepted=int(select.sum()),rescues=int((select&aw&resc).sum()),breaks=int((select&~aw).sum()),
                        Brier_sum=float(((p[ch]-actual)**2).sum()),predicted_gain_sum=float(gain[ch].sum()),realized_gain_sum=int(realized[ch].sum()),
                        predicted_r_sum=float(rr[ch].sum()),observed_Awrong=int((aw&ch).sum()),observed_rescues=int((aw&resc&ch).sum()),
                        predicted_c_Awrong_sum=float(cc[aw&ch].sum()),optimism_r_sum=float(term_r[ch].sum()),optimism_c_sum=float(term_c[ch].sum()),
                        global_r_logit_sum=float(contribution[:,0].sum()),global_c_logit_sum=float(contribution[:,1].sum())))
    def agg(rs):
        n=sum(r['n'] for r in rs);nc=sum(r['n_changed'] for r in rs);aw=sum(r['observed_Awrong'] for r in rs)
        keys=['correct','accepted','rescues','breaks','Brier_sum','predicted_gain_sum','realized_gain_sum','predicted_r_sum',
            'observed_Awrong','observed_rescues','predicted_c_Awrong_sum','optimism_r_sum','optimism_c_sum','global_r_logit_sum','global_c_logit_sum']
        z={k:sum(r[k] for r in rs) for k in keys};z.update(n=n,n_changed=nc,
            mean_Brier=z['Brier_sum']/nc if nc else None,mean_predicted_gain=z['predicted_gain_sum']/nc if nc else None,
            actual_mean_gain=z['realized_gain_sum']/nc if nc else None,predicted_rescue_given_Awrong=z['predicted_c_Awrong_sum']/aw if aw else None,
            actual_rescue_given_Awrong=z['observed_rescues']/aw if aw else None,mean_optimism_r=z['optimism_r_sum']/nc if nc else None,
            mean_optimism_c=z['optimism_c_sum']/nc if nc else None)
        return z
    result={};domains={}
    for cohort in ['source_validation_uniform','source_validation_similar','target_frozen','target_joint']:
        result[cohort]={}
        for model in ['U_class','M_class']:
            for kr in [0,1]:
                for kc in [0,1]:
                    key=model+f'__r{kr}c{kc}';rs=[r for r in records if r['cohort']==cohort and r['model']==model and r['keep_global_r']==kr and r['keep_global_c']==kc]
                    result[cohort][key]=agg(rs)
                    if cohort.startswith('target_'):
                        domains.setdefault(cohort,{})[key]={d:agg([r for r in rs if r['dataset']==d]) for d in cfg['datasets']}
    assert hwm()<512*1024**2
    write(run/'channel_summary.json',dict(status='completed_arithmetically_checked',posthoc=True,registration_sha256=sha(run/'channel_registration.json'),
        predictions_sha256=sha(run/'channel_predictions.npz'),original_endpoint_max_error=replay,
        coefficient_zero_versus_logit_subtraction_agreement=True,exact_error_decomposition_verified=True,
        aggregate=result,by_dataset=domains,episodes=records,resources=dict(CPU_wall_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm(),new_fits=0,GPU_seconds=0),
        new_method_selected=False,confirmation=False,goal_complete=False))
    print({cohort:{k:dict(correct=v['correct'],Brier=v['mean_Brier'],pred_gain=v['mean_predicted_gain'],c=v['predicted_rescue_given_Awrong']) for k,v in a.items()} for cohort,a in result.items() if cohort=='target_joint'})


if __name__=='__main__':main()
