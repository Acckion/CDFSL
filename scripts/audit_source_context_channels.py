"""Independent coefficient-zero reconstruction and complete posthoc channel recount."""
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from run_kd_readout_replication import read,write,sha,timer
from teacher_reference_span import hwm


def main():
    start=time.monotonic();timer(120);run=Path(sys.argv[1]).resolve();s=read(run/'channel_summary.json');reg=read(run/'channel_registration.json')
    source=Path(__file__).resolve();shutil.copy2(source,run/'channel_audit_source.py')
    write(run/'channel_audit_registration.json',dict(command=[sys.executable,*sys.argv],source_sha256=sha(source),summary_sha256=sha(run/'channel_summary.json')))
    assert sha(run/'channel_analysis_source.py')==reg['source_sha256']
    assert sha(run/'summary.json')==reg['parent_summary_sha256'] and sha(run/'models.npz')==reg['model_sha256']
    assert sha(run/'predictions.npz')==reg['prediction_sha256']
    assert sha(run/'channel_predictions.npz')==s['predictions_sha256']==read(run/'channel_predictions_frozen_before_outcome_recount.json')['prediction_sha256']
    with np.load(run/'models.npz',allow_pickle=False) as z:m={k:z[k] for k in z.files}
    with np.load(run/'predictions.npz',allow_pickle=False) as z:p={k:z[k] for k in z.files if k.endswith('__X') or k.endswith('__A') or k.endswith('__B') or k.endswith('_rc')}
    with np.load(run/'channel_predictions.npz',allow_pickle=False) as z:b={k:z[k] for k in z.files}
    desc=read(run/'prediction_descriptors.json');records={(r['key'],r['model'],r['keep_global_r'],r['keep_global_c']):r for r in s['episodes']}
    maxerr=0.;count=0;agreement={};thresholds={}
    for d in desc:
        key=d['key'];x=p[key+'__X'];a=p[key+'__A'];bb=p[key+'__B'];ch=a!=bb;y=np.repeat(np.arange(5),d['n']//5)
        wrong=a!=y;resc=bb==y;typ=np.where(a[ch]==y[ch],0,np.where(resc[ch],1,2));onehot=np.eye(3)[typ]
        for model in ['U_class','M_class']:
            cols=m[model+'__columns'];z=np.column_stack([np.ones(len(x)),(x[:,cols]-m['mean'][cols])/m['std'][cols]])
            for kr in [0,1]:
                for kc in [0,1]:
                    wr=m[model+'__beta0'].copy();wc=m[model+'__beta1'].copy();j=1+int(np.flatnonzero(cols==11)[0])
                    if kr==0:wr[j]=0
                    if kc==0:wc[j]=0
                    logits=np.column_stack([z@wr,z@wc]);ind=1/(1+np.exp(-logits));rc=b[key+'__'+model+f'__r{kr}c{kc}']
                    err=float(np.max(abs(ind-rc)));maxerr=max(maxerr,err);assert err<1e-12
                    r,c=rc.T;g=r*c-(1-r);pred=np.where(ch&(g>0),bb,a);sel=ch&(g>0)
                    pp=np.column_stack([1-r,r*c,r*(1-c)]);saved=records[(key,model,kr,kc)]
                    for field,val in [('correct',int((pred==y).sum())),('accepted',int(sel.sum())),('rescues',int((sel&wrong&resc).sum())),('breaks',int((sel&~wrong).sum()))]:assert saved[field]==val
                    assert abs(saved['Brier_sum']-((pp[ch]-onehot)**2).sum())<1e-10
                    err_r=(r-wrong)*(1+c);err_c=wrong*c-(wrong&resc)
                    assert abs(saved['optimism_r_sum']-err_r[ch].sum())<1e-10
                    assert abs(saved['optimism_c_sum']-err_c[ch].sum())<1e-10
                    actual=(bb==y).astype(int)-(a==y).astype(int)
                    np.testing.assert_allclose((g-actual)[ch],(err_r+err_c)[ch],rtol=0,atol=1e-12)
                    if kr and kc:np.testing.assert_array_equal(rc,p[key+'__'+model+'_rc'])
                    count+=1
            if model=='U_class' and d['cohort'].startswith('target_'):
                full=b[key+'__'+model+'__r1c1'];onlyc=b[key+'__'+model+'__r1c0']
                f=ch&(full[:,0]*full[:,1]>(1-full[:,0]));c=ch&(onlyc[:,0]*onlyc[:,1]>(1-onlyc[:,0]))
                rec=agreement.setdefault(d['cohort'],dict(n=0,changed=0,decision_changes=0,by_dataset={}))
                rec['n']+=len(a);rec['changed']+=int(ch.sum());rec['decision_changes']+=int((f!=c).sum())
                rec['by_dataset'][d['dataset']]=rec['by_dataset'].get(d['dataset'],0)+int((f!=c).sum())
                thresholds.setdefault(d['cohort'],[]).extend(((1-full[ch,0])/full[ch,0]).tolist())
    assert count==len(s['episodes'])==2816
    for cohort,groups in s['aggregate'].items():
        for label,z in groups.items():
            model,mask=label.split('__');kr=int(mask[1]);kc=int(mask[3]);rr=[r for r in s['episodes'] if r['cohort']==cohort and r['model']==model and r['keep_global_r']==kr and r['keep_global_c']==kc]
            for k in rr[0]:
                if k.endswith('_sum') or k in ['correct','accepted','rescues','breaks','observed_Awrong','observed_rescues']:
                    assert abs(z[k]-sum(r[k] for r in rr))<1e-8
    assert all(a['decision_changes']==0 for a in agreement.values())
    write(run/'channel_audit.json',dict(status='passed',source_sha256=sha(source),independent_sigmoid_max_error=maxerr,
        coefficient_ablation_functions_replayed=count,original_endpoints_bitexact=True,exact_error_decomposition_replayed=True,
        U_class_remove_global_c_policy_comparison=agreement,
        U_class_required_c_threshold_quantiles={k:np.quantile(v,[0,.25,.5,.75,1]).tolist() for k,v in thresholds.items()},
        CPU_wall_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm(),new_fits=0,GPU_seconds=0))
    print(read(run/'channel_audit.json'))


if __name__=='__main__':main()
