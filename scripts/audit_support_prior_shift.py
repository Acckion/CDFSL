"""Independent SVD/spectral replay of the explicit validation-prior intervention."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(x):
    x=np.asarray(x,float);return x/np.maximum(np.sqrt(np.sum(x*x,axis=-1,keepdims=True)),1e-12)
def probability(x):
    x=x/10;x=np.exp(x-x.max(-1,keepdims=True));return x/x.sum(-1,keepdims=True)

def ridge_pair(x,tr,pos,y):
    x=np.asarray(x,float);x=x-x[tr].mean(0);x/=np.sqrt(np.mean(np.sum(x[tr]*x[tr],axis=1)));u,s,vt=np.linalg.svd(x[tr],full_matrices=False);target=np.eye(5)[y];prior=target.mean(0);w=(vt.T*(s/(s*s+1)))@u.T@(target-prior);base=x[pos]@w
    return {'empirical':(base+prior).argmax(1).tolist(),'uniform':(base+np.ones(5)/5).argmax(1).tolist()}

def gda_pair(raw,tr,pos,y):
    x=norm(raw).transpose(1,0,2);z=x[:,tr];n=len(tr);d=x.shape[-1];mu=np.stack([z[:,y==c].mean(1) for c in range(5)],1);r=z-mu[:,y];t=np.sum(r*r,axis=(1,2))/(n-1);prior=np.array([sum(y==c)/n for c in range(5)]);w=np.zeros((len(x),d,5));active=t>0;rr=r[active];mm=mu[active].transpose(0,2,1);ev,u=np.linalg.eigh(rr@rr.transpose(0,2,1));p=u@((u.transpose(0,2,1)@(rr@mm))/(ev+t[active,None])[:,:,None]);w[active]=(d/t[active,None,None])*(mm-rr.transpose(0,2,1)@p);bias=-.5*np.einsum('hcd,hdc->hc',mu,w);logtr=np.einsum('hnd,hdc->nhc',z,w)+bias[None];logq=np.einsum('hnd,hdc->nhc',x[:,pos],w)+bias[None];out={}
    for mode,pi in [('empirical',prior),('uniform',np.ones(5)/5)]:
        trainp=probability(logtr+np.log(pi)[None,None]);qp=probability(logq+np.log(pi)[None,None]);rank=trainp[np.arange(n),:,y].mean(0);heads=np.argsort(-rank,kind='stable')[:20];out[mode]=dict(one=qp[:,0].argmax(1).tolist(),ALL=qp.mean(1).argmax(1).tolist(),HEC=qp[:,heads].mean(1).argmax(1).tolist())
    return out

def fold(data,tr,pos):
    y=np.repeat(np.arange(5),5)[tr];out={}
    for bank in ['V','F0','C5','M5']:out[bank+'_RIDGE']=ridge_pair(data[bank],tr,pos,y)
    for bank in ['V','F0','H']:
        result=gda_pair(data[bank][:,None] if bank!='H' else data['H'],tr,pos,y)
        if bank=='H':
            for key in ['ALL','HEC']:out['H_'+key]={mode:result[mode][key] for mode in result}
        else:out[bank+'_GDA']={mode:result[mode]['one'] for mode in result}
    return out

def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];s=read(run/'summary.json');assert m['status']=='completed_pending_audit'
    def timeout(*_):raise TimeoutError('Fixed120second CPU prior audit cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_independent_audit_max_seconds'])
    try:
        for path,h in m['source_hashes'].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
        for parent,items in m['parent_hashes'].items():
            for name,h in items.items():assert sha(ROOT/cfg[parent]/name)==h
        for path,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h
        tasks=read(run/'tasks.json');assert sha(run/'tasks.json')==m['tasks_sha256'];head=read(ROOT/cfg['head_run']/'summary.json');semantic=read(ROOT/cfg['semantic_run']/'summary.json');labels=np.repeat(np.arange(5),5);allrows=[]
        # Shared, hash-guarded I/O only; all predictor mathematics is independent.
        from run_support_prior_shift import features
        for task,expected in zip(tasks,s['episodes']):
            data=features(task,cfg);pred={mode:{} for mode in ['empirical','uniform','balanced5fold']}
            for i in range(25):
                tr=np.array([k for k in range(25) if k!=i]);results=fold(data,tr,[i])
                for bank,values in results.items():
                    for mode in ['empirical','uniform']:pred[mode].setdefault(bank,[]).append(values[mode][0])
            for f in range(5):
                pos=np.array([c*5+f for c in range(5)]);tr=np.array([i for i in range(25) if i not in pos]);results=fold(data,tr,pos)
                for bank,values in results.items():
                    assert values['empirical']==values['uniform'];dest=pred['balanced5fold'].setdefault(bank,[None]*25)
                    for i,v in zip(pos,values['uniform']):dest[int(i)]=v
            assert pred==expected['predictions'];correct={mode:{bank:int(np.sum(np.array(p)==labels)) for bank,p in values.items()} for mode,values in pred.items()};assert correct==expected['correct'];transitions={}
            for bank in pred['empirical']:
                a=np.array(pred['empirical'][bank])==labels;b=np.array(pred['uniform'][bank])==labels;transitions[bank]={'corrected':int(sum((~a)&b)),'broken':int(sum(a&(~b)))}
            assert transitions==expected['transitions']
            for key in expected['full_fit_invariance']:assert expected['full_fit_invariance'][key]
            # Full fit known prior equality independently implies identical linear/GDA/head predictors.
            fullprior=np.array([np.sum(labels==c)/25 for c in range(5)]);np.testing.assert_array_equal(fullprior,np.ones(5)/5)
            for bank in ['V','F0','C5','M5']:
                result=ridge_pair(data[bank],np.arange(25),np.arange(len(data[bank])),labels);assert result['empirical']==result['uniform']
            gg=gda_pair(data['H'],np.arange(25),np.arange(25),labels);assert gg['empirical']==gg['uniform']
            corrections={}
            for mode in pred:
                corrections[mode]={}
                for bank,base in [('H_ALL','F0_RIDGE'),('H_HEC','F0_RIDGE'),('M5_RIDGE','C5_RIDGE')]:corrections[mode][bank+'_over_'+base]=int(sum((np.array(pred[mode][bank])==labels)&(np.array(pred[mode][base])!=labels)))
            assert corrections==expected['corrections'];allrows.append(dict(dataset=task['dataset'],correct=correct,corrections=corrections,transitions=transitions))
        for mode,values in s['accuracy'].items():
            for bank,obj in values.items():
                by={d:sum(e['correct'][mode][bank] for e in allrows if e['dataset']==d)*2 for d in cfg['datasets']};assert obj['by_dataset_pct']==by and obj['macro_pct']==sum(by.values())/4
        for mode,values in s['eligibility'].items():
            for bank,obj in values.items():
                base='C5_RIDGE' if bank=='M5_RIDGE' else 'F0_RIDGE';by={d:sum(e['correct'][mode][bank] for e in allrows if e['dataset']==d)/50 for d in cfg['datasets']};macro=sum(e['correct'][mode][bank] for e in allrows)/200;corr=sum(e['corrections'][mode][bank+'_over_'+base] for e in allrows)
                if bank=='M5_RIDGE':
                    g=semantic['config']['support_screen']['gates_all_required'];tests=dict(macro=macro>=g['macro_VLM_LOO_accuracy_min'],minimum_domain=min(by.values())>=g['minimum_domain_VLM_LOO_accuracy'],complement=corr>=g['frozen_CLIP5_LOO_errors_corrected_minimum'],binary_mass=semantic['support_screen']['median_native_binary_mass']>=g['median_native_binary_mass_min'])
                else:
                    g=head['config']['support_screen']['gates_each_branch'];tests=dict(macro=macro>=g['macro_accuracy_min'],medical=min(by['ISIC 2018 Task 3'],by['ChestX'])>=g['minimum_medical_domain_accuracy'],complement=corr>=g['frozen_global_CLIP_LOO_errors_corrected_minimum'])
                assert tests==obj['gates'] and all(tests.values())==obj['passed'];assert by==obj['by_dataset_accuracy'] and macro==obj['macro_accuracy'] and corr==obj['errors_of_control_corrected']
        assert s['eligibility']['empirical']['H_ALL']['passed']==head['support_screen']['branches']['DC_ALL']['passed'] and s['eligibility']['empirical']['H_HEC']['passed']==head['support_screen']['branches']['DC_HEC']['passed'] and s['eligibility']['empirical']['M5_RIDGE']['passed']==semantic['support_screen']['passed']
        gain=s['accuracy']['uniform']['F0_RIDGE']['macro_pct']-s['accuracy']['empirical']['F0_RIDGE']['macro_pct'];plain=['V_RIDGE','F0_RIDGE','C5_RIDGE','M5_RIDGE','V_GDA','F0_GDA','H_ALL'];tests=dict(primary_gain=gain>=5.,no_plain_correct_broken=all(e['transitions'][bank]['broken']==0 for e in allrows for bank in plain),full_fit_invariant=True,toy_exact=True);assert tests==s['conditions'] and all(tests.values())==s['distributional_bias_evidence'];assert s['toy']=={'empirical_LOO_accuracy':0.,'uniform_LOO_accuracy':.2,'balanced5fold_accuracy':.2};assert not s['old_query_results_changed'] and s['new_query_inference']==0
        assert m['CPU_prepare_seconds']<=60 and m['stages']['diagnostic']['elapsed_seconds']<=120;result=dict(status='passed',CPU_seconds=time.monotonic()-start,command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__),independent_SVD_and_spectral_all_LOO_and_balanced_fold_predictions_exact=True,full_fit_predictors_invariant=True,all_counterfactual_eligibility_conditions_verified=True,old_gate_outcomes_reproduced=True,shared_loader_only=True,GPU_seconds=0,baseline_preserved=True)
        write(run/'audit.json',result);m.update(status='completed_audited',audit=result);write(run/'metadata.json',m);s.update(status='completed_audited',audit=result,source_hashes=m['source_hashes'],git_commit=m['git_commit'],data_registry_sha256=m['data_registry_sha256'],model_manifest_sha256=m['model_manifest_sha256']);write(run/'summary.json',s);curated=copy.deepcopy(s)
        for e in curated['episodes']:e.pop('predictions')
        curated['full_prediction_record']=str(run/'summary.json');write(ROOT/'experiments/results/support_prior_shift_20261019.json',curated);print(json.dumps(result),flush=True)
    except BaseException as error:
        write(run/'audit_failure.json',dict(type=type(error).__name__,message=str(error),CPU_seconds=time.monotonic()-start));raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);a=ap.parse_args();audit(a.run.resolve())
