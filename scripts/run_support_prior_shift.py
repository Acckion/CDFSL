"""Prior/intercept-only validation audit; never launches new model inference."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from multiimage_support import sha
from semantic_compatibility_evidence import fit_predict
from vlm_head_evidence import unit,head_model,head_predict,softmax

ROOT=Path(__file__).resolve().parents[1];CONFIG=ROOT/'experiments/configs/support_prior_shift.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def limit(seconds):
    def timeout(*_):raise TimeoutError(f'Fixed CPU cap{seconds}s')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)

def register():
    start=time.monotonic();cfg=read(CONFIG);limit(cfg['budget']['CPU_prepare_max_seconds']);parents={k:ROOT/cfg[k] for k in ['head_run','visual_cache_run','semantic_run']};hashes={}
    for key,p in parents.items():
        assert read(p/'metadata.json')['status']=='completed_audited' and read(p/'audit.json')['status']=='passed';names=['metadata.json','audit.json','tasks.json','summary.json']+(['predictions.jsonl'] if key=='semantic_run' else []);hashes[key]={n:sha(p/n) for n in names}
    hm=read(parents['head_run']/'metadata.json');tasks=read(parents['head_run']/'tasks.json');assert tasks==read(parents['visual_cache_run']/'tasks.json')==read(parents['semantic_run']/'tasks.json')
    for path,h in hm['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_support_prior_shift');run.mkdir();paths=['scripts/run_support_prior_shift.py','scripts/audit_support_prior_shift.py','scripts/vlm_head_evidence.py','scripts/semantic_compatibility_evidence.py','scripts/task_scale.py','scripts/multiimage_support.py',str(CONFIG.relative_to(ROOT)),'docs/literature/support_prior_shift_20261019.json'];sources={}
    for path in paths:sources[path]=sha(ROOT/path);shutil.copy2(ROOT/path,run/Path(path).name)
    write(run/'tasks.json',tasks)
    for name,args in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(args,cwd=ROOT))
    m=dict(status='registered',config=cfg,source_hashes=sources,parent_hashes=hashes,tasks_sha256=sha(run/'tasks.json'),imported_source_sha256=hm['imported_source_sha256'],source_provenance=hm['source_provenance'],data_registry_sha256=hm['images_sha256'],model_manifest_sha256=hm['model_manifest_sha256'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-start,python=sys.version,numpy=np.__version__,stages={},failures=[],GPU_seconds=0,new_neural_fits=0,new_model_downloads=0)
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)

def features(task,cfg):
    head=ROOT/cfg['head_run'];cache=ROOT/cfg['visual_cache_run'];tid=task['task_id'];cm=read(cache/'metadata.json');assert sha(cache/(tid+'_visual.npz'))==cm['visual_hashes'][tid]
    with np.load(cache/(tid+'_visual.npz')) as z:v=z['V'].copy()
    assert sha(task['cached']['output'])==task['cached']['output_sha256']
    with np.load(task['cached']['output']) as z:f=z['frozen_F'].copy();c=z['initial_logits'].astype(float)
    c-=c.mean(1,keepdims=True);mr=[r for r in [json.loads(x) for x in (ROOT/cfg['semantic_run']/'predictions.jsonl').read_text().splitlines()] if r['task_id']==tid];assert [r['position'] for r in mr]==list(range(25));mm=np.array([r['contrast'] for r in mr]);hh=[]
    for row in sorted([r for r in read(head/'support_features.json') if r['task_id']==tid and r['view']=='DC'],key=lambda r:r['positions'][0]):
        assert sha(head/row['output'])==row['output_sha256']
        with np.load(head/row['output']) as z:hh.append(z['H'].copy())
    return dict(V=unit(v),F0=unit(f),C5=c,M5=mm,H=np.concatenate(hh))

def fold_predictions(data,tr,positions,hcfg):
    y=np.repeat(np.arange(5),5)[tr];emp=np.bincount(y,minlength=5)/len(y);pi=np.ones(5)/5;out={}
    for bank in ['V','F0','C5','M5']:
        scores=fit_predict(data[bank],tr,y)[positions];out[bank+'_RIDGE']={'empirical':scores.argmax(1).tolist(),'uniform':(scores+(pi-emp)).argmax(1).tolist()}
    for bank in ['V','F0','H']:
        x=data[bank][:,None,:] if bank!='H' else data['H'];hm=head_model(x[tr],y,hcfg);probs=head_predict(x[positions],hm,hcfg)
        if bank!='H':
            logits=np.einsum('nhd,hdc->nhc',unit(x[positions]),hm['w'])+hm['b'][None];new=softmax((logits+np.log(pi/emp)[None,None,:])/hcfg['HEC']['tau']);out[bank+'_GDA']={'empirical':probs[:,0].argmax(1).tolist(),'uniform':new[:,0].argmax(1).tolist()}
        else:
            trainlogits=np.einsum('nhd,hdc->nhc',unit(x[tr]),hm['w'])+hm['b'][None];rankprob=softmax((trainlogits+np.log(pi/emp)[None,None,:])/hcfg['HEC']['tau']);rank=rankprob[np.arange(len(y)),:,y].mean(0);selected=np.argsort(-rank,kind='stable')[:20];logits=np.einsum('nhd,hdc->nhc',unit(x[positions]),hm['w'])+hm['b'][None];new=softmax((logits+np.log(pi/emp)[None,None,:])/hcfg['HEC']['tau']);out['H_ALL']={'empirical':probs.mean(1).argmax(1).tolist(),'uniform':new.mean(1).argmax(1).tolist()};out['H_HEC']={'empirical':probs[:,hm['selected']].mean(1).argmax(1).tolist(),'uniform':new[:,selected].mean(1).argmax(1).tolist()}
    return out

def evaluate_gate(episodes,head_old,semantic_old,mode,cfg):
    ds=cfg['datasets'];out={}
    for name in ['H_ALL','H_HEC','M5_RIDGE']:
        base='C5_RIDGE' if name=='M5_RIDGE' else 'F0_RIDGE';by={d:sum(e['correct'][mode][name] for e in episodes if e['dataset']==d)/50 for d in ds};macro=sum(e['correct'][mode][name] for e in episodes)/200;cor=sum(e['corrections'][mode][name+'_over_'+base] for e in episodes)
        if name=='M5_RIDGE':
            oldcfg=semantic_old['config']['support_screen']['gates_all_required'];mass=semantic_old['support_screen']['median_native_binary_mass'];tests=dict(macro=macro>=oldcfg['macro_VLM_LOO_accuracy_min'],minimum_domain=min(by.values())>=oldcfg['minimum_domain_VLM_LOO_accuracy'],complement=cor>=oldcfg['frozen_CLIP5_LOO_errors_corrected_minimum'],binary_mass=mass>=oldcfg['median_native_binary_mass_min'])
        else:
            oldcfg=head_old['config']['support_screen']['gates_each_branch'];tests=dict(macro=macro>=oldcfg['macro_accuracy_min'],medical=min(by['ISIC 2018 Task 3'],by['ChestX'])>=oldcfg['minimum_medical_domain_accuracy'],complement=cor>=oldcfg['frozen_global_CLIP_LOO_errors_corrected_minimum'])
        out[name]=dict(macro_accuracy=macro,by_dataset_accuracy=by,errors_of_control_corrected=cor,gates={k:bool(v) for k,v in tests.items()},passed=all(tests.values()))
    return out

def execute(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='registered';limit(cfg['budget']['CPU_diagnostic_max_seconds']);st=dict(status='running',command=[sys.executable,*sys.argv]);m['stages']['diagnostic']=st;write(run/'metadata.json',m)
    try:
        for path,h in m['source_hashes'].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
        for key,values in m['parent_hashes'].items():
            for name,h in values.items():assert sha(ROOT/cfg[key]/name)==h
        for path,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h
        tasks=read(run/'tasks.json');assert sha(run/'tasks.json')==m['tasks_sha256'];old=read(ROOT/cfg['head_run']/'summary.json');semantic=read(ROOT/cfg['semantic_run']/'summary.json');hcfg=old['config'];labels=np.repeat(np.arange(5),5);episodes=[]
        for task in tasks:
            data=features(task,cfg);pred={mode:{} for mode in ['empirical','uniform','balanced5fold']};invariance={}
            for i in range(25):
                tr=np.delete(np.arange(25),i);out=fold_predictions(data,tr,[i],hcfg)
                for bank,values in out.items():
                    for mode in ['empirical','uniform']:pred[mode].setdefault(bank,[]).append(values[mode][0])
            for fold in range(5):
                pos=np.arange(5)*5+fold;tr=np.setdiff1d(np.arange(25),pos);out=fold_predictions(data,tr,pos,hcfg)
                for bank,values in out.items():
                    assert values['empirical']==values['uniform'];dest=pred['balanced5fold'].setdefault(bank,[None]*25)
                    for index,value in zip(pos,values['empirical']):dest[int(index)]=value
            pe=next(e for e in old['support_screen']['episodes'] if e['task_id']==task['task_id']);se=next(e for e in semantic['support_screen']['episodes'] if e['task_id']==task['task_id']);maps={'V_RIDGE':'DC_V','F0_RIDGE':'F0','V_GDA':'DC_V_GDA','F0_GDA':'F0_GDA','H_ALL':'DC_ALL','H_HEC':'DC_HEC'}
            for new,key in maps.items():assert pred['empirical'][new]==pe['predictions'][key]
            assert pred['empirical']['C5_RIDGE']==se['CLIP5_LOO_predictions'] and pred['empirical']['M5_RIDGE']==se['VLM_LOO_predictions']
            pi=np.bincount(labels,minlength=5)/25;np.testing.assert_array_equal(pi,np.ones(5)/5)
            for bank,x in data.items():
                if bank=='H':continue
                full=fit_predict(x,np.arange(25),labels);np.testing.assert_array_equal(full,full+(np.ones(5)/5-pi));invariance[bank]=True
            # Full support: GDA weights and head ranking receive exactly zero prior adjustment.
            assert np.array_equal(np.log((np.ones(5)/5)/pi),np.zeros(5));invariance['GDA_and_head_selection']=True
            correct={mode:{k:int(np.sum(np.array(v)==labels)) for k,v in values.items()} for mode,values in pred.items()};transitions={};corrections={}
            for bank in pred['empirical']:
                a=np.array(pred['empirical'][bank])==labels;b=np.array(pred['uniform'][bank])==labels;transitions[bank]=dict(corrected=int(np.sum(~a&b)),broken=int(np.sum(a&~b)))
            for mode in pred:
                corrections[mode]={}
                for bank,base in [('H_ALL','F0_RIDGE'),('H_HEC','F0_RIDGE'),('M5_RIDGE','C5_RIDGE')]:corrections[mode][bank+'_over_'+base]=int(np.sum((np.array(pred[mode][bank])==labels)&(np.array(pred[mode][base])!=labels)))
            episodes.append(dict(task_id=task['task_id'],dataset=task['dataset'],predictions=pred,correct=correct,transitions=transitions,corrections=corrections,full_fit_invariance=invariance))
        toy_emp=[]
        for i in range(25):toy_emp.append(int(np.bincount(np.delete(labels,i),minlength=5).argmax()))
        toy=dict(empirical_LOO_accuracy=float(np.mean(np.array(toy_emp)==labels)),uniform_LOO_accuracy=float(np.mean(labels==0)),balanced5fold_accuracy=float(np.mean(labels==0)));assert toy==dict(empirical_LOO_accuracy=0.,uniform_LOO_accuracy=.2,balanced5fold_accuracy=.2)
        accuracy={mode:{bank:dict(macro_pct=sum(e['correct'][mode][bank] for e in episodes)/2,by_dataset_pct={d:sum(e['correct'][mode][bank] for e in episodes if e['dataset']==d)*2 for d in cfg['datasets']}) for bank in episodes[0]['correct'][mode]} for mode in ['empirical','uniform','balanced5fold']};gain=accuracy['uniform']['F0_RIDGE']['macro_pct']-accuracy['empirical']['F0_RIDGE']['macro_pct'];plain=['V_RIDGE','F0_RIDGE','C5_RIDGE','M5_RIDGE','V_GDA','F0_GDA','H_ALL'];tests=dict(primary_gain=gain>=cfg['diagnostic_conditions']['primary_F0_RIDGE_LOO_gain_min_pp'],no_plain_correct_broken=all(e['transitions'][b]['broken']==0 for e in episodes for b in plain),full_fit_invariant=all(all(e['full_fit_invariance'].values()) for e in episodes),toy_exact=True);gates={mode:evaluate_gate(episodes,old,semantic,mode,cfg) for mode in accuracy};summary=dict(status='pending_independent_audit',run=str(run.relative_to(ROOT)),config=cfg,episodes=episodes,accuracy=accuracy,toy=toy,conditions={k:bool(v) for k,v in tests.items()},distributional_bias_evidence=all(tests.values()),eligibility=gates,GPU_seconds=0,new_neural_fits=0,new_model_downloads=0,new_query_inference=0,old_query_results_changed=False)
        write(run/'summary.json',summary);st.update(status='completed',elapsed_seconds=time.monotonic()-start);m['status']='completed_pending_audit';write(run/'metadata.json',m);print(json.dumps(dict(distributional_bias_evidence=summary['distributional_bias_evidence'],F0_RIDGE_old=accuracy['empirical']['F0_RIDGE']['macro_pct'],F0_RIDGE_uniform=accuracy['uniform']['F0_RIDGE']['macro_pct'],new_gate={k:v['passed'] for k,v in gates['uniform'].items()},CPU_seconds=st['elapsed_seconds'])),flush=True)
    except BaseException as error:
        st.update(status='failed',elapsed_seconds=time.monotonic()-start);m['status']='technical_failure';m['failures'].append(dict(type=type(error).__name__,message=str(error)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--run',type=Path);a=ap.parse_args()
    if a.prepare:register()
    else:execute(a.run.resolve())
