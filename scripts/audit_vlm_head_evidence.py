"""Independent spectral GDA, SVD ridge, native inputs and paired-statistics audit."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for v in iter(lambda:f.read(1024*1024),b''):h.update(v)
    return h.hexdigest()
def unit(x):
    x=np.asarray(x,float);return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def prob(x,tau):
    v=x/tau;v=np.exp(v-v.max(-1,keepdims=True));return v/v.sum(-1,keepdims=True)


def official_parity(x,y,q,cfg,path):
    """Execute only two published pure tensor functions, no repository imports."""
    tree=ast.parse(Path(path).read_text());cls=next(v for v in tree.body if isinstance(v,ast.ClassDef) and v.name=='ClassifierHEC_V');names=['get_rank_scores','get_pred_labels']
    module=ast.Module(body=[v for v in cls.body if isinstance(v,ast.FunctionDef) and v.name in names],type_ignores=[]);ns={'torch':torch,'F':F};exec(compile(ast.fix_missing_locations(module),str(path),'exec'),ns)
    torch.set_num_threads(2);dummy=SimpleNamespace(tau=cfg['HEC']['tau'],cov_reg=cfg['HEC']['cov_reg']);xt=torch.tensor(x,dtype=torch.float64);yt=torch.tensor(y,dtype=torch.int64);qt=torch.tensor(q,dtype=torch.float64)
    with torch.inference_mode():
        official=ns['get_rank_scores'](dummy,xt,yt);qp,ql=ns['get_pred_labels'](dummy,qt,official['head_means'],official['head_cov_inv'],official['log_prior'])
    from vlm_head_evidence import head_model,head_predict
    hm=head_model(x,y,cfg);ours=head_predict(q,hm,cfg);rankerr=float(np.max(abs(official['head_scores'].numpy()-hm['ranking'])));perr=float(np.max(abs(qp.numpy()-ours)))
    raw=np.einsum('nhd,hdc->nhc',unit(q),hm['w'])+hm['b'][None];orig=ql.numpy();cerr=float(np.max(abs((raw-raw.mean(-1,keepdims=True))-(orig-orig.mean(-1,keepdims=True)))))
    assert rankerr<=5e-9 and perr<=5e-9 and cerr<=1e-7,(rankerr,perr,cerr)
    return dict(status='passed',heads=x.shape[1],rank_max_error=rankerr,probability_max_error=perr,class_centered_logit_max_error=cerr,official_file_sha256=sha(path),AST_methods_only=names)


def spectral_gda(x,y,q,cfg):
    # Independent eigensystem replay of the within-class scatter; no runner imports.
    x=unit(x).transpose(1,0,2);q=unit(q);n=x.shape[1];d=x.shape[2];mu=np.stack([x[:,y==k].mean(1) for k in range(5)],1);r=x-mu[:,y,:];tr=(r*r).sum((1,2))/(n-1);w=np.zeros((len(x),d,5));active=tr>0
    rr=r[active];mm=mu[active].transpose(0,2,1);t=tr[active];ev,u=np.linalg.eigh(rr@rr.transpose(0,2,1));tmp=u.transpose(0,2,1)@(rr@mm);sol=u@(tmp/(ev+t[:,None])[:,:,None]);w[active]=(d/t[:,None,None])*(mm-rr.transpose(0,2,1)@sol)
    prior=np.bincount(y,minlength=5)/n;b=-.5*(mu*w.transpose(0,2,1)).sum(-1)+np.log(prior)[None]
    trainprob=prob(np.einsum('hnd,hdc->nhc',x,w)+b[None],cfg['HEC']['tau']);ranking=trainprob[np.arange(n),:,y].mean(0);selected=np.argsort(-ranking,kind='stable')[:cfg['HEC']['heads']]
    return prob(np.einsum('nhd,hdc->nhc',q,w)+b[None],cfg['HEC']['tau']),selected


def ridge(x,tr,y):
    x=unit(x);mu=x[tr].mean(0);x=x-mu;v=(x[tr]**2).sum(1).mean();assert v>1e-12;x=x/np.sqrt(v);targets=np.eye(5)[y];ym=targets.mean(0)
    u,s,vt=np.linalg.svd(x[tr],full_matrices=False);w=(vt.T*(s/(s*s+1)))@u.T@(targets-ym);return x@w+ym


def head_scores(p,selected,cfg):
    out={'ALL':p.mean(1),'HEC':p[:,selected].mean(1)}
    for seed in cfg['HEC']['random_seeds']:
        idx=np.random.default_rng(seed).choice(p.shape[1],20,replace=False);out[f'RANDOM_{seed}']=p[:,idx].mean(1)
    return out


def fusion(a,b):
    out=[]
    for raw in [a,b]:
        raw=raw.astype(float);raw=raw-raw.mean(1,keepdims=True);norm=np.linalg.norm(raw,axis=1,keepdims=True);assert (norm>1e-12).all();out.append(raw/norm)
    return (out[0]+out[1])*.5


def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];summary=read(run/'summary.json');assert m['status']=='completed_pending_audit'
    def timeout(*_):raise TimeoutError('Predeclared300second independent CPU audit cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_independent_audit_max_seconds'])
    try:
        for path,h in m['source_hashes'].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
        for path,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h
        for name,h in m['reference_hashes'].items():assert sha(run/'reference'/name)==h
        source=ROOT/cfg['source_run']
        for name,h in m['source_run_hashes'].items():assert sha(source/name)==h
        for name in ['tasks','images']:assert sha(run/(name+'.json'))==m[name+'_sha256']
        folder=ROOT/cfg['model_folder'];assert sha(folder/'download_manifest.json')==m['model_manifest_sha256']
        for item in m['model_files']:assert sha(folder/item['name'])==item['sha256']
        tasks=read(run/'tasks.json');lookup={t['task_id']:t for t in tasks};original={t['task_id']:t for t in read(source/'tasks.json')};reg=read(run/'images.json')
        for task in tasks:
            assert task==original[task['task_id']]
            for key in ['output','adapters']:assert sha(task['cached'][key])==task['cached'][key+'_sha256']
            pv=m['source_provenance'][task['dataset']];dataset=ROOT/'datasets'/pv['disk'];assert sha(dataset/'novel.json')==pv['index_sha256'] and sha(dataset/'episodes_5shot_seed0.json')==pv['manifest_sha256']
        from transformers import AutoProcessor
        p=AutoProcessor.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False,min_pixels=50176,max_pixels=50176);p.tokenizer.padding_side='left'
        phases=['support','query'] if summary['query_images_inferred'] else ['support'];features={t['task_id']:{} for t in tasks};native_count=0;full_count=0;cached_pixels={}
        for phase in phases:
            records=read(run/(phase+'_features.json'));expected=80 if phase=='support' else 240;assert len(records)==expected;seen=set()
            for row in records:
                task=lookup[row['task_id']];view=row['view'];pos=row['positions'];assert len(pos)==5 and pos==list(range(pos[0],pos[0]+5)) and row['split']==phase
                assert (pos[0]<25)==(phase=='support') and row['image_keys']==[task['image_keys'][i] for i in pos]
                signature=(task['task_id'],view,pos[0]);assert signature not in seen;seen.add(signature)
                prompt=cfg['prompt_views']['TC'] if view=='TC' else cfg['prompt_views']['DC'][task['dataset']];batch=[];pixels=[]
                for key in row['image_keys']:
                    item=reg[key]
                    if key not in cached_pixels:
                        assert sha(item['path'])==item['sha256']
                        with Image.open(item['path']) as im:im=im.convert('RGB').resize((257,257),Image.Resampling.BILINEAR).crop((16,16,240,240))
                        assert hashlib.sha256(np.asarray(im).tobytes()).hexdigest()==item['crop224_sha256']
                        cached_pixels[key]=p.image_processor(images=[im],return_tensors='pt')['pixel_values'].numpy()
                    pixels.append(cached_pixels[key]);batch.append([dict(role='user',content=[dict(type='image',image=Image.new('RGB',(224,224))),dict(type='text',text=prompt)])])
                assert hashlib.sha256(np.concatenate(pixels).tobytes()).hexdigest()==row['pixel_values_sha256']
                prompts=p.apply_chat_template(batch,tokenize=False,add_generation_prompt=True);assert prompts==row['prompts'] and [hashlib.sha256(v.encode()).hexdigest() for v in prompts]==row['prompt_sha256']
                tok=p.tokenizer([v.replace('<|image_pad|>','<|image_pad|>'*49) for v in prompts],padding=True,return_tensors='np');assert sha(run/row['output'])==row['output_sha256']
                with np.load(run/row['output']) as z:
                    np.testing.assert_array_equal(tok['input_ids'],z['input_ids']);np.testing.assert_array_equal(tok['attention_mask'],z['attention_mask']);assert z['image_grid_thw'].tolist()==[[1,14,14]]*5 and z['attention_mask'][:,-1].tolist()==[1]*5
                    assert int(np.sum(z['input_ids']==p.tokenizer.convert_tokens_to_ids('<|image_pad|>')))==245
                    for key,shape in [('H',(5,448,128)),('V',(5,2048)),('L',(5,2048))]:
                        a=z[key];assert a.shape==shape and a.dtype==np.float32 and np.isfinite(a).all();features[task['task_id']].setdefault(view+'_'+key,[]).append(a.copy())
                    if pos[0]==(0 if phase=='support' else 25):
                        for i,key in enumerate(row['image_keys']):
                            with Image.open(reg[key]['path']) as im:batch[i][0]['content'][0]['image']=im.convert('RGB').resize((257,257),Image.Resampling.BILINEAR).crop((16,16,240,240))
                        native=p.apply_chat_template(batch,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt',padding=True)
                        for key in ['input_ids','attention_mask','image_grid_thw']:np.testing.assert_array_equal(z[key],native[key].numpy())
                        assert hashlib.sha256(native['pixel_values'].numpy().tobytes()).hexdigest()==row['pixel_values_sha256'];full_count+=1
                native_count+=1
        for task in tasks:
            data=features[task['task_id']]
            for key,parts in data.items():data[key]=np.concatenate(parts)
            np.testing.assert_array_equal(data['TC_V'],data['DC_V'])
        # Support predictions, head selection and every control are re-fitted on24.
        labels=np.repeat(np.arange(5),5);support=summary['support_screen'];srows=[];parities=[]
        for task,expected in zip(tasks,support['episodes']):
            tid=task['task_id'];data=features[tid];pred={};selection={}
            with np.load(task['cached']['output']) as z:f=z['frozen_F'][:25]
            for view in ['TC','DC']:
                ids=[0,64,128,192,256,320,384,447];parities.append(official_parity(data[view+'_H'][:25,ids],labels,data[view+'_H'][:3,ids],cfg,run/'reference/classifier.py'))
            for i in range(25):
                tr=np.array([j for j in range(25) if j!=i]);y=labels[tr]
                for view in ['TC','DC']:
                    heads=data[view+'_H'][:25];phead,sel=spectral_gda(heads[tr],y,heads[i:i+1],cfg);selection.setdefault(view,[]).append(sel.tolist())
                    for name,s in head_scores(phead,sel,cfg).items():pred.setdefault(view+'_'+name,[]).append(int(s[0].argmax()))
                    for name in ['V','L']:
                        x=data[view+'_'+name][:25];pred.setdefault(view+'_'+name,[]).append(int(ridge(x,tr,y)[i].argmax()));sp,_=spectral_gda(x[tr,None,:],y,x[i:i+1,None,:],cfg);pred.setdefault(view+'_'+name+'_GDA',[]).append(int(sp[0,0].argmax()))
                pred.setdefault('F0',[]).append(int(ridge(f,tr,y)[i].argmax()));sp,_=spectral_gda(f[tr,None,:],y,f[i:i+1,None,:],cfg);pred.setdefault('F0_GDA',[]).append(int(sp[0,0].argmax()))
            assert pred==expected['predictions'];assert selection==expected['LOO_selected_heads']
            counts={k:int(np.sum(np.asarray(v)==labels)) for k,v in pred.items()};corr={k:int(np.sum((np.asarray(pred[k])==labels)&(np.asarray(pred['F0'])!=labels))) for k in cfg['support_screen']['branches']};assert counts==expected['correct_counts'] and corr==expected['corrections_over_F0'];srows.append(dict(dataset=task['dataset'],correct_counts=counts,corrections_over_F0=corr))
        spassed=[]
        for branch in cfg['support_screen']['branches']:
            obj=support['branches'][branch];by={d:sum(r['correct_counts'][branch] for r in srows if r['dataset']==d)/50 for d in cfg['datasets']};macro=sum(r['correct_counts'][branch] for r in srows)/200;cor=sum(r['corrections_over_F0'][branch] for r in srows);g=cfg['support_screen']['gates_each_branch'];tests=dict(macro=macro>=g['macro_accuracy_min'],medical=min(by['ISIC 2018 Task 3'],by['ChestX'])>=g['minimum_medical_domain_accuracy'],complement=cor>=g['frozen_global_CLIP_LOO_errors_corrected_minimum']);assert tests==obj['gates'] and all(tests.values())==obj['passed'] and by==obj['by_dataset_accuracy'] and macro==obj['macro_accuracy'] and cor==obj['corrections_over_F0'];spassed.append(obj['passed'])
        assert any(spassed)==support['passed'];assert m['query_images_inferred']==(600 if support['passed'] else 0)
        qs=summary['query_screen']
        if qs:
            truth=np.repeat(np.arange(5),15);counts_rows=[]
            for task,expected in zip(tasks,qs['episodes']):
                tid=task['task_id'];data=features[tid];scores={};sels={}
                with np.load(task['cached']['output']) as z:native=z['native_logits'][25:];f=z['frozen_F']
                scores['native']=native;scores['duplicate']=fusion(native,native)
                for view in ['TC','DC']:
                    hp,sel=spectral_gda(data[view+'_H'][:25],labels,data[view+'_H'][25:],cfg);sels[view]=sel.tolist()
                    for name,s in head_scores(hp,sel,cfg).items():key=view+'_'+name;scores[key]=s;scores['J_'+key]=fusion(native,s)
                    for name in ['V','L']:
                        x=data[view+'_'+name];sp,_=spectral_gda(x[:25,None,:],labels,x[25:,None,:],cfg)
                        for suffix,s in [('',ridge(x,np.arange(25),labels)[25:]),('_GDA',sp[:,0])]:key=view+'_'+name+suffix;scores[key]=s;scores['J_'+key]=fusion(native,s)
                sp,_=spectral_gda(f[:25,None,:],labels,f[25:,None,:],cfg)
                for suffix,s in [('',ridge(f,np.arange(25),labels)[25:]),('_GDA',sp[:,0])]:key='F0'+suffix;scores[key]=s;scores['J_'+key]=fusion(native,s)
                assert {k:v.argmax(1).tolist() for k,v in scores.items()}==expected['predictions'];assert sels==expected['selected_heads'];counts={k:int(np.sum(v.argmax(1)==truth)) for k,v in scores.items()}
                for view in ['TC','DC']:counts['J_'+view+'_RANDOM_mean']=sum(counts[f'J_{view}_RANDOM_{s}'] for s in cfg['HEC']['random_seeds'])/5
                assert counts==expected['correct_counts'];counts_rows.append(counts)
            rng=np.random.default_rng(cfg['query_screen']['statistics']['seed']);draws=rng.integers(0,2,(4000,4,2))
            def stat_check(obj,fn):
                a=np.array([[round(5*fn(c)) for task,c in zip(tasks,counts_rows) if task['dataset']==d] for d in cfg['datasets']],int);boot=np.stack([a[k][draws[:,k]].mean(1) for k in range(4)],1).mean(1)*100/375
                assert abs(obj['mean_pp']-a.mean()*100/375)<1e-12;np.testing.assert_allclose(obj['family_CI975_pp'],np.quantile(boot,[.0125,.9875]),atol=1e-12,rtol=0);np.testing.assert_allclose(obj['CI95_pp'],np.quantile(boot,[.025,.975]),atol=1e-12,rtol=0)
                assert obj['by_dataset_pp']=={d:float(a[k].mean()*100/375) for k,d in enumerate(cfg['datasets'])}
            for k,obj in qs['accuracy'].items():stat_check(obj,lambda c:c[k])
            branchpassed=[]
            for primary,obj in qs['branches'].items():
                tests={};g=cfg['query_screen']['gates_all_required']
                for ref,s in obj['deltas'].items():
                    stat_check(s,lambda c:c[primary]-c[ref]);threshold=g['native_gain_min_pp'] if ref=='native' else (g['selected_gain_over_all_and_random_min_pp'] if ref in ['J_DC_ALL','J_DC_RANDOM_mean'] else g['gain_over_each_ordinary_readout_min_pp']);tests['gain_'+ref]=s['mean_pp']>=threshold;tests['CI_'+ref]=s['family_CI975_pp'][0]>0
                values=list(obj['deltas']['native']['by_dataset_pp'].values());tests['positive_domains']=sum(v>0 for v in values)>=g['positive_domains_vs_native_min'];tests['worst_domain']=min(values)>=g['worst_domain_vs_native_min_pp'];tests['support_eligible']=support['branches'][primary[2:]]['passed'];assert tests==obj['gates'] and all(tests.values())==obj['passed'];branchpassed.append(obj['passed'])
            assert any(branchpassed)==qs['passed']==summary['continue_gate_met']
        else:assert not summary['continue_gate_met']
        gpu=sum(s['elapsed_seconds'] for k,s in m['stages'].items() if k.endswith('_GPU'));assert gpu<=900
        for phase in phases:
            s=m['stages'][phase+'_GPU'];assert s['status']=='completed' and s['all_parameter_hash_before']==s['all_parameter_hash_after'] and s['peak_GPU_reserved_bytes']<=5*1024**3;smoke=read(run/(phase+'_smoke.json'));assert smoke['status']=='passed' and sha(run/smoke['output'])==smoke['output_sha256']
        result=dict(status='passed',auditor_sha256=sha(__file__),CPU_seconds=time.monotonic()-start,command=[sys.executable,*sys.argv],native_batch_inputs_reconstructed=native_count,full_native_processor_rebuilds=full_count,independent_spectral_GDA_and_primal_SVD_all_predictions_exact=True,all_nested_LOO_head_selection_exact=True,official_AST_parity_checks=parities,conditional_query_predictions_and_family_CIs_verified=bool(qs),cumulative_GPU_seconds=gpu,baseline_preserved=True)
        write(run/'audit.json',result);m.update(status='completed_audited',audit=result);write(run/'metadata.json',m);summary.update(status='completed_audited',audit=result,git_commit=m['git_commit'],source_hashes=m['source_hashes'],data_registry_sha256=m['images_sha256'],tasks_sha256=m['tasks_sha256'],model_manifest_sha256=m['model_manifest_sha256']);write(run/'summary.json',summary);write(ROOT/'experiments/results/vlm_head_evidence_20261019.json',summary);print(json.dumps({k:v for k,v in result.items() if k!='official_AST_parity_checks'}),flush=True)
    except BaseException as error:
        write(run/'audit_failure.json',dict(type=type(error).__name__,message=str(error),CPU_seconds=time.monotonic()-start));raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);a=ap.parse_args();audit(a.run.resolve())
