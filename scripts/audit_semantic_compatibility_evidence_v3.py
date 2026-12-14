"""Independent native-input, primal calibration and integer-bootstrap audit."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import sys
import time
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for v in iter(lambda:f.read(1024*1024),b''):h.update(v)
    return h.hexdigest()


def independent_ridge(features,train,labels,regularizer=1.):
    features=np.asarray(features,float);x=features[train];mu=x.mean(0);x=x-mu;v=np.square(x).sum(1).mean();assert v>1e-12
    x=x/np.sqrt(v);z=(features-mu)/np.sqrt(v);y=np.eye(5)[labels];ym=y.mean(0)
    u,s,vt=np.linalg.svd(x,full_matrices=False);w=(vt.T*(s/(s*s+regularizer)))@u.T@(y-ym)
    return z@w+ym


def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];summary=read(run/'summary.json');st=m['stages']['diagnostic']
    assert m['status']=='completed_pending_audit' and st['status']=='completed'
    def timeout(*_):raise TimeoutError('Predeclared120second CPU audit budget')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,120)
    try:
        for path,h in m['source_hashes'].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
        for path,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h
        assert sha(run/'tasks.json')==m['tasks_sha256'] and sha(run/'images.json')==m['images_sha256']
        source=ROOT/cfg['source_run'];assert sha(source/'metadata.json')==m['source_metadata_sha256'] and sha(source/'audit.json')==m['source_audit_sha256'] and sha(source/'images.json')==m['source_images_sha256']
        prior=ROOT/cfg['previous_model_run'];assert sha(prior/'metadata.json')==m['previous_model_metadata_sha256'] and sha(prior/'audit.json')==m['previous_model_audit_sha256']
        folder=ROOT/cfg['model_folder'];assert sha(folder/'download_manifest.json')==m['model_manifest_sha256']
        for item in m['model_files']:assert sha(folder/item['name'])==item['sha256']
        tasks=read(run/'tasks.json');lookup={t['task_id']:t for t in tasks};original={t['task_id']:t for t in read(source/'tasks.json')};images=read(run/'images.json')
        assert len(tasks)==8 and set(images)=={key for t in tasks for key in t['image_keys']}
        for task in tasks:
            old=original[task['task_id']]
            for key in ['dataset','episode_id','image_keys','class_names','assignments']:assert task[key]==old[key]
            for key in ['output','adapters']:assert sha(task['cached'][key])==task['cached'][key+'_sha256']
            prov=m['source_provenance'][task['dataset']];data=ROOT/'datasets'/prov['disk']
            assert sha(data/'novel.json')==prov['index_sha256'] and sha(data/'episodes_5shot_seed0.json')==prov['manifest_sha256']
        from transformers import AutoProcessor
        p=AutoProcessor.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False,min_pixels=50176,max_pixels=50176);p.tokenizer.padding_side='left'
        ids=[p.tokenizer.encode(v,add_special_tokens=False) for v in ['yes','Yes','no','No']];assert all(len(v)==1 for v in ids);ids=[v[0] for v in ids];assert ids==m['binary_token_ids'] and len(set(ids))==4
        records=[json.loads(line) for line in (run/'predictions.jsonl').read_text().splitlines()];support=[r for r in records if r['split']=='support'];queries=[r for r in records if r['split']=='query']
        assert len(support)==st['support_images_completed']==200 and len(queries)==st['query_images_completed']==m['query_images_inferred']
        assert [r['split'] for r in records]==['support']*200+['query']*len(queries)
        assert len(queries)==(600 if read(run/'support_screen.json')['passed'] else 0)
        values={};mass=[];max_error=0.;pixel_cache={};full_rebuilds=0
        for row in records:
            task=lookup[row['task_id']];i=row['position'];key=row['image_key'];assert key==task['image_keys'][i] and row['dataset']==task['dataset']
            assert (i<25)==(row['split']=='support')
            if key not in pixel_cache:
                item=images[key];assert sha(item['path'])==item['sha256']
                with Image.open(item['path']) as im:im=im.convert('RGB').resize((257,257),Image.Resampling.BILINEAR).crop((16,16,240,240))
                assert hashlib.sha256(np.asarray(im).tobytes()).hexdigest()==item['crop224_sha256']
                pix=p.image_processor(images=[im],return_tensors='pt')['pixel_values'].numpy();pixel_cache[key]=hashlib.sha256(np.concatenate([pix]*5,axis=0).tobytes()).hexdigest()
            assert pixel_cache[key]==row['pixel_values_sha256']
            batch=[]
            # Reconstruct prompts from exactly one image and one candidate name.
            dummy=Image.new('RGB',(224,224))
            for name in task['class_names']:
                text='Does this image match the visual category "'+name.replace('_',' ')+'"? Reply with exactly one lowercase word: yes or no.'
                batch.append([dict(role='user',content=[dict(type='image',image=dummy),dict(type='text',text=text)])])
            prompts=p.apply_chat_template(batch,tokenize=False,add_generation_prompt=True)
            assert prompts==row['prompts'] and [hashlib.sha256(v.encode()).hexdigest() for v in prompts]==row['prompt_sha256']
            expanded=[v.replace('<|image_pad|>','<|image_pad|>'*49) for v in prompts];tok=p.tokenizer(expanded,padding=True,return_tensors='np')
            assert sha(run/row['output'])==row['output_sha256']
            with np.load(run/row['output']) as z:
                np.testing.assert_array_equal(tok['input_ids'],z['input_ids']);np.testing.assert_array_equal(tok['attention_mask'],z['attention_mask']);assert z['image_grid_thw'].tolist()==[[1,14,14]]*5
                assert int(np.sum(z['input_ids']==p.tokenizer.convert_tokens_to_ids('<|image_pad|>')))==245
                assert z['attention_mask'][:,-1].tolist()==[1]*5
                if i==0:
                    # Validate the cheaper tokenizer/pixel reconstruction against the full native processor.
                    with Image.open(images[key]['path']) as im:actual=im.convert('RGB').resize((257,257),Image.Resampling.BILINEAR).crop((16,16,240,240))
                    for b in batch:b[0]['content'][0]['image']=actual
                    native=p.apply_chat_template(batch,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt',padding=True)
                    for name in ['input_ids','attention_mask','image_grid_thw']:np.testing.assert_array_equal(z[name],native[name].numpy())
                    assert hashlib.sha256(native['pixel_values'].numpy().tobytes()).hexdigest()==row['pixel_values_sha256'];full_rebuilds+=1
                    logits=z['logits'].astype(float);np.testing.assert_array_equal(logits[:,ids],z['selected_logits']);norm=np.array([float(v.max())+math.log(math.fsum(np.exp(v-v.max()).tolist())) for v in logits])
                    np.testing.assert_allclose(norm,z['full_vocabulary_logsumexp'],atol=1e-11,rtol=0);assert logits.argmax(1).tolist()==row['top_token_ids']
                a=z['selected_logits'].astype(float);assert a.shape==(5,4) and np.isfinite(a).all();v=np.logaddexp(a[:,0],a[:,1])-np.logaddexp(a[:,2],a[:,3]);v-=v.mean()
                err=float(np.max(abs(v-row['contrast'])));max_error=max(max_error,err);np.testing.assert_allclose(v,row['contrast'],atol=1e-11,rtol=0)
                masses=np.exp(np.logaddexp.reduce(a,axis=1)-z['full_vocabulary_logsumexp']);np.testing.assert_allclose(masses,row['binary_mass'],atol=1e-11,rtol=0)
                if row['split']=='support':mass.extend(masses.tolist())
                values[(task['task_id'],i)]=v
        # Independent low-dimensional primal/SVD leave-one-out, no runner imports.
        labels=np.repeat(np.arange(5),5);srows=[];max_ridge=0.;expected_support=summary['support_screen']
        for task in tasks:
            tid=task['task_id'];mat=np.stack([values[(tid,i)] for i in range(25)])
            with np.load(task['cached']['output']) as z:c=z['initial_logits'][:25].astype(float)
            c-=c.mean(1,keepdims=True);pm=[];pc=[]
            for i in range(25):
                tr=np.delete(np.arange(25),i);pm.append(int(independent_ridge(mat,tr,labels[tr])[i].argmax()));pc.append(int(independent_ridge(c,tr,labels[tr])[i].argmax()))
            r=dict(task_id=tid,dataset=task['dataset'],VLM_LOO_correct=int(np.sum(np.array(pm)==labels)),CLIP5_LOO_correct=int(np.sum(np.array(pc)==labels)),CLIP5_errors_corrected=int(np.sum((np.array(pm)==labels)&(np.array(pc)!=labels))),VLM_LOO_predictions=pm,CLIP5_LOO_predictions=pc);srows.append(r)
        assert srows==expected_support['episodes'];by={d:sum(r['VLM_LOO_correct'] for r in srows if r['dataset']==d)/50 for d in cfg['datasets']};macro=sum(r['VLM_LOO_correct'] for r in srows)/200;corrected=sum(r['CLIP5_errors_corrected'] for r in srows);g=cfg['support_screen']['gates_all_required'];median=float(np.median(mass))
        sg=dict(macro=macro>=g['macro_VLM_LOO_accuracy_min'],minimum_domain=min(by.values())>=g['minimum_domain_VLM_LOO_accuracy'],complement=corrected>=g['frozen_CLIP5_LOO_errors_corrected_minimum'],binary_mass=median>=g['median_native_binary_mass_min']);sg={k:bool(v) for k,v in sg.items()}
        assert sg==expected_support['gates'] and all(sg.values())==expected_support['passed'];assert by==expected_support['by_dataset_VLM_LOO_accuracy'] and macro==expected_support['macro_VLM_LOO_accuracy'] and corrected==expected_support['CLIP5_errors_corrected'] and abs(median-expected_support['median_native_binary_mass'])<1e-11
        if queries:
            ep=summary['query_screen']['episodes'];qtruth=np.repeat(np.arange(5),15);allcounts=[]
            for ti,(task,e) in enumerate(zip(tasks,ep)):
                tid=task['task_id'];assert e['task_id']==tid;mat=np.stack([values[(tid,i)] for i in range(100)])
                with np.load(task['cached']['output']) as z:a=z['adapted_F'].astype(float);f=z['frozen_F'].astype(float);c=z['initial_logits'].astype(float);native=z['native_logits']
                c-=c.mean(1,keepdims=True);train=np.arange(25);norm={}
                for key,x in [('J',a),('M',mat),('C5',c),('F0',f)]:
                    centered=x-x[:25].mean(0);variance=np.square(centered[:25]).sum(1).mean();assert abs(variance-e['branch_support_variances'][key])<1e-12;norm[key]=centered/np.sqrt(variance)
                def fit(x,reg=1.):
                    y=np.eye(5)[labels];u,ss,vt=np.linalg.svd(x[:25],full_matrices=False);w=(vt.T*(ss/(ss*ss+reg)))@u.T@(y-.2);return x@w+.2
                scores={'primary':fit(np.c_[norm['J'],norm['M']]/np.sqrt(2)),'J_scaled':fit(norm['J']),'J_scaled_lambda2':fit(norm['J'],2.),'J_C5':fit(np.c_[norm['J'],norm['C5']]/np.sqrt(2)),'J_F0':fit(np.c_[norm['J'],norm['F0']]/np.sqrt(2)),'M_ridge':fit(norm['M']),'M_argmax':mat,'duplicate':fit(norm['J']),'native':native}
                for seed in cfg['conditional_query_screen']['negative_seeds']:
                    rng=np.random.default_rng(np.random.SeedSequence([seed,ti]));perm=np.arange(100);perm[:25]=rng.permutation(25);noise=rng.standard_normal(mat.shape)
                    for key,x in [('shuffle',mat[perm]),('noise',noise)]:
                        x=x-x[:25].mean(0);x=x/np.sqrt(np.square(x[:25]).sum(1).mean());scores[f'{key}_{seed}']=fit(np.c_[norm['J'],x]/np.sqrt(2))
                counts={}
                for name,s in scores.items():
                    preds=s[25:].argmax(1);assert preds.tolist()==e['query_predictions'][name];counts[name]=int(np.sum(preds==qtruth))
                for name in ['shuffle','noise']:counts[name+'_mean']=float(np.mean([counts[f'{name}_{seed}'] for seed in cfg['conditional_query_screen']['negative_seeds']]))
                assert counts==e['correct_counts'];allcounts.append(counts)
            rng=np.random.default_rng(83421);draws=rng.integers(0,2,(4000,4,2));ds=cfg['datasets'];qs=summary['query_screen']
            def verify_stats(obj,get):
                x=np.array([[round(5*get(counts)) for task,counts in zip(tasks,allcounts) if task['dataset']==d] for d in ds],int);boot=np.stack([x[k][draws[:,k,:]].mean(1) for k in range(4)],1).mean(1)
                assert abs(obj['mean_pp']-x.mean()*100/375)<1e-12;np.testing.assert_allclose(obj['paired_CI95_pp'],np.quantile(boot,[.025,.975])*100/375,atol=1e-12,rtol=0)
                for k,d in enumerate(ds):assert abs(obj['by_dataset_pp'][d]-x[k].mean()*100/375)<1e-12
            for k,s in qs['accuracy'].items():verify_stats(s,lambda c:c[k])
            for k,s in qs['primary_deltas'].items():verify_stats(s,lambda c:c['primary']-c[k])
            qg=cfg['conditional_query_screen']['gates_all_required'];tests={}
            for k,s in qs['primary_deltas'].items():
                t=qg['minimum_gain_over_native_and_normalized_joint_pp'] if k in ['native','J_scaled'] else qg['minimum_gain_over_each_semantic_and_negative_control_pp'];tests['gain_'+k]=s['mean_pp']>=t;tests['CI_'+k]=s['paired_CI95_pp'][0]>0
            v=list(qs['primary_deltas']['native']['by_dataset_pp'].values());tests['positive_domains']=sum(x>0 for x in v)>=qg['positive_domains_vs_native_min'];tests['worst_domain']=min(v)>=qg['worst_domain_vs_native_min_pp'];tests={k:bool(v) for k,v in tests.items()};assert tests==qs['gates'] and all(tests.values())==qs['passed']==summary['continue_gate_met']
        else:assert summary['query_screen'] is None and not summary['continue_gate_met']
        assert st['all_parameter_hash_before']==st['all_parameter_hash_after'] and read(run/'smoke.json')['status']=='passed'
        assert st['elapsed_seconds']<=900 and st['peak_GPU_reserved_bytes']<=5*1024**3
        result=dict(status='passed',auditor_sha256=sha(__file__),prior_audit_failures=[read(run/'audit_failure.json'),read(run/'audit_v2_failure.json')],repair_note='V3 retains the supported PyTorch image output and uses independent accurate math.fsum for the150k-vocabulary normalization audit; same tolerance, no inference, score or gate changes.',CPU_seconds=time.monotonic()-start,command=[sys.executable,*sys.argv],native_token_inputs_reconstructed=len(records),pixel_hashes_reconstructed=len(records),full_native_processor_rebuilds=full_rebuilds,max_contrast_error=max_error,independent_primal_SVD_LOO_predictions_exact=True,conditional_query_predictions_bootstraps_and_gates_verified=bool(queries),no_query_inference_before_support_gate=True)
        write(run/'audit.json',result);m.update(status='completed_audited',audit=result);write(run/'metadata.json',m);summary.update(status='completed_audited',audit=result,source_hashes=m['source_hashes'],git_commit=m['git_commit'],data_registry_sha256=m['images_sha256'],tasks_sha256=m['tasks_sha256'],model_manifest_sha256=m['model_manifest_sha256']);write(run/'summary.json',summary);write(ROOT/'experiments/results/semantic_compatibility_evidence_20261019.json',summary);print(json.dumps(result),flush=True)
    except BaseException as error:
        write(run/'audit_v3_failure.json',dict(type=type(error).__name__,message=str(error),CPU_seconds=time.monotonic()-start));raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);a=ap.parse_args();audit(a.run.resolve())
