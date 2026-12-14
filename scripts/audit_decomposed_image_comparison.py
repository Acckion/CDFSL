"""Independent representatives, native inputs, scalar contrasts and event statistics."""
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
def unit(x):
    x=np.asarray(x,float);norm=np.sqrt(np.sum(x*x,axis=-1,keepdims=True));return x/np.maximum(norm,1e-12)
def mix(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);return .5*(unit(a-a.mean(-1,keepdims=True))+unit(b-b.mean(-1,keepdims=True)))


def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];s=read(run/'summary.json');st=m['stages']['diagnostic'];assert m['status']=='completed_pending_audit' and st['status']=='completed'
    def timeout(*_):raise TimeoutError('Predeclared180second independent CPU audit cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_independent_audit_max_seconds'])
    try:
        for path,h in m['source_hashes'].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
        for path,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h
        for name,h in m['registry_hashes'].items():assert sha(run/name)==h
        source=ROOT/cfg['source_run']
        for name,h in m['source_run_hashes'].items():assert sha(source/name)==h
        previous=read(source/'summary.json');assert previous['status']=='completed_audited' and read(source/'audit.json')['status']=='passed'
        folder=ROOT/cfg['model_folder'];assert sha(folder/'download_manifest.json')==m['model_manifest_sha256']
        for item in m['model_files']:assert sha(folder/item['name'])==item['sha256']
        tasks=read(run/'tasks.json');assert tasks==read(source/'tasks.json');lookup={t['task_id']:t for t in tasks};reg=read(run/'images.json');plans=read(run/'plan.json');expected_plans={};visual={}
        for task in tasks:
            tid=task['task_id'];assert sha(run/(tid+'_visual.npz'))==m['visual_hashes'][tid]
            with np.load(run/(tid+'_visual.npz')) as z:v=z['V'].copy()
            original=[]
            for phase in ['support','query']:
                records=sorted([r for r in read(source/(phase+'_features.json')) if r['task_id']==tid and r['view']=='DC'],key=lambda r:r['positions'][0])
                for row in records:
                    assert sha(source/row['output'])==row['output_sha256']
                    with np.load(source/row['output']) as z:original.append(z['V'].copy())
            np.testing.assert_array_equal(v,np.concatenate(original));v=unit(v);visual[tid]=v
            pv=m['source_provenance'][task['dataset']];data=ROOT/'datasets'/pv['disk'];assert sha(data/'novel.json')==pv['index_sha256'] and sha(data/'episodes_5shot_seed0.json')==pv['manifest_sha256']
            for key in ['output','adapters']:assert sha(task['cached'][key])==task['cached'][key+'_sha256']
            for split,positions in [('support',range(25)),('query',cfg['conditional_query']['positions'])]:
                for i in positions:
                    reps=[]
                    for c in range(5):
                        candidates=[j for j in range(5*c,5*c+5) if j!=i];mean=unit(np.sum(v[candidates],axis=0));vals=[float(np.dot(v[j],mean)) for j in candidates];reps.append(candidates[int(np.argmax(vals))])
                    case_id=tid+f'_{split}_{i:03d}';expected_plans[case_id]=dict(representatives=reps,cosine=[float(np.dot(v[j],v[i])) for j in reps],position=i,split=split,task_id=tid)
        assert len(plans)==280 and len({c['case_id'] for c in plans})==280
        for case in plans:
            e=expected_plans[case['case_id']];assert case['representatives']==e['representatives'] and case['position']==e['position'] and case['split']==e['split'] and case['task_id']==e['task_id'];np.testing.assert_allclose(case['cosine_scores'],e['cosine'],atol=1e-12,rtol=0)
        from transformers import AutoProcessor
        p=AutoProcessor.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False,min_pixels=50176,max_pixels=50176);p.tokenizer.padding_side='left';ids=[p.tokenizer.encode(v,add_special_tokens=False) for v in ['yes','Yes','no','No']];assert all(len(v)==1 for v in ids);ids=[v[0] for v in ids];assert ids==m['binary_token_ids'];pictures={};pixels={}
        for key,item in reg.items():
            assert sha(item['path'])==item['sha256'] and sha(run/item['pixel_cache'])==item['pixel_cache_sha256']
            with Image.open(item['path']) as im:im=im.convert('RGB').resize((257,257),Image.Resampling.BILINEAR).crop((16,16,240,240))
            assert hashlib.sha256(np.asarray(im).tobytes()).hexdigest()==item['crop224_sha256'];native=p.image_processor(images=[im],return_tensors='pt')['pixel_values'].numpy();cached=np.load(run/item['pixel_cache']);np.testing.assert_array_equal(native,cached);pictures[key]=im;pixels[key]=native
        rows=[json.loads(line) for line in (run/'predictions.jsonl').read_text().splitlines()];sr=[r for r in rows if r['split']=='support'];qr=[r for r in rows if r['split']=='query'];assert len(sr)==200==st['support_cases_completed'] and len(qr)==m['query_images_inferred']==st['query_cases_completed'];assert len(qr)==(80 if s['support_screen']['passed'] else 0)
        assert [r['split'] for r in rows]==['support']*200+['query']*len(qr);scores={};masses=[];maxerr=0.;full_rebuilds=0
        for row in rows:
            case=next(c for c in plans if c['case_id']==row['case_id']);assert all(row[k]==v for k,v in case.items());task=lookup[row['task_id']];query=task['image_keys'][row['position']];ordered=[]
            for j in row['representatives']:
                ref=task['image_keys'][j];ordered.extend([(ref,query),(query,ref)])
            prompt=cfg['prompts'][task['dataset']];dummy=Image.new('RGB',(224,224));batch=[[dict(role='user',content=[dict(type='image',image=dummy),dict(type='image',image=dummy),dict(type='text',text=prompt)])] for _ in ordered];prompts=p.apply_chat_template(batch,tokenize=False,add_generation_prompt=True);assert prompts==row['prompts'] and [hashlib.sha256(v.encode()).hexdigest() for v in prompts]==row['prompt_sha256'];tok=p.tokenizer([v.replace('<|image_pad|>','<|image_pad|>'*49) for v in prompts],padding=True,return_tensors='np');pix=np.concatenate([pixels[key] for pair in ordered for key in pair]);assert hashlib.sha256(pix.tobytes()).hexdigest()==row['pixel_values_sha256'];assert sha(run/row['output'])==row['output_sha256']
            with np.load(run/row['output']) as z:
                np.testing.assert_array_equal(z['input_ids'],tok['input_ids']);np.testing.assert_array_equal(z['attention_mask'],tok['attention_mask']);assert z['image_grid_thw'].tolist()==[[1,14,14]]*20 and z['attention_mask'][:,-1].tolist()==[1]*10;assert int(np.sum(z['input_ids']==p.tokenizer.convert_tokens_to_ids('<|image_pad|>')))==980
                a=z['selected_logits'].astype(float);assert a.shape==(10,4) and np.isfinite(a).all();contrast=np.logaddexp(a[:,0],a[:,1])-np.logaddexp(a[:,2],a[:,3]);pair=np.array([sum(contrast[2*c:2*c+2])/2 for c in range(5)]);raw=np.array([sum(a[2*c:2*c+2,1])/2 for c in range(5)]);np.testing.assert_allclose(pair,row['pair_scores'],atol=1e-11,rtol=0);np.testing.assert_array_equal(raw,row['raw_yes_scores']);maxerr=max(maxerr,float(np.max(abs(pair-row['pair_scores']))));mass=np.exp(np.logaddexp(np.logaddexp(a[:,0],a[:,1]),np.logaddexp(a[:,2],a[:,3]))-z['full_vocabulary_logsumexp']);np.testing.assert_allclose(mass,row['binary_mass'],atol=1e-11,rtol=0)
                if row['split']=='support':masses.extend(mass.tolist())
                if row['position'] in [0,25]:
                    logits=z['logits'].astype(float);np.testing.assert_array_equal(logits[:,ids],a);norm=np.array([float(v.max())+math.log(math.fsum(np.exp(v-v.max()).tolist())) for v in logits]);np.testing.assert_allclose(norm,z['full_vocabulary_logsumexp'],atol=1e-11,rtol=0)
                    native=p.apply_chat_template([[dict(role='user',content=[dict(type='image',image=pictures[a]),dict(type='image',image=pictures[b]),dict(type='text',text=prompt)])] for a,b in ordered],tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt',padding=True)
                    for key in ['input_ids','attention_mask','image_grid_thw']:np.testing.assert_array_equal(z[key],native[key].numpy())
                    np.testing.assert_array_equal(pix,native['pixel_values'].numpy());full_rebuilds+=1
                scores[row['case_id']]=pair
        # Independent event-level support screen, using audited nested unary predictions.
        es=[]
        for task,expected in zip(tasks,s['support_screen']['episodes']):
            rr=[r for r in sr if r['task_id']==task['task_id']];assert [r['position'] for r in rr]==list(range(25));truth=np.repeat(np.arange(5),5);pred=np.array([scores[r['case_id']].argmax() for r in rr]);cos=[int(np.argmax(r['cosine_scores'])) for r in rr];vg=np.array(next(e for e in previous['support_screen']['episodes'] if e['task_id']==task['task_id'])['predictions']['DC_V_GDA']);e=dict(task_id=task['task_id'],dataset=task['dataset'],pair_correct=int(sum(pred==truth)),visual_GDA_correct=int(sum(vg==truth)),visual_GDA_errors_corrected=int(sum((pred==truth)&(vg!=truth))),pair_predictions=pred.tolist(),cosine_predictions=cos);assert e==expected;es.append(e)
        support=s['support_screen'];by={d:sum(e['pair_correct'] for e in es if e['dataset']==d)/50 for d in cfg['datasets']};macro=sum(e['pair_correct'] for e in es)/200;vmacro=sum(e['visual_GDA_correct'] for e in es)/200;cor=sum(e['visual_GDA_errors_corrected'] for e in es);mass=float(np.median(masses));g=cfg['support_screen']['gates_all_required'];tests=dict(macro=macro>=g['macro_accuracy_min'],medical=min(by['ISIC 2018 Task 3'],by['ChestX'])>=g['minimum_medical_domain_accuracy'],regret=vmacro-macro<=g['macro_regret_vs_visual_GDA_max'],complement=cor>=g['visual_GDA_errors_corrected_minimum'],binary_mass=mass>=g['median_native_yes_no_probability_mass_min']);assert tests==support['gates'] and all(tests.values())==support['passed'];assert by==support['by_dataset_accuracy'] and macro==support['macro_accuracy'] and vmacro==support['visual_GDA_macro_accuracy'] and cor==support['visual_GDA_errors_corrected'] and abs(mass-support['median_binary_mass'])<1e-11
        qs=s['query_screen']
        if qr:
            countrows=[]
            for task,expected in zip(tasks,qs['episodes']):
                rr=[r for r in qr if r['task_id']==task['task_id']];pos=np.array([r['position'] for r in rr]);assert pos.tolist()==cfg['conditional_query']['positions'];truth=(pos-25)//15;pair=np.stack([scores[r['case_id']] for r in rr]);cos=np.array([r['cosine_scores'] for r in rr])
                with np.load(task['cached']['output']) as z:native=z['native_logits'][pos]
                ss=dict(PAIR=pair,RAW_YES=np.array([r['raw_yes_scores'] for r in rr]),COS_MEDOID=cos,J_PAIR=mix(native,pair),J_COS_MEDOID=mix(native,cos),DUPLICATE=mix(native,native))
                for offset in [1,2,3,4]:ss[f'J_PERMUTED_{offset}']=mix(native,np.roll(pair,offset,axis=1))
                preds={k:v.argmax(1).tolist() for k,v in ss.items()};old=next(e for e in previous['query_screen']['episodes'] if e['task_id']==task['task_id'])
                for key in cfg['conditional_query']['controls']:
                    if key not in ['J_COS_MEDOID','J_PERMUTED_mean']:preds[key]=np.array(old['predictions'][key])[pos-25].tolist()
                assert preds==expected['predictions'] and preds['DUPLICATE']==preds['native'];counts={k:int(sum(np.asarray(v)==truth)) for k,v in preds.items()};counts['J_PERMUTED_mean']=sum(counts[f'J_PERMUTED_{o}'] for o in [1,2,3,4])/4;assert counts==expected['correct_counts'];countrows.append(counts)
            rng=np.random.default_rng(83460);draws=rng.integers(0,2,(4000,4,2))
            def verify_stat(obj,fn):
                a=np.array([[round(4*fn(c)) for t,c in zip(tasks,countrows) if t['dataset']==d] for d in cfg['datasets']],int);boot=np.stack([a[i][draws[:,i]].mean(1) for i in range(4)],1).mean(1)*2.5;assert abs(obj['mean_pp']-a.mean()*2.5)<1e-12;np.testing.assert_allclose(obj['CI95_pp'],np.quantile(boot,[.025,.975]),atol=1e-12,rtol=0);assert obj['by_dataset_pp']=={d:float(a[i].mean()*2.5) for i,d in enumerate(cfg['datasets'])}
            for k,obj in qs['accuracy'].items():verify_stat(obj,lambda c:c[k])
            tests={};g=cfg['conditional_query']['gates_all_required']
            for k,obj in qs['deltas'].items():verify_stat(obj,lambda c:c['J_PAIR']-c[k]);tests['gain_'+k]=obj['mean_pp']>=(g['native_gain_min_pp'] if k=='native' else g['gain_over_each_other_control_min_pp']);tests['CI_'+k]=obj['CI95_pp'][0]>0
            vs=list(qs['deltas']['native']['by_dataset_pp'].values());tests['positive_domains']=sum(v>0 for v in vs)>=g['positive_domains_vs_native_min'];tests['worst_domain']=min(vs)>=g['worst_domain_vs_native_min_pp'];assert tests==qs['gates'] and all(tests.values())==qs['passed']==s['continue_gate_met']
        else:assert qs is None and not s['continue_gate_met']
        assert st['elapsed_seconds']<=900 and st['peak_GPU_reserved_bytes']<=5*1024**3;assert st['all_parameter_hash_before']==st['all_parameter_hash_after']==m['source_model_parameter_hash'];smoke=read(run/'smoke.json');assert smoke['status']=='passed' and sha(run/'outputs/smoke.npz')==smoke['output_sha256'];assert read(run/'CPU_smoke.json')['status']=='passed'
        # Explicit zero-evidence policy preserves native predictions.
        example=np.array([[1.,2.,3.,4.,5.]]);assert mix(example,np.zeros_like(example)).argmax()==example.argmax()
        result=dict(status='passed',CPU_seconds=time.monotonic()-start,command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__),representative_plans_independently_rebuilt=280,pixel_cache_images_rebuilt=len(pixels),native_input_batches_verified=len(rows),full_native_processor_rebuilds=full_rebuilds,max_contrast_error=maxerr,support_events_and_gates_exact=True,conditional_query_events_CIs_and_gates_verified=bool(qr),no_original_query_inference_before_support_gate=True,source_unary_controls_reused_from_independently_audited_run=True,baseline_preserved=True)
        write(run/'audit.json',result);m.update(status='completed_audited',audit=result);write(run/'metadata.json',m);s.update(status='completed_audited',audit=result,source_hashes=m['source_hashes'],git_commit=m['git_commit'],registry_hashes=m['registry_hashes'],model_manifest_sha256=m['model_manifest_sha256']);write(run/'summary.json',s);write(ROOT/'experiments/results/decomposed_image_comparison_20261019.json',s);print(json.dumps(result),flush=True)
    except BaseException as error:
        write(run/'audit_failure.json',dict(type=type(error).__name__,message=str(error),CPU_seconds=time.monotonic()-start));raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);a=ap.parse_args();audit(a.run.resolve())
