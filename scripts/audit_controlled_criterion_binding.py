"""Independent CPU reconstruction of inputs, scoring, primal ridge and gates."""
import argparse
import hashlib
import json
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
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];summary=read(run/'summary.json');stage=m['stages']['diagnostic']
    assert m['status']=='completed_pending_audit' and stage['status']=='completed'
    def timeout(*_):raise TimeoutError('Fixed120second independent CPU audit cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,120)
    try:
        for path,h in m['source_hashes'].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
        for path,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h
        assert sha(run/'registry.json')==m['registry_sha256'] and sha(run/'probes.json')==m['probes_sha256']
        folder=ROOT/cfg['model_folder'];assert sha(folder/'download_manifest.json')==m['model_manifest_sha256']
        for item in m['model_files']:assert sha(folder/item['name'])==item['sha256']
        old=ROOT/cfg['previous_model_run'];assert sha(old/'metadata.json')==m['previous_metadata_sha256'] and sha(old/'audit.json')==m['previous_audit_sha256']
        reg=read(run/'registry.json');look={v['id']:v for v in reg['images']};assert len(look)==25
        assert {(v['color'],v['shape']) for v in look.values()}=={(c,s) for c in range(5) for s in range(5)}
        support=[v['id'] for v in reg['images'] if v['shape']!=(v['color']+1)%5];np.random.default_rng(2121).shuffle(support)
        query=[v['id'] for v in reg['images'] if v['shape']==(v['color']+1)%5]
        assert support==reg['support_order'] and query==reg['query_order'] and not set(support)&set(query)
        assert len(support)==20 and len(query)==5
        for attr in ['color','shape']:assert np.bincount([look[k][attr] for k in support]).tolist()==[4]*5
        pictures={}
        for key,item in look.items():
            assert sha(item['path'])==item['sha256']
            with Image.open(item['path']) as im:
                assert im.size==(256,256) and im.mode=='RGB';pictures[key]=im.resize((257,257),Image.Resampling.BILINEAR).crop((16,16,240,240))
            assert hashlib.sha256(np.asarray(pictures[key]).tobytes()).hexdigest()==item['crop224_sha256']
            # All objects stay inside the frame; no background-only crop or text-bearing border.
            array=np.asarray(pictures[key]);bg=np.asarray(cfg['stimuli']['background']);assert np.mean(np.all(array==bg,axis=2))>.3
            assert np.max(np.abs(array[0].astype(int)-bg))==0 and np.max(np.abs(array[-1].astype(int)-bg))==0
        from transformers import AutoProcessor
        p=AutoProcessor.from_pretrained(str(folder),trust_remote_code=False,local_files_only=True,min_pixels=50176,max_pixels=50176)
        codes='ABCDE';ids=[p.tokenizer.encode(v,add_special_tokens=False) for v in codes];assert all(len(v)==1 for v in ids)
        ids=[v[0] for v in ids];assert ids==m['code_token_ids'] and len(set(ids))==5
        records=[json.loads(line) for line in (run/'predictions.jsonl').read_text().splitlines()];probes=read(run/'probes.json')
        assert len(records)==len(probes)==stage['completed_forwards']==160
        instruction=('The class codes A, B, C, D, E are arbitrary names for five visual categories. '
                     'Images with the same code belong to the same category. Infer the query image\'s class '
                     'from the reference images. Reply with exactly one capital letter: A, B, C, D, or E. '
                     'Do not add any other text.')
        independent={};max_probability_error=0.
        for row,probe in zip(records,probes):
            assert all(row[k]==v for k,v in probe.items());kind=row['kind'];attr=row['criterion'];key=row['key'];mi=row['map_index'];mapping=cfg['label_maps'][mi]
            terms=cfg['stimuli']['colors' if attr=='color' else 'shapes']
            question=f'What is the {attr} of the single solid object in the query image? Answer options: '+'; '.join(f'{codes[mapping[i]]}: {term}' for i,term in enumerate(terms))+'. Reply with exactly one capital letter: A, B, C, D, or E. Do not add any other text.\nAnswer:'
            if kind=='single_fact':content=[dict(type='text',text='Query image:\n'),dict(type='image',image=pictures[key]),dict(type='text',text='\n'+question)];count=1
            elif kind=='oracle_table':
                def facts(k):return 'color='+cfg['stimuli']['colors'][look[k]['color']]+', shape='+cfg['stimuli']['shapes'][look[k]['shape']]
                text=instruction+'\n'
                for i,k in enumerate(support):text+='Reference %02d: '%(i+1)+facts(k)+'; Class code: '+codes[mapping[look[k][attr]]]+'\n'
                text+='Query (class code not given): '+facts(key)+'\nIts class code is:';content=[dict(type='text',text=text)];count=0
            else:
                assert kind in ['context_fact','visual_icl'] and key in query
                content=[dict(type='text',text=instruction+'\n')]
                for i,k in enumerate(support):content.extend([dict(type='text',text='Reference %02d:\n'%(i+1)),dict(type='image',image=pictures[k]),dict(type='text',text='\nClass code: '+codes[mapping[look[k][attr]]]+'\n')])
                content.extend([dict(type='text',text='Query image (class code not given):\n'),dict(type='image',image=pictures[key]),dict(type='text',text='\nIts class code is:' if kind=='visual_icl' else '\n'+question)]);count=21
            msg=[dict(role='user',content=content)];prompt=p.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
            assert prompt==row['prompt'] and hashlib.sha256(prompt.encode()).hexdigest()==row['prompt_sha256']
            native=p.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt')
            pixel_sha=hashlib.sha256(native['pixel_values'].numpy().tobytes()).hexdigest() if count else None;assert pixel_sha==row['pixel_values_sha256']
            assert sha(run/row['output'])==row['output_sha256']
            with np.load(run/row['output']) as z:
                for k in ['input_ids','attention_mask']:np.testing.assert_array_equal(z[k],native[k].numpy())
                assert z['image_grid_thw'].tolist()==[[1,14,14]]*count
                if count:np.testing.assert_array_equal(z['image_grid_thw'],native['image_grid_thw'].numpy())
                assert int((z['input_ids']==p.tokenizer.convert_tokens_to_ids('<|image_pad|>')).sum())==49*count
                logits=z['logits'].astype(np.float64);assert np.isfinite(logits).all();selected=logits[ids];values=np.exp(selected-selected.max());prob=(values/values.sum())[mapping]
                mass=np.exp(selected-logits.max()).sum()/np.exp(logits-logits.max()).sum();assert abs(mass-row['native_code_probability_mass'])<1e-12
                max_probability_error=max(max_probability_error,float(np.max(abs(prob-row['canonical_probabilities']))));np.testing.assert_allclose(prob,row['canonical_probabilities'],atol=1e-12,rtol=0)
                assert int(prob.argmax())==row['canonical_prediction'] and int(logits.argmax())==row['top_token_id'] and p.tokenizer.decode([int(logits.argmax())])==row['top_token_text']
                independent[(kind,attr,key,mi)]=prob
        expected={(kind,attr,key,mi) for kind in ['single_fact','context_fact','oracle_table','visual_icl'] for attr in ['color','shape'] for key in (list(look) if kind=='single_fact' else query) for mi in range(2)}
        assert set(independent)==expected
        acc={};consistency={};predictions={}
        for kind in ['single_fact','context_fact','oracle_table','visual_icl']:
            acc[kind]={};consistency[kind]={}
            for attr in ['color','shape']:
                keys=list(look) if kind=='single_fact' else query;good=[];same=[]
                for key in keys:
                    pair=[independent[(kind,attr,key,mi)] for mi in range(2)];pred=int(((pair[0]+pair[1])/2).argmax());predictions[(kind,attr,key)]=pred
                    good.append(pred==look[key][attr]);same.append(pair[0].argmax()==pair[1].argmax())
                acc[kind][attr]=float(np.mean(good));consistency[kind][attr]=float(np.mean(same))
        assert acc==summary['accuracy'] and consistency==summary['renaming_consistency']
        features=np.array([np.concatenate([(independent[('single_fact',a,key,0)]+independent[('single_fact',a,key,1)])/2 for a in ['color','shape']]) for key in look])
        with np.load(run/'measured_facts.npz') as z:np.testing.assert_array_equal(z['features'],features)
        positions={key:i for i,key in enumerate(look)};si=[positions[k] for k in support];qi=[positions[k] for k in query]
        x=features[si]-features[si].mean(0);q=features[qi]-features[si].mean(0);measured={};corrects={};max_ridge_error=0.
        for attr in ['color','shape']:
            y=np.eye(5)[[look[k][attr] for k in support]];w=np.linalg.solve(x.T@x+np.eye(10),x.T@(y-y.mean(0)));scores=q@w+y.mean(0)
            max_ridge_error=max(max_ridge_error,float(np.max(abs(scores-summary['measured_fact_ridge_scores'][attr]))));np.testing.assert_allclose(scores,summary['measured_fact_ridge_scores'][attr],atol=1e-12,rtol=0)
            corrects[attr]=scores.argmax(1)==np.array([look[k][attr] for k in query]);measured[attr]=float(np.mean(corrects[attr]))
        assert measured==summary['measured_fact_ridge_accuracy'];both=int(np.sum(corrects['color']&corrects['shape']));assert both==summary['measured_fact_queries_both_criteria_correct']
        visual_both=sum(all(predictions[('visual_icl',a,k)]==look[k][a] for a in ['color','shape']) for k in query);assert visual_both==summary['visual_icl_queries_both_criteria_correct']
        g=cfg['fixed_gates'];visual=np.mean(list(acc['visual_icl'].values()))
        gates=dict(single_facts=min(acc['single_fact'].values())>=g['single_fact_min_accuracy_each_attribute'],fact_renaming=min(consistency['single_fact'].values())>=g['single_fact_min_renaming_consistency_each_attribute'],contextual_facts=np.mean(list(acc['context_fact'].values()))>=g['context_fact_min_accuracy'],perfect_fact_reasoning=np.mean(list(acc['oracle_table'].values()))>=g['oracle_table_min_accuracy'],direct_visual_failure=visual<=g['visual_icl_max_accuracy_for_failure_screen'],measured_facts=np.mean(list(measured.values()))>=g['measured_fact_ridge_min_accuracy'],measured_advantage=100*(np.mean(list(measured.values()))-visual)>=g['measured_fact_minus_visual_min_pp'],both_criteria=both>=g['measured_fact_min_queries_correct_under_both_criteria'])
        gates={k:bool(v) for k,v in gates.items()};assert gates==summary['gates'] and all(gates.values())==summary['continue_gate_met']
        assert stage['all_parameter_hash_before']==stage['all_parameter_hash_after'] and read(run/'smoke.json')['status']=='passed'
        assert stage['elapsed_seconds']<=600 and stage['peak_GPU_reserved_bytes']<=5*1024**3 and not m['target_domain_images_or_labels_used'] and not m['baseline_parameters_changed']
        result=dict(status='passed',CPU_seconds=time.monotonic()-start,command=[sys.executable,*sys.argv],native_input_reconstructions=160,independent_primal_ridge=True,max_probability_error=max_probability_error,max_ridge_error=max_ridge_error,gates=gates)
        write(run/'audit.json',result);m['status']='completed_audited';m['audit']=result;write(run/'metadata.json',m)
        summary.update(status='completed_audited',audit=result,provenance=dict(git_commit=m['git_commit'],registry_sha256=m['registry_sha256'],probes_sha256=m['probes_sha256'],source_hashes=m['source_hashes'],model_manifest_sha256=m['model_manifest_sha256']))
        write(run/'summary.json',summary);write(ROOT/'experiments/results/controlled_criterion_binding_20261019.json',summary);print(json.dumps(result),flush=True)
    except BaseException as error:
        write(run/'audit_failure.json',dict(type=type(error).__name__,message=str(error),CPU_seconds=time.monotonic()-start));raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True,type=Path);args=parser.parse_args();audit(args.run.resolve())
