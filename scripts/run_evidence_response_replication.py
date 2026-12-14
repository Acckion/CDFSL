"""Same finite response function, same characterized64tasks; no new loss."""
import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
import torch
import run_evidence_response_intervention as old
from run_kd_readout_replication import ROOT, read, write, sha, timer
from run_atha_specificity import state_hash
from student_evidence_response import (image_tensors, npdata, softmax, metric_arrays,
                                       predict, load_model, full_state_hash)
from evidence_response_intervention import response_targets

CONFIG = ROOT/'experiments/configs/evidence_response_replication.json'


def prepare():
    started=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    pr,raw=ROOT/cfg['probe_run'],ROOT/cfg['raw_run']
    pm,rm=read(pr/'metadata.json'),read(raw/'metadata.json')
    pinned=[]
    for parent,meta in [(pr,pm),(raw,rm)]:
        assert meta['status']=='completed_audited' and read(parent/'audit.json')['status']=='passed'
        assert sha(parent/'audit.json')==meta['audit_sha256']
        pinned.extend(parent/n for n in ['metadata.json','audit.json','tasks.json'])
    pinned.append(ROOT/cfg['evidence_record'])
    tasks,images=read(pr/'tasks.json'),read(pr/'images.json')
    assert len(tasks)==64 and set(t['dataset'] for t in tasks)==set(cfg['datasets'])
    assert all(sorted(t['episode_id'] for t in tasks if t['dataset']==d)==cfg['episode_ids'] for d in cfg['datasets'])
    rawtasks={t['task_id']:t for t in read(raw/'tasks.json')}
    rawrows={(r['task_id'],r['condition']):r for r in old_rows(raw/'full_conditions.jsonl')}
    heads={r['task_id']:r for r in read(pr/'inputs.json')};probes={r['task_id']:r for r in read(pr/'outputs.json')}
    rawtargets=npdata(raw/'teacher_targets.npz')
    pinned += [pr/n for n in ['images.json','inputs.json','outputs.json']]+[raw/n for n in ['full_conditions.jsonl','teacher_targets.npz']]
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_evidence_response_replication')
    run.mkdir();(run/'teacher').mkdir()
    from data.datamgr import TransformLoader
    transform=TransformLoader(224).get_composed_transform(aug=False)
    inputs=[];values={};reports={};maximum=0.
    for task in tasks:
        tid=task['task_id'];ref=rawtasks[tid]
        for k in ['image_keys','class_names','assignments','initialization_seed','optimizer_seed']:assert task[k]==ref[k]
        head,out=heads[tid],probes[tid]
        hp=pr/head['head_path'];assert sha(hp)==head['head_sha256'];pinned.append(hp)
        for k in ['path','inputs_path','response_path']:
            q=pr/out[k];hk={'path':'sha256','inputs_path':'inputs_sha256','response_path':'response_sha256'}[k]
            assert sha(q)==out[hk];pinned.append(q)
        h=npdata(hp);changedfeatures=npdata(pr/out['path'],['changed'])['changed']
        altered=[]
        for v in range(2):
            x=changedfeatures[:,v].astype(float);x/=np.linalg.norm(x,axis=1,keepdims=True)
            altered.append(np.array([(x-h['mu'][f])/h['scale'][f]@h['w'][f]+.2 for f in range(5)]))
        teacher=dict(original=4*h['z'],changed=4*np.stack(altered,axis=2),pair=h['pair'],direction=h['direction'])
        targets,q,order,den=response_targets(teacher,tid,cfg['permutation_seed'],cfg['objective']['energy_floor'])
        maximum=max(maximum,float(np.max(abs(q-rawtargets[tid+'__RAW_full']))));assert maximum<3e-12
        teacher['own_RAW_full']=.5*np.eye(5)[np.arange(25)//5]+.5*q
        packet=run/'teacher'/(tid+'.npz');np.savez_compressed(packet,**teacher)
        for c,r in targets.items():values[tid+'__'+c]=r
        values[tid+'__point_q']=q;reports[tid]=dict(order=order.tolist(),denominator=den,response_energy=float(np.mean(targets['response']**2)))
        states={}
        for c in cfg['baseline_conditions']:
            row=task['cached'] if c=='native' else rawrows[tid,c]
            cp=Path(row['adapters']) if c=='native' else raw/row['adapters']
            pred=Path(row['output']) if c=='native' else raw/row['output']
            assert sha(cp)==row['adapters_sha256'] and sha(pred)==row['output_sha256'];pinned += [cp,pred]
            ck=torch.load(cp,map_location='cpu',weights_only=True);names=sorted(ck['trained']);assert len(names)==145
            assert set(names)==set(task['cached']['trainable_names'])
            assert state_hash(ck['initial'],names)==row['initial_adapters_sha256']==task['cached']['initial_adapters_sha256']
            assert state_hash(ck['trained'],names)==row['trained_adapters_sha256']
            states[c]=dict(checkpoint=str(cp),checkpoint_sha256=sha(cp),original_logits=str(pred),original_logits_sha256=sha(pred),
                           key='native_logits' if c=='native' else 'logits',initial_hash=row['initial_adapters_sha256'],
                           trained_hash=row['trained_adapters_sha256'],initialization_seed=task['initialization_seed'])
            del ck
        records=read(pr/out['inputs_path'])['interventions'];xx,hashes=image_tensors(task,images,records)
        for i,key in enumerate(task['image_keys']):
            from PIL import Image
            with Image.open(images[key]['path']) as im:expected=transform(im.convert('RGB'))
            torch.testing.assert_close(xx[i,0],expected,atol=0,rtol=0)
        inputs.append(dict(task_id=tid,teacher_path=str(packet.relative_to(run)),teacher_sha256=sha(packet),
                           probe_input_path=str(pr/out['inputs_path']),probe_input_sha256=out['inputs_sha256'],states=states,input_hashes=hashes))
        del xx,altered,changedfeatures
    smoke=old.toy_smoke();smoke.update(all6400_original_input_tensors_bitexact=True,teacher_point_target_max_error=maximum,checkpoint_states_verified=128)
    sources=['scripts/run_evidence_response_replication.py','scripts/audit_evidence_response_replication.py',
             'scripts/run_evidence_response_intervention.py','scripts/evidence_response_intervention.py',
             'scripts/student_evidence_response.py','scripts/run_kd_readout_replication.py','scripts/run_atha_specificity.py',
             'scripts/run_kd_image_binding.py','scripts/compare_adaptation.py','scripts/resolution_information.py',
             str(CONFIG.relative_to(ROOT)),'docs/EXPERIMENT_RULES.md','docs/literature/probe_transfer_followup_20261021.json']
    for name in sources:
        dest=run/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
    for n,v in [('tasks.json',tasks),('images.json',images),('inputs.json',inputs),('targets.json',reports),('CPU_smoke.json',smoke)]:write(run/n,v)
    np.savez_compressed(run/'targets.npz',**values)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    parents={str(p):sha(p) for p in dict.fromkeys(pinned)}
    for row in images.values():assert sha(row['path'])==row['sha256']
    m=dict(status='registered',registered_UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
           source_hashes={p:sha(ROOT/p) for p in sources},parent_hashes=parents,
           artifacts={p:sha(run/p) for p in ['tasks.json','images.json','inputs.json','targets.json','targets.npz','CPU_smoke.json']},
           weights=rm['weights'],weights_sha256=rm['weights_sha256'],source_provenance=rm['source_provenance'],imported_source_sha256=rm['imported_source_sha256'],
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,
           CPU_prepare_seconds=time.monotonic()-started,prepare_command=[sys.executable,*sys.argv],stages={},failures=[],training_core=cfg['pilot_run']+'/source/scripts/evidence_response_intervention.py')
    assert sha(ROOT/'scripts/evidence_response_intervention.py')==sha(ROOT/m['training_core'])
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=cfg['budget']['host_memory_GiB']*1024**3
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(run=str(run.relative_to(ROOT)),status=m['status'],tasks=64,formal_fits=64,CPU_prepare_seconds=m['CPU_prepare_seconds'])),flush=True)


def old_rows(path):return [json.loads(s) for s in Path(path).read_text().splitlines()]


def baseline_replay(run):
    m=read(run/'metadata.json');cfg=m['config'];b=cfg['budget'];assert 'baseline' not in m['stages']
    assert m['stages']['replay']['status']=='completed'
    left=b['GPU_total_seconds_including_smoke_replay']-sum(s['elapsed_seconds'] for s in m['stages'].values())
    assert left>0 and os.environ['CUDA_VISIBLE_DEVICES']==str(b['physical_GPU']);timer(left);started=time.monotonic()
    r=dict(status='running',completed_states=0,command=[sys.executable,*sys.argv]);m['stages']['baseline']=r
    def save():
        r['elapsed_seconds']=time.monotonic()-started;r['peak_host_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        assert r['peak_host_RSS_bytes']<=b['host_memory_GiB']*1024**3;write(run/'metadata.json',m)
    save()
    try:
        old.verify(run,m);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(b['GPU_memory_GiB']*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=b['minimum_free_GiB']*1024**3
        r.update(GPU_name=torch.cuda.get_device_name(),initial_free_bytes=free,CUDA_build=torch.version.cuda,visible_devices=os.environ['CUDA_VISIBLE_DEVICES'])
        (run/'baseline_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict();images=read(run/'images.json');inputs={v['task_id']:v for v in read(run/'inputs.json')}
        (run/'baseline_outputs').mkdir();outputs=[]
        for task in read(run/'tasks.json'):
            tid=task['task_id'];item=inputs[tid];views,hashes=image_tensors(task,images,read(item['probe_input_path'])['interventions']);assert hashes==item['input_hashes']
            packed=torch.cat([views[:,0],views[:,1:].reshape(200,3,224,224)])
            for c in cfg['baseline_conditions']:
                model,params=load_model(task,item['states'][c],state);before=full_state_hash(model);logits=predict(model,params,packed)
                arch=item['states'][c];np.testing.assert_array_equal(logits[:100],npdata(arch['original_logits'],[arch['key']])[arch['key']])
                after=full_state_hash(model);assert before==after and all(p.grad is None for p in model.parameters())
                path=run/'baseline_outputs'/(tid+'_'+c+'.npz');np.savez_compressed(path,original=logits[:100],changed=logits[100:].reshape(100,2,5))
                outputs.append(dict(task_id=tid,condition=c,output=str(path.relative_to(run)),output_sha256=sha(path),checkpoint_sha256=arch['checkpoint_sha256'],
                                    evaluation_state_hash_before=before,evaluation_state_hash_after=after,original_logits_bitexact=True))
                r['completed_states']+=1;del model,params,logits;gc.collect();torch.cuda.empty_cache()
            write(run/'baseline_outputs.json',outputs);save();del views,packed
            print(json.dumps(dict(stage='baseline',completed_states=r['completed_states'],elapsed_seconds=r['elapsed_seconds'])),flush=True)
        r.update(status='completed',peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved());assert r['completed_states']==128
        assert r['peak_GPU_reserved_bytes']<=b['GPU_memory_GiB']*1024**3
        m.update(status='baseline_completed',baseline_outputs_sha256=sha(run/'baseline_outputs.json'));save()
    except BaseException as err:
        r['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage='baseline',type=type(err).__name__,message=str(err)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def summarize(episodes,cfg):
    n=cfg['statistics']['episodes_per_dataset'];draws=np.random.default_rng(cfg['statistics']['seed']).integers(n,size=(cfg['statistics']['bootstrap_samples'],4,n))
    def array(c,k):return np.array([[e['metrics'][c][k] for e in episodes if e['dataset']==d] for d in cfg['datasets']])
    def stats(v):
        bs=np.stack([v[i][draws[:,i]].mean(1) for i in range(4)]).mean(0)
        return dict(mean=float(v.mean()),descriptive_CI95=np.quantile(bs,[.025,.975]).tolist(),family_CI97_5=np.quantile(bs,[.0125,.9875]).tolist(),
                    by_dataset={d:float(v[i].mean()) for i,d in enumerate(cfg['datasets'])})
    metrics={c:{k:stats(array(c,k)) for k in episodes[0]['metrics'][c]} for c in episodes[0]['metrics']}
    contrasts={c:{k:stats(array('response',k)-array(c,k)) for k in ['query_accuracy_pp','support_response_MSE','query_response_MSE','query_logit_response_cosine']} for c in cfg['baseline_conditions']}
    fusion={c:stats(np.array([[e['fusion_accuracy_pp'][c] for e in episodes if e['dataset']==d] for d in cfg['datasets']])) for c in ['response','RAW_full']}
    return dict(metrics=metrics,contrasts=contrasts,fixed_native_fusion=fusion)


def analyze(run):
    started=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='full_completed';timer(cfg['budget']['CPU_analysis_seconds']);old.verify(run,m)
    outputs={(v['task_id'],v['condition']):v for v in old_rows(run/'full_conditions.jsonl')+read(run/'baseline_outputs.json')}
    inputs={v['task_id']:v for v in read(run/'inputs.json')};reports=read(run/'targets.json');episodes=[]
    for task in read(run/'tasks.json'):
        tid=task['task_id'];teacher=npdata(run/inputs[tid]['teacher_path']);per={};pred={};logits={};tq=softmax(teacher['original']);tv=softmax(teacher['changed']);tr=.5*(tv-tq[:,:,None]);den=reports[tid]['denominator']
        for c in cfg['conditions']+cfg['baseline_conditions']:
            row=outputs[tid,c];assert sha(run/row['output'])==row['output_sha256'];z=npdata(run/row['output']);logits[c]=z['original']
            p=softmax(z['original']);pv=softmax(z['changed']);errors=(((pv-p[:,None])[None]-tr)**2).mean((2,3))/den
            own=teacher['own_RAW_full'];fit=float(np.mean(np.sum(own*(np.log(own)-np.log(p[:25])),axis=1)))
            previous=metric_arrays(z['original'].astype(float),z['changed'].astype(float),teacher)
            per[c]=dict(support_response_MSE=float(errors[np.arange(25)%5,np.arange(25)].mean()),query_response_MSE=float(errors[:,25:].mean()),
                        support_mixed_target_KL=fit,support_logit_response_cosine=float(previous['direction_cosine'][:25].mean()),
                        query_logit_response_cosine=float(previous['direction_cosine'][25:].mean()),query_probability_response_cosine=float(previous['probability_cosine'][25:].mean()),
                        query_accuracy_pp=float(np.mean(z['original'][25:].argmax(1)==np.arange(75)//15)*100))
            pred[c]=z['original'][25:].argmax(1)
        def unit(z):
            a=z[25:].astype(float);a-=a.mean(1,keepdims=True);r=np.linalg.norm(a,axis=1,keepdims=True);assert np.all(r>1e-12);return a/r
        fusion={c:float(np.mean((.5*unit(logits['native'])+.5*unit(logits[c])).argmax(1)==np.arange(75)//15)*100) for c in ['response','RAW_full']}
        truth=np.arange(75)//15;native=pred['native']==truth;pair=teacher['pair'][25:];preferred=np.where(teacher['direction'][25:]>0,pair[:,0],pair[:,1]);allteacher=(teacher['original'][:,25:].argmax(2)==truth).all(0)
        strata={name:dict(n=int(mask.sum()),correct={c:int(np.sum((v==truth)&mask)) for c,v in pred.items()}) for name,mask in [
            ('teacher_preferred_correct',preferred==truth),('teacher_preferred_wrong',preferred!=truth),('native_and_allteacher_correct',native&allteacher)]}
        episodes.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],metrics=per,fusion_accuracy_pp=fusion,strata=strata,
            native_changes={c:dict(breaks=int(np.sum(native&(v!=truth))),rescues=int(np.sum(~native&(v==truth)))) for c,v in pred.items()}))
    result=dict(status='completed_pending_audit',episodes=episodes,**summarize(episodes,cfg),data_role=cfg['data_role'],new_method_claim=False)
    write(run/'summary.json',result);m.update(status='completed_pending_audit',summary_sha256=sha(run/'summary.json'),CPU_analysis_seconds=time.monotonic()-started,analysis_command=[sys.executable,*sys.argv]);write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(status=m['status'],contrasts=result['contrasts']),ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','replay','baseline','full','analyze']);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=='baseline':baseline_replay(a.run.resolve())
    elif a.stage=='analyze':analyze(a.run.resolve())
    else:
        if a.stage=='full':assert read(a.run/'metadata.json')['stages']['baseline']['status']=='completed'
        old.execute(a.run.resolve(),a.stage)
        m=read(a.run/'metadata.json');rr=old_rows(a.run/(a.stage+'_conditions.jsonl'))
        m['stages'][a.stage]['peak_GPU_reserved_bytes']=max(r['peak_GPU_reserved_bytes'] for r in rr)
        m['stages'][a.stage]['peak_scope']='Maximum recorded per-fit reserved peak;pre-fit technical smoke peak not separately sampled.3GiB allocator cap applies throughout.'
        write(a.run/'metadata.json',m)
