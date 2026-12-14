"""Finite common-reference versus norm-matched probability response experiment."""
import argparse
import contextlib
from datetime import datetime,timezone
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

import compare_adaptation as base
import response_reference_intervention as method
from evidence_response_intervention import technical_check
from run_evidence_response_intervention import quiet_model,verify
from run_kd_readout_replication import ROOT,read,write,sha,timer
from run_atha_specificity import state_hash
from run_kd_image_binding import pack_attention_tensor,unpack_attention_tensor
from student_evidence_response import image_tensors,npdata,predict,softmax

CONFIG=ROOT/'experiments/configs/response_reference_intervention.json'


def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]


def prepare():
    begin=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    parent=ROOT/cfg['parent_response_run'];pm=read(parent/'metadata.json')
    assert pm['status']=='completed_audited' and sha(parent/'audit.json')==pm['audit_sha256']
    assert read(parent/'audit.json')['status']=='passed'
    tasks=[t for t in read(parent/'tasks.json') if t['episode_id'] in cfg['episode_ids']]
    assert len(tasks)==16
    for d in cfg['datasets']:assert sorted(t['episode_id'] for t in tasks if t['dataset']==d)==cfg['episode_ids']
    allimages=read(parent/'images.json');keys={k for t in tasks for k in t['image_keys']};images={k:allimages[k] for k in keys}
    oldinputs={t['task_id']:t for t in read(parent/'inputs.json')}
    outputrows={(r['task_id'],r['condition']):r for r in rows(parent/'full_conditions.jsonl')+read(parent/'baseline_outputs.json')}
    oldtargets=npdata(parent/'targets.npz')
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_response_reference_intervention')
    run.mkdir();(run/'teacher').mkdir()
    pinned=[parent/n for n in ['metadata.json','audit.json','tasks.json','images.json','inputs.json','targets.npz','targets.json','full_conditions.jsonl','baseline_outputs.json']]
    measurement=ROOT/cfg['measurement_run'];pinned += [measurement/n for n in ['summary.json','episodes.json']]
    pinned += [ROOT/'experiments/results/response_reference_measurement_20261021.json']
    values={};reports={};inputs=[];states_checked=0
    for task in tasks:
        tid=task['task_id'];item=oldinputs[tid];tp=parent/item['teacher_path']
        assert sha(tp)==item['teacher_sha256'];pinned.append(tp)
        target=method.targets(npdata(tp));shutil.copyfile(tp,run/'teacher'/tp.name)
        for k,c in [('point_q','point_q'),('probability','response')]:np.testing.assert_array_equal(target[k],oldtargets[tid+'__'+c])
        for k in ['point_q','probability','common']:values[tid+'__'+k]=target[k]
        reports[tid]={k:target[k] for k in ['denominator_probability','denominator_common']}
        states={}
        for c in ['native','RAW_full','response']:
            row=outputrows[tid,c];evaluation=parent/row['output'];assert sha(evaluation)==row['output_sha256'];pinned.append(evaluation)
            if c=='response':
                cp=parent/row['adapters'];initial_hash=row['initial_adapters_sha256'];trained_hash=row['trained_adapters_sha256']
                entry=dict(checkpoint=str(cp),checkpoint_sha256=row['adapters_sha256'],original_logits=str(evaluation),original_logits_sha256=sha(evaluation),key='original',initial_hash=initial_hash,trained_hash=trained_hash)
            else:entry=dict(item['states'][c]);cp=Path(entry['checkpoint'])
            assert sha(cp)==entry['checkpoint_sha256'];pinned.append(cp)
            ck=torch.load(cp,map_location='cpu',weights_only=True);names=sorted(ck['trained'])
            assert len(names)==145 and state_hash(ck['initial'],names)==entry['initial_hash']==task['cached']['initial_adapters_sha256']
            assert state_hash(ck['trained'],names)==entry['trained_hash'];states_checked+=1;del ck
            entry.update(evaluation_output=str(evaluation),evaluation_output_sha256=sha(evaluation))
            assert sha(entry['original_logits'])==entry['original_logits_sha256'];pinned.append(Path(entry['original_logits']))
            states[c]=entry
        assert sha(item['probe_input_path'])==item['probe_input_sha256'];pinned.append(Path(item['probe_input_path']))
        views,hashes=image_tensors(task,images,read(item['probe_input_path'])['interventions'])
        assert hashes==item['input_hashes'];del views
        inputs.append(dict(task_id=tid,teacher_path='teacher/'+tp.name,teacher_sha256=sha(tp),
            probe_input_path=item['probe_input_path'],probe_input_sha256=item['probe_input_sha256'],states=states,input_hashes=hashes))
    smoke=method.cpu_smoke();smoke.update(input_assignments_bitexact=1600,checkpoint_states_checked=states_checked,old_probability_targets_bitexact=True)
    source=['scripts/run_response_reference_intervention.py','scripts/response_reference_intervention.py','scripts/audit_response_reference_intervention.py',
            'scripts/evidence_response_intervention.py','scripts/run_evidence_response_intervention.py','scripts/student_evidence_response.py',
            'scripts/run_kd_readout_replication.py','scripts/run_atha_specificity.py','scripts/run_kd_image_binding.py',
            'scripts/compare_adaptation.py','scripts/resolution_information.py','scripts/curate_evidence_response_replication.py',
            str(CONFIG.relative_to(ROOT)),'docs/EXPERIMENT_RULES.md','docs/literature/response_operating_point_20261021.json']
    for name in source:
        dest=run/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
    for n,v in [('tasks.json',tasks),('images.json',images),('inputs.json',inputs),('targets.json',reports),('CPU_smoke.json',smoke)]:write(run/n,v)
    np.savez_compressed(run/'targets.npz',**values)
    for n,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/n).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    meta=dict(status='registered',registered_UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
         source_hashes={p:sha(ROOT/p) for p in source},parent_hashes={str(p):sha(p) for p in dict.fromkeys(pinned)},
         artifacts={p:sha(run/p) for p in ['tasks.json','images.json','inputs.json','targets.json','targets.npz','CPU_smoke.json']},
         weights=pm['weights'],weights_sha256=pm['weights_sha256'],source_provenance=pm['source_provenance'],imported_source_sha256=pm['imported_source_sha256'],
         git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,
         norm_control_precision=smoke['norm_scope'],CPU_prepare_seconds=time.monotonic()-begin,prepare_command=[sys.executable,*sys.argv],stages={},failures=[])
    write(run/'metadata.json',meta);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(run=str(run.relative_to(ROOT)),status=meta['status'],tasks=16,formal_fits=32,CPU_prepare_seconds=meta['CPU_prepare_seconds'])),flush=True)


def execute(run,stage):
    m=read(run/'metadata.json');cfg=m['config'];budget=cfg['budget'];assert stage not in m['stages']
    needed={'replay_zero':['smoke'],'replay_probability':['smoke','replay_zero'],'full':['smoke','replay_zero','replay_probability']}
    for name in needed.get(stage,[]):assert m['stages'][name]['status']=='completed'
    left=budget['GPU_total_seconds_including_smoke_replay_full']-sum(s['elapsed_seconds'] for s in m['stages'].values())
    assert left>0 and os.environ['CUDA_VISIBLE_DEVICES']==str(budget['physical_GPU'])
    timer(left);started=time.monotonic();r=dict(status='running',completed_fits=0,command=[sys.executable,*sys.argv],peak_GPU_reserved_bytes=0)
    m['stages'][stage]=r
    def save():
        r['elapsed_seconds']=time.monotonic()-started;r['peak_host_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        assert r['peak_host_RSS_bytes']<=budget['host_memory_GiB']*1024**3
        if torch.cuda.is_initialized():r['peak_GPU_reserved_bytes']=max(r['peak_GPU_reserved_bytes'],torch.cuda.max_memory_reserved())
        write(run/'metadata.json',m)
    save()
    try:
        verify(run,m);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(budget['GPU_memory_GiB']*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=budget['minimum_free_GiB']*1024**3
        r.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,initial_free_bytes=free,visible_devices=os.environ['CUDA_VISIBLE_DEVICES'])
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        tasks=read(run/'tasks.json');images=read(run/'images.json');inputs={x['task_id']:x for x in read(run/'inputs.json')}
        if stage!='full':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        targets=npdata(run/'targets.npz');denoms=read(run/'targets.json');outdir=run/(stage+'_outputs');outdir.mkdir()
        with torch.autograd.graph.saved_tensors_hooks(pack_attention_tensor,unpack_attention_tensor),(run/(stage+'_conditions.jsonl')).open('x') as stream:
            for task in tasks:
                tid=task['task_id'];item=inputs[tid];views,hashes=image_tensors(task,images,read(item['probe_input_path'])['interventions']);assert hashes==item['input_hashes']
                support=views[:25].cuda();labels=torch.arange(5,device='cuda').repeat_interleave(5)
                rp=targets[tid+'__probability'];rc=targets[tid+'__common'];dp=denoms[tid]['denominator_probability'];dc=denoms[tid]['denominator_common']
                if stage=='smoke':
                    model,params,initial,names=quiet_model(task,state);base.configure_trainable(model,'joint',params)
                    ck=torch.load(item['states']['RAW_full']['checkpoint'],map_location='cpu',weights_only=True)
                    with torch.no_grad():
                        for n,p in model.named_parameters():
                            if n in ck['trained']:p.copy_(ck['trained'][n])
                    tech=technical_check(model,params,support[:5,0],torch.tensor(rp[:5,0],dtype=torch.float32,device='cuda'),dp)
                    tech['new_arms']=[method.technical_gradient_check(model,params,support,rp,rc,dp,dc,c) for c in cfg['conditions']]
                    write(run/(tid+'_technical.json'),tech);save()
                    del model,params,initial,ck;gc.collect();torch.cuda.empty_cache()
                conditions=cfg['conditions'] if stage in ['smoke','full'] else ['original_probability']
                for condition in conditions:
                    begin=time.monotonic();save();torch.cuda.reset_peak_memory_stats();model,params,initial,names=quiet_model(task,state)
                    steps=budget['smoke_steps'] if stage=='smoke' else cfg['training']['steps']
                    weight=0. if stage=='replay_zero' else cfg['training']['auxiliary_weight']
                    trace=method.train(model,params,support,labels,targets[tid+'__point_q'],rp,rc,dp,dc,steps,task['optimizer_seed'],weight,condition)
                    trained={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}
                    assert len(trained)==145 and all(torch.equal(p.detach().cpu(),initial[n]) for n,p in model.named_parameters() if n not in names)
                    ref='RAW_full' if stage=='replay_zero' else 'response'
                    if stage.startswith('replay_'):
                        old=torch.load(item['states'][ref]['checkpoint'],map_location='cpu',weights_only=True)
                        for n in names:torch.testing.assert_close(trained[n],old['trained'][n],atol=0,rtol=0)
                        del old
                    model.eval();packed=torch.cat([views[:,0],views[:,1:].reshape(200,3,224,224)]);logits=predict(model,params,packed)
                    if stage.startswith('replay_'):
                        a=item['states'][ref];np.testing.assert_array_equal(logits[:100],npdata(a['original_logits'],[a['key']])[a['key']])
                    if stage=='smoke':np.testing.assert_array_equal(predict(model,params,packed[:10]),logits[:10])
                    path=outdir/(tid+'_'+condition+'.npz');np.savez_compressed(path,original=logits[:100],changed=logits[100:].reshape(100,2,5))
                    cp=path.with_name(path.stem+'_adapters.pt');torch.save(dict(initial={n:initial[n] for n in names},trained=trained),cp)
                    tp=path.with_suffix('.json');write(tp,trace);torch.cuda.synchronize()
                    row=dict(task_id=tid,dataset=task['dataset'],condition=condition,steps=steps,output=str(path.relative_to(run)),output_sha256=sha(path),
                         adapters=str(cp.relative_to(run)),adapters_sha256=sha(cp),trajectory=str(tp.relative_to(run)),trajectory_sha256=sha(tp),
                         initial_adapters_sha256=state_hash(initial,names),trained_adapters_sha256=state_hash(trained,names),frozen_parameters_exact=True,
                         initialization_seed=task['initialization_seed'],optimizer_seed=task['optimizer_seed'],training_rows=list(range(25)),
                         no_query_adaptation=True,no_changed_image_hard_labels=True,replay_exact=stage.startswith('replay_'),replay_reference=ref if stage.startswith('replay_') else None,
                         seconds=time.monotonic()-begin,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                    assert row['peak_GPU_reserved_bytes']<=budget['GPU_memory_GiB']*1024**3
                    stream.write(json.dumps(row)+'\n');stream.flush();r['completed_fits']+=1;save()
                    print(json.dumps(dict(stage=stage,completed_fits=r['completed_fits'],elapsed_seconds=r['elapsed_seconds'])),flush=True)
                    del model,params,initial,trained,logits,packed;gc.collect();torch.cuda.empty_cache()
                del support,views
        r['status']='completed';m['status']=stage+'_completed';save()
        print(json.dumps(dict(status=m['status'],elapsed_seconds=r['elapsed_seconds'])),flush=True)
    except BaseException as error:
        r['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage=stage,type=type(error).__name__,message=str(error)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def measures(z,teacher):
    p=softmax(z['original']);pv=softmax(z['changed']);dz=z['changed'].astype(float)-z['original'].astype(float)[:,None]
    dz-=dz.mean(-1,keepdims=True)
    q0=softmax(teacher['original']);qv=softmax(teacher['changed']);y=np.eye(5)[np.r_[np.arange(25)//5,np.arange(75)//15]]
    m0=.5*y[None]+.5*q0;mv=.5*y[None,:,None]+.5*qv;dt=np.log(mv)-np.log(m0)[:,:,None];dt-=dt.mean(-1,keepdims=True)
    refs={'probability':mv-m0[:,:,None],'common':softmax(dt)-.2,'logodds':dt}
    student={'probability':pv-p[:,None],'common':softmax(dz)-.2,'logodds':dz}
    metrics={}
    for name,target in refs.items():
        den=max(float(np.mean(target[np.arange(25)%5,np.arange(25)]**2)),1e-4)
        err=((student[name][None]-target)**2).mean((2,3))/den;zero=(target**2).mean((2,3))/den
        for split,vals,zv in [('support',err[np.arange(25)%5,np.arange(25)],zero[np.arange(25)%5,np.arange(25)]),('query',err[:,25:],zero[:,25:])]:
            metrics[split+'_'+name+'_MSE']=float(vals.mean());metrics[split+'_'+name+'_zero']=float(zv.mean());metrics[split+'_'+name+'_gain']=float(zv.mean()-vals.mean())
    own=teacher['own_RAW_full'];metrics['support_mixed_KL']=float(np.mean(np.sum(own*(np.log(own)-np.log(p[:25])),axis=1)))
    metrics['query_accuracy_pp']=float(np.mean(z['original'][25:].argmax(1)==np.arange(75)//15)*100)
    ep=[float(np.mean((pv[a]-p[a,None])**2)) for a in [slice(0,25),slice(25,100)]]
    ez=[float(np.mean(dz[a]**2)) for a in [slice(0,25),slice(25,100)]]
    if min(ep+ez)>0:
        metrics.update(log_probability_energy_growth=float(np.log(ep[1]/ep[0])),log_centered_logit_energy_growth=float(np.log(ez[1]/ez[0])),log_finite_gain_growth=float(np.log((ep[1]/ez[1])/(ep[0]/ez[0]))))
    else:raise ValueError('Zero energy in finitegain measure')
    return metrics


def analyze(run):
    begin=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='full_completed';timer(cfg['budget']['CPU_analysis_seconds']);verify(run,m)
    inputs={x['task_id']:x for x in read(run/'inputs.json')};formal={(r['task_id'],r['condition']):r for r in rows(run/'full_conditions.jsonl')}
    episodes=[];conditions=cfg['conditions']+cfg['archived_references'];truth=np.arange(75)//15
    for task in read(run/'tasks.json'):
        tid=task['task_id'];item=inputs[tid];teacher=npdata(run/item['teacher_path']);metrics={};pred={};logits={}
        for c in conditions:
            if c in cfg['conditions']:row=formal[tid,c];path=run/row['output'];assert sha(path)==row['output_sha256']
            else:state=item['states'][c];path=Path(state['evaluation_output']);assert sha(path)==state['evaluation_output_sha256']
            z=npdata(path);metrics[c]=measures(z,teacher);logits[c]=z['original'][25:];pred[c]=logits[c].argmax(1)
        native=pred['native']==truth
        def unit(z):
            a=z.astype(float);a-=a.mean(1,keepdims=True);norm=np.linalg.norm(a,axis=1,keepdims=True)
            assert np.all(norm>1e-12)
            return a/norm
        fusion={c:float(np.mean((.5*unit(logits['native'])+.5*unit(logits[c])).argmax(1)==truth)*100) for c in cfg['conditions']+['RAW_full','response']}
        pair=teacher['pair'][25:];preferred=np.where(teacher['direction'][25:]>0,pair[:,0],pair[:,1]);allcorrect=(teacher['original'][:,25:].argmax(2)==truth).all(0)
        masks={'teacher_preferred_correct':preferred==truth,'teacher_preferred_wrong':preferred!=truth,'native_and_allteacher_correct':native&allcorrect}
        episodes.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],metrics=metrics,fusion_accuracy_pp=fusion,
            native_changes={c:dict(breaks=int(np.sum(native&(p!=truth))),rescues=int(np.sum(~native&(p==truth)))) for c,p in pred.items()},
            strata={name:dict(n=int(mask.sum()),correct={c:int(np.sum((p==truth)&mask)) for c,p in pred.items()}) for name,mask in masks.items()}))
    n=cfg['statistics']['episodes_per_dataset'];draw=np.random.default_rng(cfg['statistics']['seed']).integers(n,size=(8000,4,n))
    def matrix(c,k):return np.array([[e['metrics'][c][k] for e in episodes if e['dataset']==d] for d in cfg['datasets']])
    def stats(v):
        boot=np.stack([v[i,draw[:,i]].mean(1) for i in range(4)]).mean(0)
        return dict(mean=float(v.mean()),CI95=np.quantile(boot,[.025,.975]).tolist(),family_CI97_5=np.quantile(boot,[.0125,.9875]).tolist(),
             by_dataset={d:dict(mean=float(v[i].mean()),CI95=(v[i].mean()+np.array([-1,1])*1.96*v[i].std(ddof=1)/np.sqrt(n)).tolist()) for i,d in enumerate(cfg['datasets'])})
    aggregate={c:{k:stats(matrix(c,k)) for k in episodes[0]['metrics'][c]} for c in conditions}
    contrasts={c:stats(matrix('common_reference','query_accuracy_pp')-matrix(c,'query_accuracy_pp')) for c in ['native','probability_normmatched','response','RAW_full']}
    fusion={c:stats(np.array([[e['fusion_accuracy_pp'][c] for e in episodes if e['dataset']==d] for d in cfg['datasets']])) for c in episodes[0]['fusion_accuracy_pp']}
    result=dict(status='completed_pending_audit',episodes=episodes,metrics=aggregate,accuracy_contrasts=contrasts,fixed_native_fusion=fusion,
        primary=['native','probability_normmatched'],data_role=cfg['statistics']['scope'],query_labels_in_new_response_metrics_only=True,new_method_claim=False)
    write(run/'summary.json',result);m.update(status='completed_pending_audit',summary_sha256=sha(run/'summary.json'),CPU_analysis_seconds=time.monotonic()-begin,analysis_command=[sys.executable,*sys.argv]);write(run/'metadata.json',m)
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(dict(status=m['status'],accuracy_contrasts=contrasts)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','replay_zero','replay_probability','full','analyze']);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=='analyze':analyze(a.run.resolve())
    else:execute(a.run.resolve(),a.stage)
