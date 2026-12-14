"""One finite three-arm mechanism intervention; no target-query fitting."""
import argparse
import contextlib
from datetime import datetime, timezone
import gc
import hashlib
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
from run_kd_readout_replication import ROOT, read, write, sha, timer
from run_atha_specificity import new_model, state_hash
from run_kd_image_binding import pack_attention_tensor, unpack_attention_tensor
from student_evidence_response import image_tensors, npdata, softmax, metric_arrays, predict
from evidence_response_intervention import response_targets, technical_check, train

CONFIG = ROOT/'experiments/configs/evidence_response_intervention.json'


def verify(run, meta):
    for p, h in meta['source_hashes'].items():
        assert sha(ROOT/p) == sha(run/'source'/p) == h
    for p, h in meta['parent_hashes'].items():
        assert sha(p) == h
    for p, h in meta['artifacts'].items():
        assert sha(run/p) == h
    for p, h in meta['imported_source_sha256'].items():
        assert sha(ROOT/'clip_baseline'/p) == h
    assert sha(ROOT/meta['weights']) == meta['weights_sha256']


def toy_smoke():
    rng = np.random.default_rng(84333)
    teacher = dict(original=rng.normal(size=(5,100,5)), changed=rng.normal(size=(5,100,2,5)))
    targets, q, order, den = response_targets(teacher, 'toy', 84331, .0001)
    np.testing.assert_allclose(targets['response'].sum(-1), 0, atol=1e-15)
    np.testing.assert_array_equal(targets['response_shuffled'], targets['response'][order])
    y = np.eye(5)[np.arange(25)//5]
    qt = softmax(teacher['changed'][np.arange(25)%5,np.arange(25)])
    np.testing.assert_allclose((.5*y[:,None]+.5*qt)-(.5*y+.5*q)[:,None], targets['response'], atol=1e-15)
    a = rng.normal(size=(5,2,5)); t = targets['response'][:5,0]
    z = torch.tensor(a, dtype=torch.float64, requires_grad=True)
    p = z.softmax(-1); d = p[:,1]-p[:,0]-torch.tensor(t)
    loss = (d*d).mean()/den
    g = torch.autograd.grad(loss,z)[0].numpy()
    pn = softmax(a); residual=pn[:,1]-pn[:,0]-t
    gp = 2*residual/(25*den)
    expected=np.stack([-pn[:,0]*(gp-(gp*pn[:,0]).sum(-1,keepdims=True)),
                       pn[:,1]*(gp-(gp*pn[:,1]).sum(-1,keepdims=True))],axis=1)
    np.testing.assert_allclose(g,expected,atol=2e-14,rtol=0)
    return dict(status='passed', mixed_target_increment_identity=True,
                probability_response_gradient=True, classwise_derangement_multiset=True)


def prepare():
    started=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    source=ROOT/cfg['source_run'];pm=read(source/'metadata.json')
    assert pm['status']=='completed_audited' and read(source/'audit.json')['status']=='passed'
    assert sha(source/'audit.json')==pm['audit_sha256']
    tasks,images=read(source/'tasks.json'),read(source/'images.json')
    assert len(tasks)==8 and all(t['episode_id'] in cfg['episode_ids'] for t in tasks)
    inputs=read(source/'inputs.json'); byid={v['task_id']:v for v in inputs}
    pinned=[source/f for f in ['metadata.json','audit.json','summary.json','tasks.json','images.json','inputs.json','outputs.json']]
    parents={}; values={}; reports={}
    for task in tasks:
        tid=task['task_id']; item=byid[tid]
        packet=source/item['teacher_path'];assert sha(packet)==item['teacher_sha256'];pinned.append(packet)
        assert sha(item['probe_input_path'])==item['probe_input_sha256'];pinned.append(Path(item['probe_input_path']))
        for row in item['states'].values():
            for k in ['checkpoint','original_logits']:
                assert sha(row[k])==row[k+'_sha256'];pinned.append(Path(row[k]))
        teacher=npdata(packet); targets,q,order,den=response_targets(teacher,tid,cfg['permutation_seed'],cfg['objective']['energy_floor'])
        np.testing.assert_allclose(.5*np.eye(5)[np.arange(25)//5]+.5*q,teacher['own_RAW_full'],atol=3e-12,rtol=0)
        for c,r in targets.items():values[tid+'__'+c]=r
        values[tid+'__point_q']=q
        reports[tid]=dict(order=order.tolist(),denominator=den,response_energy=float(np.mean(targets['response']**2)))
        for key in task['image_keys']:
            row=images[key]
            if key not in parents:
                assert sha(row['path'])==row['sha256'];parents[key]=row['sha256']
    smoke=toy_smoke()
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_evidence_response_intervention')
    run.mkdir(); sources=['scripts/run_evidence_response_intervention.py','scripts/evidence_response_intervention.py',
        'scripts/audit_evidence_response_intervention.py','scripts/student_evidence_response.py','scripts/run_kd_readout_replication.py',
        'scripts/run_kd_image_binding.py','scripts/compare_adaptation.py','scripts/run_atha_specificity.py','scripts/resolution_information.py',
        str(CONFIG.relative_to(ROOT)),'docs/literature/evidence_response_intervention_20261021.json','docs/EXPERIMENT_RULES.md']
    for name in sources:
        dest=run/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
    for name,value in [('tasks.json',tasks),('images.json',images),('inputs.json',inputs),('targets.json',reports),('CPU_smoke.json',smoke)]:write(run/name,value)
    np.savez_compressed(run/'targets.npz',**values)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    m=dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in sources},parent_hashes={str(p):sha(p) for p in pinned},
        artifacts={p:sha(run/p) for p in ['tasks.json','images.json','inputs.json','targets.json','targets.npz','CPU_smoke.json']},
        weights=pm['weights'],weights_sha256=pm['weights_sha256'],source_provenance=pm['source_provenance'],imported_source_sha256=pm['imported_source_sha256'],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,
        CPU_prepare_seconds=time.monotonic()-started,prepare_command=[sys.executable,*sys.argv],stages={},failures=[])
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(run=str(run.relative_to(ROOT)),status=m['status'],formal_fits=24,CPU_prepare_seconds=m['CPU_prepare_seconds'])),flush=True)


def quiet_model(task,state):
    with open(os.devnull,'w') as sink, contextlib.redirect_stdout(sink):
        model,params,initial,names=new_model(task,state)
    assert state_hash(initial,names)==task['cached']['initial_adapters_sha256']
    return model,params,initial,names


def execute(run,stage):
    m=read(run/'metadata.json');cfg=m['config'];budget=cfg['budget'];assert stage not in m['stages']
    if stage!='smoke':assert m['stages']['smoke']['status']=='completed'
    if stage=='full':assert m['stages']['replay']['status']=='completed'
    left=budget['GPU_total_seconds_including_smoke_replay']-sum(s['elapsed_seconds'] for s in m['stages'].values())
    assert left>0 and os.environ['CUDA_VISIBLE_DEVICES']==str(budget['physical_GPU'])
    timer(left);started=time.monotonic();r=dict(status='running',completed_fits=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=r
    def save():
        r['elapsed_seconds']=time.monotonic()-started
        r['peak_host_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        assert r['peak_host_RSS_bytes']<=budget['host_memory_GiB']*1024**3
        write(run/'metadata.json',m)
    save()
    try:
        verify(run,m);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(budget['GPU_memory_GiB']*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=budget['minimum_free_GiB']*1024**3
        r.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,initial_free_bytes=free,visible_devices=os.environ['CUDA_VISIBLE_DEVICES'])
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        tasks=read(run/'tasks.json');images=read(run/'images.json');inputs={v['task_id']:v for v in read(run/'inputs.json')}
        if stage!='full':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        targets=npdata(run/'targets.npz');denoms=read(run/'targets.json');out=run/(stage+'_outputs');out.mkdir()
        with torch.autograd.graph.saved_tensors_hooks(pack_attention_tensor,unpack_attention_tensor), (run/(stage+'_conditions.jsonl')).open('x') as stream:
            for task in tasks:
                tid=task['task_id'];item=inputs[tid];views,hashes=image_tensors(task,images,read(item['probe_input_path'])['interventions'])
                assert hashes==item['input_hashes'];support=views[:25].cuda();labels=torch.arange(5,device='cuda').repeat_interleave(5)
                if stage=='smoke':
                    model,params,initial,names=quiet_model(task,state);base.configure_trainable(model,'joint',params)
                    archived=torch.load(item['states']['RAW_full']['checkpoint'],map_location='cpu',weights_only=True)
                    with torch.no_grad():
                        for n,p in model.named_parameters():
                            if n in archived['trained']:p.copy_(archived['trained'][n])
                    tech=technical_check(model,params,support[:5,0],torch.tensor(targets[tid+'__response'][:5,0],device='cuda',dtype=torch.float32),denoms[tid]['denominator'])
                    write(run/(tid+'_technical.json'),tech);del model,params,initial,archived;gc.collect();torch.cuda.empty_cache()
                conditions=['point_replay'] if stage=='replay' else cfg['conditions']
                for condition in conditions:
                    begin=time.monotonic();torch.cuda.reset_peak_memory_stats();model,params,initial,names=quiet_model(task,state)
                    steps=budget['smoke_steps'] if stage=='smoke' else budget['steps']
                    target=targets[tid+'__'+('response' if condition=='point_replay' else condition)]
                    weight=0. if condition=='point_replay' else cfg['objective']['weight']
                    trace=train(model,params,support,labels,targets[tid+'__point_q'],target,denoms[tid]['denominator'],steps,task['optimizer_seed'],weight)
                    trained={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}
                    assert len(trained)==145 and all(torch.equal(p.detach().cpu(),initial[n]) for n,p in model.named_parameters() if n not in names)
                    if stage=='replay':
                        old=torch.load(item['states']['RAW_full']['checkpoint'],map_location='cpu',weights_only=True)
                        for n in names:torch.testing.assert_close(trained[n],old['trained'][n],atol=0,rtol=0)
                        del old
                    model.eval();packed=torch.cat([views[:,0],views[:,1:].reshape(200,3,224,224)])
                    logits=predict(model,params,packed)
                    if stage=='replay':
                        a=item['states']['RAW_full'];expected=npdata(a['original_logits'],[a['key']])[a['key']]
                        np.testing.assert_array_equal(logits[:100],expected)
                    if stage=='smoke':np.testing.assert_array_equal(predict(model,params,packed[:10]),logits[:10])
                    path=out/(tid+'_'+condition+'.npz');np.savez_compressed(path,original=logits[:100],changed=logits[100:].reshape(100,2,5))
                    cp=path.with_name(path.stem+'_adapters.pt');torch.save(dict(initial={n:initial[n] for n in names},trained=trained),cp)
                    tp=path.with_suffix('.json');write(tp,trace);torch.cuda.synchronize()
                    row=dict(task_id=tid,dataset=task['dataset'],condition=condition,steps=steps,output=str(path.relative_to(run)),output_sha256=sha(path),
                        adapters=str(cp.relative_to(run)),adapters_sha256=sha(cp),trajectory=str(tp.relative_to(run)),trajectory_sha256=sha(tp),
                        initial_adapters_sha256=state_hash(initial,names),trained_adapters_sha256=state_hash(trained,names),frozen_parameters_exact=True,
                        initialization_seed=task['initialization_seed'],optimizer_seed=task['optimizer_seed'],training_rows=list(range(25)),
                        no_query_adaptation=True,no_changed_image_hard_labels=True,replay_exact=(stage=='replay'),
                        seconds=time.monotonic()-begin,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                    assert row['peak_GPU_reserved_bytes']<=budget['GPU_memory_GiB']*1024**3
                    stream.write(json.dumps(row)+'\n');stream.flush();r['completed_fits']+=1;save()
                    print(json.dumps(dict(stage=stage,completed_fits=r['completed_fits'],elapsed_seconds=r['elapsed_seconds'])),flush=True)
                    del model,params,initial,trained,logits;gc.collect();torch.cuda.empty_cache()
                del support,views
        r['status']='completed';m['status']=stage+'_completed';save()
        print(json.dumps(dict(status=m['status'],elapsed_seconds=r['elapsed_seconds'])),flush=True)
    except BaseException as err:
        r['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage=stage,type=type(err).__name__,message=str(err)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def summarize(episodes,cfg):
    conditions=list(episodes[0]['metrics']);datasets=cfg['datasets'];draws=np.random.default_rng(cfg['statistics']['seed']).integers(2,size=(8000,4,2))
    def array(c,k):return np.array([[e['metrics'][c][k] for e in episodes if e['dataset']==d] for d in datasets])
    def stats(v):
        bs=np.stack([v[i][draws[:,i]].mean(1) for i in range(4)]).mean(0)
        return dict(mean=float(v.mean()),descriptive_CI95=np.quantile(bs,[.025,.975]).tolist(),by_dataset={d:float(v[i].mean()) for i,d in enumerate(datasets)})
    metrics={c:{k:stats(array(c,k)) for k in episodes[0]['metrics'][c]} for c in conditions}
    contrasts={c:{k:stats(array('response',k)-array(c,k)) for k in ['query_accuracy_pp','support_response_MSE','query_response_MSE']} for c in ['invariance','response_shuffled','RAW_full','native']}
    return dict(metrics=metrics,contrasts=contrasts)


def analyze(run):
    started=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='full_completed';timer(cfg['budget']['CPU_analysis_seconds']);verify(run,m)
    source=ROOT/cfg['source_run'];inputs={v['task_id']:v for v in read(run/'inputs.json')};teacherin={v['task_id']:v for v in read(source/'inputs.json')}
    oldouts={(v['task_id'],v['condition']):v for v in read(source/'outputs.json')}
    newouts={(v['task_id'],v['condition']):v for v in [json.loads(s) for s in (run/'full_conditions.jsonl').read_text().splitlines()]}
    reports=read(run/'targets.json');episodes=[]
    for task in read(run/'tasks.json'):
        tid=task['task_id'];teacher=npdata(source/teacherin[tid]['teacher_path']);per={};pred={}
        tq=softmax(teacher['original']);tqv=softmax(teacher['changed']);tr=.5*(tqv-tq[:,:,None]);den=reports[tid]['denominator']
        for c in cfg['conditions']+['native','RAW_full','RAW_flat','RAW_rowshuffle','native_seed']:
            item=newouts[tid,c] if c in cfg['conditions'] else oldouts[tid,c];parent=run if c in cfg['conditions'] else source
            assert sha(parent/item['output' if c in cfg['conditions'] else 'path'])==item['output_sha256' if c in cfg['conditions'] else 'sha256']
            z=npdata(parent/item['output' if c in cfg['conditions'] else 'path']);p=softmax(z['original']);pv=softmax(z['changed']);delta=pv-p[:,None]
            errors=((delta[None]-tr)**2).mean((2,3))/den
            supp=float(errors[np.arange(25)%5,np.arange(25)].mean());query=float(errors[:,25:].mean())
            own=teacher['own_RAW_full'];fit=float(np.mean(np.sum(own*(np.log(own)-np.log(p[:25])),axis=1)))
            previous=metric_arrays(z['original'].astype(float),z['changed'].astype(float),teacher)
            per[c]=dict(support_response_MSE=supp,query_response_MSE=query,support_mixed_target_KL=fit,
                support_logit_response_cosine=float(previous['direction_cosine'][:25].mean()),query_logit_response_cosine=float(previous['direction_cosine'][25:].mean()),
                query_probability_response_cosine=float(previous['probability_cosine'][25:].mean()),query_accuracy_pp=float(np.mean(z['original'][25:].argmax(1)==np.arange(75)//15)*100))
            pred[c]=z['original'][25:].argmax(1)
        truth=np.arange(75)//15;native=pred['native']==truth;allteacher=(teacher['original'][:,25:].argmax(2)==truth).all(0)
        pair=teacher['pair'][25:];preferred=np.where(teacher['direction'][25:]>0,pair[:,0],pair[:,1])
        strata={}
        for name,mask in [('teacher_preferred_correct',preferred==truth),('teacher_preferred_wrong',preferred!=truth),('native_and_allteacher_correct',native&allteacher)]:
            strata[name]=dict(n=int(mask.sum()),correct={c:int(np.sum((v==truth)&mask)) for c,v in pred.items()})
        episodes.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],metrics=per,strata=strata,
            native_changes={c:dict(breaks=int(np.sum(native&(p!=truth))),rescues=int(np.sum(~native&(p==truth)))) for c,p in pred.items()}))
    result=dict(status='completed_pending_audit',episodes=episodes,**summarize(episodes,cfg),data_role=cfg['data_role'],new_method_claim=False)
    write(run/'summary.json',result);m.update(status='completed_pending_audit',summary_sha256=sha(run/'summary.json'),CPU_analysis_seconds=time.monotonic()-started,analysis_command=[sys.executable,*sys.argv]);write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(status=m['status'],contrasts=result['contrasts']),ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','replay','full','analyze']);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=='analyze':analyze(a.run.resolve())
    else:execute(a.run.resolve(),a.stage)
