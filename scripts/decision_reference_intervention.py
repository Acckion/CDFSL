"""Finite information-content control: unchanged training, substituted U target only."""
import argparse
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
import threading
import time
import numpy as np
import torch
import compare_adaptation as base
import response_native_anchor as method
from run_evidence_response_intervention import quiet_model
from run_atha_specificity import state_hash
from run_kd_image_binding import pack_attention_tensor,unpack_attention_tensor
from run_kd_readout_replication import ROOT,read,write,sha,timer
from student_evidence_response import npdata,predict,softmax,image_tensors

CONFIG=ROOT/'experiments/configs/decision_reference_intervention.json'


def rank_native(values,native):
    result=np.empty_like(values)
    for i,(v,n) in enumerate(zip(values,native)):
        order=np.argsort(-n,kind='stable');result[i,order]=np.sort(v)[::-1]
    return result


def prepare():
    begin=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_seconds']);assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';torch.set_num_threads(2)
    parent=ROOT/cfg['parent'];pm=read(parent/'metadata.json');assert pm['stages']['full']['status']=='completed'
    tasks=[t for t in read(parent/'tasks.json') if t['episode_id']==cfg['episode_id']];assert len(tasks)==4 and {t['dataset'] for t in tasks}==set(cfg['datasets'])
    oldimages=read(parent/'images.json');images={k:oldimages[k] for t in tasks for k in t['image_keys']}
    inputs={x['task_id']:x for x in read(parent/'inputs.json')};oldsplit=read(parent/'splits.json');splits={t['task_id']:oldsplit[t['task_id']] for t in tasks}
    rows={(r['task_id'],r['condition']):r for r in map(json.loads,(parent/'full_conditions.jsonl').read_text().splitlines())}
    alltargets=npdata(parent/'targets.npz');targets={};newinputs=[];smoke={};pins={}
    def pin(p,h=None):
        p=Path(p);actual=sha(p)
        if h is not None:assert actual==h,str(p)
        pins[str(p)]=actual
    for f in ['metadata.json','tasks.json','images.json','inputs.json','splits.json','full_conditions.jsonl','targets.npz']:pin(parent/f)
    pin(ROOT/pm['weights'],pm['weights_sha256'])
    for task in tasks:
        tid=task['task_id'];item=inputs[tid];split=splits[tid];ids=split['U40'];assert len(ids)==40 and not set(ids)&set(split['E'])
        pin(item['probe_input_path'],item['probe_input_sha256']);pin(parent/item['teacher_path'],item['teacher_sha256']);pin(item['native']['path'],item['native']['sha256'])
        teacher=npdata(parent/item['teacher_path']);native=npdata(item['native']['path'])
        qT=softmax(teacher['original']).mean(0);qN=alltargets[tid+'__native_anchor']
        np.testing.assert_array_equal(qN[ids],softmax(native['original'])[ids])
        values=np.zeros_like(qN);values[ids]=qT[ids];ranked=np.zeros_like(values);ranked[ids]=rank_native(qT[ids],qN[ids])
        for dtype in [np.float64,np.float32]:
            np.testing.assert_array_equal(np.sort(values[ids].astype(dtype)),np.sort(ranked[ids].astype(dtype)))
        assert np.all(values[ids]>0) and np.all(ranked[ids]>0)
        assert np.array_equal(ranked[ids].argmax(-1),qN[ids].argmax(-1))
        np.testing.assert_allclose(values[ids].sum(-1),1,atol=1e-14,rtol=0)
        for name,v in [('teacher_reference',values),('native_rank_teacher_confidence',ranked)]:
            assert not np.any(v[list(range(25))+split['E']]);targets[tid+'__'+name]=v
        for key in ['point_q','real','shuffled','native_anchor']:targets[tid+'__'+key]=alltargets[tid+'__'+key]
        controls={'native':item['native'],'point_only':item['controls']['point_only']}
        for name in ['anchor_only','real_response_anchor']:
            row=rows[tid,name];controls[name]=dict(path=str(parent/row['output']),sha256=row['output_sha256'],checkpoint=str(parent/row['adapters']),checkpoint_sha256=row['adapters_sha256'],initial_hash=row['initial_adapters_sha256'],trained_hash=row['trained_adapters_sha256'])
            pin(controls[name]['path'],controls[name]['sha256']);pin(controls[name]['checkpoint'],controls[name]['checkpoint_sha256'])
        pin(controls['point_only']['path'],controls['point_only']['sha256'])
        views,hashes=image_tensors(task,images,read(item['probe_input_path'])['interventions']);assert hashes==item['input_hashes'];del views
        for k in task['image_keys']:pin(images[k]['path'],images[k]['sha256'])
        smoke[tid]=dict(teacher_native_U_argmax_disagreements=int(np.sum(qT[ids].argmax(-1)!=qN[ids].argmax(-1))),
                       teacher_ranked_U_argmax_disagreements=int(np.sum(values[ids].argmax(-1)!=ranked[ids].argmax(-1))),
                       teacher_ranked_mean_absolute_difference=float(np.mean(abs(values[ids]-ranked[ids]))),probability_multisets_bitexact_float64_and_float32=True)
        newinputs.append(dict(task_id=tid,teacher_path=str(parent/item['teacher_path']),controls=controls,probe_input_path=item['probe_input_path'],input_hashes=hashes))
    cpu=method.cpu_smoke();cpu.update(target_checks=smoke,all400raw_and_canonical_images_verified=True,all1200registered_views_bitexact=True,query_labels_used=False)
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_decision_reference_intervention');run.mkdir()
    for f,v in [('tasks.json',tasks),('images.json',images),('inputs.json',newinputs),('splits.json',splits),('CPU_smoke.json',cpu)]:write(run/f,v)
    np.savez_compressed(run/'targets.npz',**targets)
    sources=['scripts/decision_reference_intervention.py','scripts/analyze_decision_reference.py','scripts/response_native_anchor.py','scripts/student_evidence_response.py',
             'scripts/evidence_response_intervention.py','scripts/response_target_intervention.py','scripts/run_evidence_response_intervention.py','scripts/run_atha_specificity.py',
             'scripts/run_kd_image_binding.py','scripts/run_kd_readout_replication.py','scripts/compare_adaptation.py','scripts/resolution_information.py',
             str(CONFIG.relative_to(ROOT)),cfg['literature'],'docs/EXPERIMENT_RULES.md']
    for f in sources:
        dest=run/'source'/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dest)
    for f,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--binary']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/f).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    m=dict(status='registered_before_GPU',config=cfg,source_hashes={f:sha(ROOT/f) for f in sources},parent_hashes=pins,artifacts={f:sha(run/f) for f in ['tasks.json','images.json','inputs.json','splits.json','targets.npz','CPU_smoke.json','git-status.txt','git.diff','pip-freeze.txt']},
           weights=pm['weights'],weights_sha256=pm['weights_sha256'],source_provenance=pm['source_provenance'],imported_source_sha256=pm['imported_source_sha256'],
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,command=[sys.executable,*sys.argv],
           CPU_prepare_seconds=time.monotonic()-begin,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,stages={},failures=[],formal_outcomes_opened=False)
    assert m['peak_host_RSS_bytes']<=cfg['budget']['host_memory_GiB']*2**30
    write(run/'metadata.json',m);write(run/'registered_metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(run=str(run.relative_to(ROOT)),status=m['status'],CPU_prepare_seconds=m['CPU_prepare_seconds'],target_checks=smoke)),flush=True)


def verify(run,m):
    for f,h in m['source_hashes'].items():assert sha(ROOT/f)==sha(run/'source'/f)==h,f
    for f,h in m['parent_hashes'].items():assert sha(f)==h,f
    for f,h in m['artifacts'].items():assert sha(run/f)==h,f
    for f,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/f)==h,f


def execute(run,stage):
    m=read(run/'metadata.json');cfg=m['config'];b=cfg['budget'];assert stage not in m['stages']
    for name in {'replay':['smoke'],'full':['smoke','replay']}.get(stage,[]):assert m['stages'][name]['status']=='completed'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(b['physical_GPU'])
    assert os.environ.get('PYTORCH_CUDA_ALLOC_CONF')==cfg['runtime_allocator_config']
    used=sum(v['elapsed_seconds'] for v in m['stages'].values());timer(b['GPU_total_seconds_including_all_attempts']-used);begin=time.monotonic()
    progress=dict(status='running',completed_fits=0,command=[sys.executable,*sys.argv],environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},peak_GPU_reserved_bytes=0,physical_process_peak_bytes=0)
    m['stages'][stage]=progress;stop=threading.Event()
    def save():
        progress.update(elapsed_seconds=time.monotonic()-begin,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        if torch.cuda.is_initialized():progress['peak_GPU_reserved_bytes']=max(progress['peak_GPU_reserved_bytes'],torch.cuda.max_memory_reserved())
        assert progress['peak_host_RSS_bytes']<=b['host_memory_GiB']*2**30
        write(run/'metadata.json',m)
    def watchdog():
        while not stop.wait(2):
            try:
                out=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
                values=[int(s.split(',')[1])*2**20 for s in out.splitlines() if int(s.split(',')[0])==os.getpid()]
                progress['physical_process_peak_bytes']=max(progress['physical_process_peak_bytes'],max(values,default=0))
                if progress['physical_process_peak_bytes']>b['physical_process_GiB_ceiling']*2**30:os.kill(os.getpid(),signal.SIGTERM);return
            except (ValueError,subprocess.CalledProcessError):os.kill(os.getpid(),signal.SIGTERM);return
    def terminate(*_):raise RuntimeError('Physical memory watchdog or process termination')
    signal.signal(signal.SIGTERM,terminate);save()
    try:
        verify(run,m);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(b['GPU_memory_GiB']*2**30/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=b['minimum_free_GiB']*2**30
        progress.update(initial_free_bytes=free,GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda)
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']));threading.Thread(target=watchdog,daemon=True).start()
        state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict();tasks=read(run/'tasks.json');images=read(run/'images.json');inputs={r['task_id']:r for r in read(run/'inputs.json')}
        if stage!='full':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        split=read(run/'splits.json');target=npdata(run/'targets.npz');outdir=run/(stage+'_outputs');outdir.mkdir()
        with torch.autograd.graph.saved_tensors_hooks(pack_attention_tensor,unpack_attention_tensor),(run/(stage+'_conditions.jsonl')).open('x') as stream:
            for task in tasks:
                tid=task['task_id'];item=inputs[tid];views,hashes=image_tensors(task,images,read(item['probe_input_path'])['interventions']);assert hashes==item['input_hashes']
                labels=torch.arange(5,device='cuda').repeat_interleave(5);conditions=['native_replay'] if stage=='replay' else cfg['new_conditions']
                for condition in conditions:
                    tick=time.monotonic();save();torch.cuda.reset_peak_memory_stats();model,params,initial,names=quiet_model(task,state)
                    packet={k:target[tid+'__'+k] for k in ['point_q','real','shuffled','native_anchor']}
                    if condition!='native_replay':packet['native_anchor']=target[tid+'__'+condition]
                    if stage=='smoke':
                        base.configure_trainable(model,'joint',params);ids=split[tid]['U40'][:5];block=views[ids].cuda()
                        technical=method.technical_anchor_check(model,params,block,packet['native_anchor'][ids]);write(outdir/(tid+'_'+condition+'_technical.json'),technical);del block
                    steps=b['smoke_steps'] if stage=='smoke' else cfg['training']['steps']
                    trace=method.train(model,params,views,labels,packet,split[tid]['denominator'],split[tid],'anchor_only',steps,task['optimizer_seed'],cfg['training'])
                    trained={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}
                    assert len(trained)==145 and all(torch.equal(p.detach().cpu(),initial[n]) for n,p in model.named_parameters() if n not in names)
                    ih,th=state_hash(initial,names),state_hash(trained,names)
                    if stage=='replay':
                        ref=item['controls']['anchor_only'];assert ih==ref['initial_hash'] and th==ref['trained_hash']
                        ck=torch.load(ref['checkpoint'],map_location='cpu',weights_only=True);assert all(torch.equal(v,ck['trained'][n]) for n,v in trained.items());del ck
                    model.eval();packed=torch.cat([views[:,0],views[:,1:].reshape(200,3,224,224)]);logits=predict(model,params,packed)
                    if stage=='replay':
                        ref=npdata(item['controls']['anchor_only']['path']);np.testing.assert_array_equal(logits[:100],ref['original']);np.testing.assert_array_equal(logits[100:].reshape(100,2,5),ref['changed']);del ref
                    path=outdir/(tid+'_'+condition+'.npz');np.savez_compressed(path,original=logits[:100],changed=logits[100:].reshape(100,2,5))
                    cp=path.with_name(path.stem+'_adapters.pt');torch.save(dict(initial={n:initial[n] for n in names},trained=trained),cp)
                    tp=path.with_suffix('.json');write(tp,trace);torch.cuda.synchronize()
                    row=dict(task_id=tid,dataset=task['dataset'],condition=condition,steps=steps,output=str(path.relative_to(run)),output_sha256=sha(path),adapters=str(cp.relative_to(run)),adapters_sha256=sha(cp),trajectory=str(tp.relative_to(run)),trajectory_sha256=sha(tp),
                             initial_adapters_sha256=ih,trained_adapters_sha256=th,frozen_parameters_exact=True,query_labels_passed_to_model=False,heldout_E_used_for_adaptation=False,target_unlabeled_adaptation=True,
                             initialization_seed=task['initialization_seed'],optimizer_seed=task['optimizer_seed'],target_key=tid+'__'+('native_anchor' if condition=='native_replay' else condition),effective_response_weight=0,
                             seconds=time.monotonic()-tick,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),replay_exact=stage=='replay')
                    assert row['peak_GPU_reserved_bytes']<=b['GPU_memory_GiB']*2**30
                    stream.write(json.dumps(row)+'\n');stream.flush();progress['completed_fits']+=1;save()
                    print(json.dumps(dict(stage=stage,task_id=tid,condition=condition,completed_fits=progress['completed_fits'],elapsed_seconds=progress['elapsed_seconds'])),flush=True)
                    del model,params,initial,trained,packed,logits,trace;gc.collect();torch.cuda.empty_cache()
                del views,labels
        progress['status']='completed';m['status']=stage+'_completed';save();signal.setitimer(signal.ITIMER_REAL,0)
        print(json.dumps(dict(status=m['status'],seconds=progress['elapsed_seconds'])),flush=True)
    except BaseException as e:
        progress['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:stop.set()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','smoke','replay','full','pipeline']);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.stage=='prepare':prepare()
    elif a.stage=='pipeline':
        for stage in ['smoke','replay','full']:execute(a.run.resolve(),stage)
    else:execute(a.run.resolve(),a.stage)
