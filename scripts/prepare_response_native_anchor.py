"""CPU readiness of one factorial: real existing controls, image hashes and label-free targets."""
from datetime import datetime,timezone
import gc
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
import numpy as np
import torch
from run_kd_readout_replication import ROOT,read,write,sha,timer
from run_atha_specificity import state_hash
from student_evidence_response import npdata,softmax,image_tensors
from response_input_coverage import target_packet

CONFIG=ROOT/'experiments/configs/response_native_anchor_factorial.json'

def prepare():
    start=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_seconds'])
    parent=ROOT/cfg['parent_run'];point=ROOT/cfg['point_control_run'];pm=read(parent/'metadata.json');qm=read(point/'metadata.json')
    assert pm['status']=='completed_audited' and read(parent/'audit.json')['status']=='passed'
    assert qm['status']=='completed_audited' and read(point/'audit.json')['bitexact_zero_weight_replays']==2
    tasks=read(parent/'tasks.json');assert tasks==read(point/'tasks.json')
    for d in cfg['datasets']:assert sorted(t['episode_id'] for t in tasks if t['dataset']==d)==cfg['episode_ids']
    import json
    full={(r['task_id'],r['condition']):r for r in [json.loads(s) for s in (parent/'full_conditions.jsonl').read_text().splitlines()]}
    ins={r['task_id']:r for r in read(parent/'inputs.json')};pins={r['task_id']:r for r in read(point/'inputs.json')}
    splits=read(parent/'splits.json');targets=npdata(parent/'targets.npz');images=read(parent/'images.json')
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_response_native_anchor_factorial');run.mkdir();(run/'teacher').mkdir()
    parentfiles=[p/f for p in [parent,point] for f in ['metadata.json','audit.json','tasks.json','inputs.json']]
    parentfiles += [parent/f for f in ['splits.json','targets.npz','images.json','full_conditions.jsonl']]
    values={};newinputs=[];checked=0;controlstates=0
    for task in tasks:
        tid=task['task_id'];item=ins[tid];split=splits[tid]
        teacher_path=parent/item['teacher_path'];assert sha(teacher_path)==item['teacher_sha256'];parentfiles.append(teacher_path)
        shutil.copy2(teacher_path,run/'teacher'/(tid+'.npz'));teach=npdata(teacher_path)
        expected,den=target_packet(teach,split);assert den==split['denominator']
        for key in ['real','shuffled','point_q']:np.testing.assert_array_equal(expected[key],targets[tid+'__'+key]);values[tid+'__'+key]=expected[key]
        native=item['archived']['native'];assert sha(native['path'])==native['sha256'];parentfiles.append(Path(native['path']))
        z=npdata(native['path'],['original'])['original'];assert z.shape==(100,5) and np.isfinite(z).all()
        anchor=np.zeros((100,5));u=np.array(split['U40']);anchor[u]=softmax(z[u].astype(float))
        assert np.all(anchor[u]>0) and np.allclose(anchor[u].sum(1),1)
        assert np.count_nonzero(anchor[np.r_[np.arange(25),split['E']]])==0
        values[tid+'__native_anchor']=anchor
        controls={}
        raw=pins[tid]['states']['RAW_full']
        controls['point_only']=dict(path=raw['evaluation_output'],sha256=raw['evaluation_output_sha256'],checkpoint=raw['checkpoint'],checkpoint_sha256=raw['checkpoint_sha256'],initial_hash=raw['initial_hash'],trained_hash=raw['trained_hash'])
        for name,c in [('real_response','U40'),('shuffled_response','U40_shuffled')]:
            r=full[tid,c];controls[name]=dict(path=str(parent/r['output']),sha256=r['output_sha256'],checkpoint=str(parent/r['adapters']),checkpoint_sha256=r['adapters_sha256'],initial_hash=r['initial_adapters_sha256'],trained_hash=r['trained_adapters_sha256'])
        for c,entry in controls.items():
            for key in ['path','checkpoint']:assert sha(entry[key])==entry['sha256' if key=='path' else 'checkpoint_sha256'];parentfiles.append(Path(entry[key]))
            ck=torch.load(entry['checkpoint'],map_location='cpu',weights_only=True);names=sorted(ck['initial'])
            assert len(names)==145 and state_hash(ck['initial'],names)==entry['initial_hash']==task['cached']['initial_adapters_sha256']
            assert state_hash(ck['trained'],names)==entry['trained_hash'];controlstates+=1;del ck
            a=npdata(entry['path'],['original','changed']);assert a['original'].shape==(100,5) and a['changed'].shape==(100,2,5)
        assert sha(item['probe_input_path'])==item['probe_input_sha256'];parentfiles.append(Path(item['probe_input_path']))
        views,hashes=image_tensors(task,images,read(item['probe_input_path'])['interventions']);assert hashes==item['input_hashes']
        checked+=sum(len(v) for v in hashes.values());del views;gc.collect()
        newinputs.append(dict(task_id=tid,native=native,controls=controls,teacher_path='teacher/'+tid+'.npz',teacher_sha256=sha(teacher_path),probe_input_path=item['probe_input_path'],probe_input_sha256=item['probe_input_sha256'],input_hashes=hashes))
    rng=np.random.default_rng(84578);z=rng.normal(size=(9,2,5));shift=rng.normal(size=(9,1,5))
    np.testing.assert_allclose(softmax(z[:,1]-z[:,0]),softmax((z+shift)[:,1]-(z+shift)[:,0]),atol=1e-14,rtol=0)
    q=softmax(z[:,0]);kl=np.mean(np.sum(q*(np.log(q)-np.log(softmax((z+shift)[:,0]))),1));assert kl>0
    for name in ['tasks.json','images.json','splits.json']:shutil.copy2(parent/name,run/name)
    write(run/'inputs.json',newinputs);np.savez_compressed(run/'targets.npz',**values)
    sources=['scripts/prepare_response_native_anchor.py',str(CONFIG.relative_to(ROOT)),cfg['literature'],'AGENTS.md','docs/EXPERIMENT_RULES.md']
    sources=list(dict.fromkeys(sources+list(pm['source_hashes'])))
    for f,h in pm['source_hashes'].items():assert sha(ROOT/f)==h
    for f in sources:
        dst=run/'source'/f;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dst)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--binary']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    m=dict(status='CPU_ready_GPU_driver_pending',registered_UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
           source_hashes={f:sha(ROOT/f) for f in sources},parent_hashes={str(p):sha(p) for p in parentfiles},
           artifacts={f:sha(run/f) for f in ['tasks.json','images.json','splits.json','inputs.json','targets.npz']},
           weights=pm['weights'],weights_sha256=pm['weights_sha256'],source_provenance=pm['source_provenance'],imported_source_sha256=pm['imported_source_sha256'],
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,
           CPU_prepare_seconds=time.monotonic()-start,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,command=[sys.executable,*sys.argv],
           checks=dict(archived_control_states=controlstates,raw_image_and_view_hashes=checked,anchor_U40_only=True,teacher_response_targets_unchanged=True,class_shift_preserves_response_but_not_original_KL=True),
           protocol=cfg['protocol'],stages={},failures=[],GPU_seconds=0,new_fits=0,formal_outcomes_opened=False,
           pending='Implement/freezeGPUdriver,trainerandindependentauditor,then6smokesand6fullpathreplays. NoGPUorformaltraininglaunchedbythisCPUreadinessstep.')
    assert m['peak_host_RSS_bytes']<cfg['budget']['host_memory_GiB']*2**30
    write(run/'metadata.json',m);write(run/'CPU_ready_metadata.json',m)
    signal=__import__('signal');signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(run=str(run.relative_to(ROOT)),status=m['status'],checks=m['checks'],CPU_seconds=m['CPU_prepare_seconds']),flush=True)

if __name__=='__main__':prepare()
