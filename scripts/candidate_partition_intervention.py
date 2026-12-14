"""Prepare targets and reuse the original GPU executor with private loss dispatch."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import os
import resource
import shutil
import subprocess
import sys
import time
import types
import numpy as np
import torch
import candidate_partition_transfer as method
import decision_reference_intervention as legacy
from run_kd_readout_replication import ROOT,read,write,sha,timer
from student_evidence_response import npdata,softmax,image_tensors

CONFIG=ROOT/'experiments/configs/candidate_partition_intervention.json'


def prepare():
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';torch.set_num_threads(2)
    parent=ROOT/cfg['parent'];pm=read(parent/'metadata.json');assert pm['status']=='completed_audited'
    tasks=read(parent/'tasks.json');images=read(parent/'images.json');inputs=read(parent/'inputs.json');splits=read(parent/'splits.json')
    assert len(tasks)==4 and {t['dataset'] for t in tasks}==set(cfg['datasets'])
    records={(r['task_id'],r['condition']):r for r in map(__import__('json').loads,(parent/'full_conditions.jsonl').read_text().splitlines())}
    previous=npdata(parent/'targets.npz');newtargets={};newinputs=[];pins={};checks={}
    proposal=read(ROOT/cfg['proposal_result']);proposalrun=ROOT/proposal['run'];cachedpairs=npdata(proposalrun/'predictions.npz')
    def pin(p,expected=None):
        p=Path(p);h=sha(p)
        if expected is not None:assert h==expected,str(p)
        pins[str(p)]=h
    for f in ['metadata.json','tasks.json','images.json','inputs.json','targets.npz','splits.json','full_conditions.jsonl','audit.json','scores.npz']:pin(parent/f)
    pin(ROOT/cfg['proposal_result']);pin(proposalrun/'predictions.npz');pin(ROOT/pm['weights'],pm['weights_sha256'])
    for task,item in zip(tasks,inputs):
        tid=task['task_id'];assert item['task_id']==tid;ids=splits[tid]['U40'];e=splits[tid]['E']
        assert len(ids)==40 and len(e)==35 and not set(ids)&set(e)
        qt=previous[tid+'__teacher_reference'];qn=previous[tid+'__native_anchor']
        for pathkey in ['teacher_path','probe_input_path']:pin(item[pathkey])
        teacher=npdata(item['teacher_path']);np.testing.assert_array_equal(qt[ids],softmax(teacher['original']).mean(0)[ids])
        native=npdata(item['controls']['native']['path']);np.testing.assert_array_equal(qn[ids],softmax(native['original'])[ids])
        pair=np.argsort(-qn[ids],axis=1,kind='stable')[:,:2];np.testing.assert_array_equal(pair,cachedpairs[tid+'__pair'][ids])
        indicator=np.zeros((40,5));indicator[np.arange(40)[:,None],pair]=1
        for code,condition in method.MODES.items():
            target=np.zeros((100,16));target[ids]=np.concatenate([qt[ids],qn[ids],indicator+1,np.full((40,1),code)],1)
            assert np.all(target[ids]>0) and not np.any(target[e]) and not np.any(target[:25]);newtargets[tid+'__'+condition]=target
        for key in ['point_q','real','shuffled']:newtargets[tid+'__'+key]=previous[tid+'__'+key]
        # Native-replay is an executor label only: it reproduces the old TT teacher-reference trajectory.
        newtargets[tid+'__native_anchor']=qt
        row=records[tid,'teacher_reference'];controls={**item['controls']}
        controls['historical_native_anchor']=controls['anchor_only']
        controls['anchor_only']=dict(path=str(parent/row['output']),sha256=row['output_sha256'],checkpoint=str(parent/row['adapters']),
                                    checkpoint_sha256=row['adapters_sha256'],initial_hash=row['initial_adapters_sha256'],trained_hash=row['trained_adapters_sha256'])
        for name,c in controls.items():
            pin(c['path'],c['sha256'])
            if 'checkpoint' in c:pin(c['checkpoint'],c['checkpoint_sha256'])
        views,hashes=image_tensors(task,images,read(item['probe_input_path'])['interventions']);assert hashes==item['input_hashes'];del views
        for k in task['image_keys']:pin(images[k]['path'],images[k]['sha256'])
        newinputs.append({**item,'controls':controls})
        checks[tid]=dict(all40proposals_equal_prior_native_only_pairs=True,teacher_and_native_U_targets_bitexact=True,
                         same_initial_hash_as_TT=row['initial_adapters_sha256'],no_E_or_support_metadata_targets=True)
    smoke=method.cpu_smoke();smoke.update(real_target_checks=checks,all400images_hashed_and1200views_bitexact=True,query_labels_used=False)
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_candidate_partition_intervention');run.mkdir()
    for f,value in [('tasks.json',tasks),('images.json',images),('inputs.json',newinputs),('splits.json',splits),('CPU_smoke.json',smoke)]:write(run/f,value)
    np.savez_compressed(run/'targets.npz',**newtargets)
    sources=list(pm['source_hashes'])+['scripts/candidate_partition_intervention.py','scripts/candidate_partition_transfer.py',
          'scripts/analyze_candidate_partition.py',str(CONFIG.relative_to(ROOT)),cfg['literature']]
    sources=list(dict.fromkeys(sources))
    for f in sources:
        dst=run/'source'/f;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dst)
    for f,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--binary']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/f).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    m=dict(status='registered_before_GPU',config=cfg,source_hashes={f:sha(ROOT/f) for f in sources},parent_hashes=pins,
           artifacts={f:sha(run/f) for f in ['tasks.json','images.json','inputs.json','splits.json','targets.npz','CPU_smoke.json','git-status.txt','git.diff','pip-freeze.txt']},
           weights=pm['weights'],weights_sha256=pm['weights_sha256'],source_provenance=pm['source_provenance'],imported_source_sha256=pm['imported_source_sha256'],
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,
           command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-start,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
           stages={},failures=[],formal_outcomes_opened=False,confirmation=False,new_method_claim=False,goal_complete=False,
           execution_code_contract='Unchanged decision_reference_intervention.execute codeobject,private method module;unchanged response_native_anchor.train codeobject,private torchfunctional namespace. Replay alias points to TT teacher_reference,not old native_anchor.')
    assert m['peak_host_RSS_bytes']<=cfg['budget']['host_memory_GiB']*2**30
    write(run/'metadata.json',m);write(run/'registered_metadata.json',m);timer(0)
    print(__import__('json').dumps(dict(run=str(run.relative_to(ROOT)),status=m['status'],CPU_prepare_seconds=m['CPU_prepare_seconds'],CPU_smoke=smoke)),flush=True)


def execute(run,stage):
    fn=types.FunctionType(legacy.execute.__code__,{**legacy.execute.__globals__,'method':method},name=legacy.execute.__name__,
                          argdefs=legacy.execute.__defaults__,closure=legacy.execute.__closure__)
    assert fn.__code__ is legacy.execute.__code__
    return fn(run,stage)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','smoke','replay','full','pipeline']);parser.add_argument('--run',type=Path);a=parser.parse_args()
    if a.stage=='prepare':prepare()
    elif a.stage=='pipeline':
        for stage in ['smoke','replay','full']:execute(a.run.resolve(),stage)
    else:execute(a.run.resolve(),a.stage)
