"""Balanced support/teacher attachment using the archived raw-score source fitter."""
import argparse
import copy
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np

import source_ce_kl_objective_control as common
import source_raw_score_repair_fit as fitter
import source_teacher_binding_recovery as binding
from audit_source_task_direction_kd import primal

ROOT=common.ROOT
CONFIG=ROOT/'experiments/configs/source_support_target_binding.json'
read,sha,create,put,check=common.read,common.sha,common.create,common.put,common.check


def prob(z):
    x=z-z.max(-1,keepdims=True);e=np.exp(x);return e/e.sum(-1,keepdims=True)


def prepare():
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    req=read(CONFIG);b=req['budget'];common.timer(b['CPU_prepare_seconds'])
    parent,context,paired,ev=[ROOT/req[k] for k in ['parent_run','context_run','paired_support_run','evaluation_run']]
    old=check(parent,full=True);check(context,full=True)
    assert read(parent/'completed_research_unit_receipt.json')['status']=='completed_and_curated'
    assert read(context/'completed_research_unit_receipt.json')['status']=='completed_and_curated'
    assert read(paired/'curation.json')['status']=='independently_curated'
    with np.load(parent/'source_schedule.npz') as z:original={k:z[k].copy() for k in z.files}
    with np.load(paired/'matched_assignments.npz') as z:
        A,B,classes=[z[k].copy() for k in ['original','replaced','classes']]
    np.testing.assert_array_equal(A,original['indices']);np.testing.assert_array_equal(classes,original['classes'])
    np.testing.assert_array_equal(A[:,25:],B[:,25:]);np.testing.assert_array_equal(A//32,B//32)
    for a,c in zip(A,B):assert len(set(c.tolist()))==50 and not set(a[:25])&set(c[:25])
    teacher_path=ROOT/'experiments/runs/20261019T181311_691496Z_qwen_source_comparison/source_qwen_features.npz'
    with np.load(teacher_path) as z:T=z['train_V'].copy()
    da=[];db=[];error=0.
    for a,c in zip(A,B):
        sa=common.core.task_numpy(T[a]);sb=common.core.task_numpy(T[c])
        witness=primal(T[c]);np.testing.assert_allclose(sb,witness,atol=1e-9,rtol=0)
        error=max(error,float(abs(sb-witness).max()));da.append(common.unit(sa).astype(np.float32));db.append(common.unit(sb).astype(np.float32))
    da,db=np.array(da),np.array(db);np.testing.assert_array_equal(da,original['teacher_directions'])
    with np.load(paired/'frozen_arrays.npz') as z:
        np.testing.assert_allclose(prob(4*db.astype(np.float64)).reshape(-1,5),z['replaced__q'],atol=1e-14,rtol=0)
    with np.load(context/'teacher_context_targets.npz') as z:rich=z['Qwen27'].copy()
    orientation=np.random.default_rng(req['source_protocol']['pair_orientation_seed']).integers(0,2,512)
    indices=[];matched=[];crossed=[];larger=[];frames=[]
    for i,flip in enumerate(orientation):
        for f in [int(flip),1-int(flip)]:
            indices.append([A,B][f][i]);matched.append([da,db][f][i]);crossed.append([da,db][1-f][i]);larger.append(rich[i]);frames.append(f)
    targets=dict(zip(req['conditions'],map(np.asarray,[matched,crossed,larger])))
    schedule={k:np.repeat(v,2,axis=0) for k,v in original.items()}
    schedule['indices']=np.array(indices);schedule['teacher_directions']=targets[req['conditions'][0]]
    assert schedule['indices'].shape==(1024,50)
    np.testing.assert_array_equal(schedule['indices'][::2,25:],schedule['indices'][1::2,25:])
    for i in range(512):
        x=targets[req['conditions'][0]][2*i:2*i+2];z=targets[req['conditions'][1]][2*i:2*i+2]
        np.testing.assert_array_equal(x,z[::-1]);np.testing.assert_array_equal(x.sum(0),z.sum(0))
        np.testing.assert_array_equal(targets[req['conditions'][2]][2*i],targets[req['conditions'][2]][2*i+1])
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(2);y=torch.arange(5).repeat_interleave(5)
    probs={n:F.softmax(4*torch.from_numpy(d),dim=-1).numpy() for n,d in targets.items()}
    np.testing.assert_array_equal(probs[req['conditions'][0]].reshape(512,2,25,5),probs[req['conditions'][1]].reshape(512,2,25,5)[:,::-1])
    rng=np.random.default_rng(20261122);p=prob(rng.normal(size=(2,25,5)));q=probs[req['conditions'][0]][:2].astype(np.float64)
    lp=np.log(p);direct=((q[::-1]*(np.log(q[::-1])-lp)).sum()-(q*(np.log(q)-lp)).sum())/50
    coupling=((q[0]-q[1])*(lp[0]-lp[1])).sum()/50
    assert abs(direct-coupling)<1e-12
    # New support inventories are frozen without consulting query labels or outcomes.
    tasks=[t for t in read(ev/'tasks.json') if t['mode']=='uniform'];assert len(tasks)==192
    rr=np.random.default_rng(20261121);novel=[]
    qfeature=np.load(ev/'features_Qwen.npy',mmap_mode='r');novel_teacher=[]
    for t in tasks:
        support=[]
        for cl,old_support in zip(t['classes'],t['support']):
            pool=np.setdiff1d(np.arange(256*cl+4,256*cl+32),old_support);assert len(pool)==23
            support.extend(rr.choice(pool,5,replace=False).tolist())
        rows=support+t['query'][t['focal_local']]
        assert not set(support)&set(np.concatenate(t['query']).tolist())
        s=common.core.task_numpy(qfeature[rows]);w=primal(qfeature[rows]);np.testing.assert_allclose(s,w,atol=1e-9,rtol=0)
        novel.append(dict(task_id=t['task_id'],mode=t['mode'],support=support,rows=rows,
            focal_class=t['focal_class'],focal_local=t['focal_local'],repetition=t['repetition']))
        novel_teacher.append(prob(4*common.unit(s)))
    cfg=copy.deepcopy(old['config']);cfg['study']=req['study'];cfg['parent_run']=req['parent_run']
    cfg['context_run']=req['context_run'];cfg['evaluation_run']=req['evaluation_run']
    cfg['diagnostic_run']=read(context/'registration.json')['config']['diagnostic_run']
    cfg['source'].update(conditions=req['conditions'],steps=1024,score_scale=4,student_raw_gain=8,
        checkpoint='Final1024updates only;paired512source queries/classes;no selection.')
    cfg['budget'].update(GPU_total_seconds=4500,source_stage_seconds=4500,GPU_physical_index=6,GPU_memory_GiB=2.25,
        GPU_process_cap_GiB=2.75,minimum_free_GiB=3.125,host_RSS_GiB=6,CPU_threads=2,
        CPU_prepare_seconds=240,CPU_analysis_seconds=360,CPU_audit_seconds=180,source_fits=3,
        source_smoke_steps_per_arm=2,target_fits=0)
    from data.datamgr import TransformLoader
    TransformLoader(224).get_composed_transform(aug=False)
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_support_target_binding')
    run.mkdir();(run/'source_code').mkdir();(run/'arms').mkdir()
    for n in ['source_images.json','source_tasks.json']:shutil.copy2(parent/n,run/n)
    shutil.copy2(parent/'source_schedule.npz',run/'source_original_schedule.npz')
    shutil.copy2(context/'teacher_context_targets.npz',run/'teacher_context_targets.npz')
    np.savez_compressed(run/'source_schedule.npz',**schedule)
    np.savez_compressed(run/'support_target_directions.npz',**targets,original_A=da,original_B=db,frames=np.array(frames),orientation=orientation)
    np.savez_compressed(run/'source_context_assignments.npz',A=A,B=B,classes=classes)
    create(run/'novel_B_contexts.json',novel);np.save(run/'novel_B_teacher_probability.npy',np.array(novel_teacher))
    create(run/'target_contract.json',dict(status='passed',original512directions_bitexact=True,
        source_B512independent_SVD=True,max_B_score_error=error,source_B_probability_legacy_replay=True,
        source_pairs=512,source_updates=1024,all_per_query_target_vectors_and_mean_matched_crossed_exact=True,
        all_teacher_quality_entropy_and_target_marginals_preserved_matched_crossed=True,
        both_supports_disjoint_from_each_other_and_query=True,rich27_reference_valid_and_reused=True,
        contrast_entropy_cancellation_error=abs(direct-coupling),novel_B_heads_independent_SVD=192,
        source_label_use='Original task sampling/supervisedCE only. Context swap uses known paired row identity,not query correctness.',
        source_query_rows_duplicated_by_design=True,new_images=False,new_teacher_forward=False,
        target_query_labels_used=False))
    sources=dict(old['source_hashes'])
    for path in [CONFIG,Path(__file__).resolve(),ROOT/req['literature'],ROOT/'scripts/source_support_target_binding_analysis.py',
                 ROOT/'scripts/source_support_target_binding_response.py',ROOT/'scripts/curate_source_support_target_binding.py']:
        sources[str(path)]=sha(path)
    for i,p in enumerate(sources):shutil.copy2(p,run/'source_code'/f'{i:02d}_{Path(p).name}')
    inputs=[parent/n for n in ['registration.json','completed_research_unit_receipt.json','gpu_smoke.json','source_schedule.npz','source_images.json','analysis.json','scores.npz','seen_comparison_scores.npz']]
    inputs += [context/n for n in ['registration.json','completed_research_unit_receipt.json','teacher_context_targets.npz']]
    inputs += [paired/'matched_assignments.npz',paired/'frozen_arrays.npz',paired/'curation.json',teacher_path,
        ev/'tasks.json',ev/'candidate_images.json',ev/'features_Qwen.npy',ev/'scores.npz',ev/'image_bootstrap_draws.npz',
        Path(read(ev/'candidate_images.json')['array_path']),Path(old['original_weights']),Path(old['baseline_features']),
        ROOT/cfg['pixel_run']/'train_pixels.npy',ROOT/cfg['pixel_run']/'validation_pixels.npy']
    hashes={str(p):sha(p) for p in inputs}
    for p in [Path(old['original_weights']),ROOT/cfg['pixel_run']/'train_pixels.npy',ROOT/cfg['pixel_run']/'validation_pixels.npy']:
        assert hashes[str(p)]==old['input_hashes'][str(p)]
    for name,cmd in [('git_status.txt',['git','status','--short']),('tracked_dirty.diff',['git','diff','--binary']),('pip_freeze.txt',[sys.executable,'-m','pip','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    manifest=['source_schedule.npz','source_original_schedule.npz','source_images.json','source_tasks.json','teacher_context_targets.npz',
        'support_target_directions.npz','source_context_assignments.npz','novel_B_contexts.json','novel_B_teacher_probability.npy','target_contract.json']
    create(run/'registration.json',dict(status='registered_before_three1024step_source_fits',UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg,request=req,source_hashes=sources,input_hashes=hashes,manifest_hashes={n:sha(run/n) for n in manifest},
        original_weights=old['original_weights'],baseline_features=old['baseline_features'],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-begin,
        environment={k:os.environ.get(k) for k in ['PYTHONPATH','CUDA_VISIBLE_DEVICES','LD_LIBRARY_PATH','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        source_validation_exposed=True,source_test_used=False,new_target_fits=0,new_method_claim=False,goal_complete=False))
    create(run/'state.json',dict(status='registered',source_conditions_completed=[],failures=[],GPU_seconds=0,no_active_GPU_job=True))
    signal.setitimer(signal.ITIMER_REAL,0);print(str(run.relative_to(ROOT)),flush=True)


def local_fit(run,cfg,original,condition,store,schedule,targets,smoke):
    local=dict(schedule);local['teacher_directions']=targets[condition]
    folder=run/'arms'/(condition+('_smoke' if smoke else ''));folder.mkdir()
    weights,rec,adapter=fitter.fit(folder,cfg,original,'raw_ce_kd_real',store,local,smoke=smoke)
    rec=copy.deepcopy(rec);rec.update(condition=condition,fitter_alias='raw_ce_kd_real',
        teacher_support_attachment=condition,source_query_class_labels_used_for_target_repair=False,
        source_query_class_labels_used_for_control_permutation=False,target_query_labels_used=False,
        teacher_directions_archive_sha256=sha(run/'support_target_directions.npz'),
        teacher_reference_per_class=27 if condition.endswith('rich27') else 5,
        teacher_reference_ridge=5.4 if condition.endswith('rich27') else 1,
        actual_loss='1000*(CE(8*center(rawridge),source_y)+KL(softmax(4*teacher_direction)||same student p))')
    if not smoke:
        outputs={}
        for suffix in ['adapter.pt','canonical.pt','features.npz']:
            dest=run/f'source_{condition}_{suffix}';os.link(folder/f'source_raw_ce_kd_real_{suffix}',dest);outputs[dest.name]=sha(dest)
        rec['original_fitter_record']=str((folder/'source_raw_ce_kd_real_record.json').relative_to(run))
        rec['original_fitter_record_sha256']=sha(folder/'source_raw_ce_kd_real_record.json');rec['output_hashes']=outputs
        create(run/f'source_{condition}_record.json',rec)
    return weights,rec,adapter


def gpu(run):
    import torch
    cfg=binding.setup(run,'fit');reg=read(run/'registration.json');state=read(run/'state.json');assert state['status']=='registered'
    original=torch.jit.load(reg['original_weights'],map_location='cpu').state_dict()
    store=common.PixelRows(ROOT/cfg['pixel_run']/'train_pixels.npy')
    with np.load(run/'source_schedule.npz') as z:schedule={k:z[k].copy() for k in z.files}
    with np.load(run/'source_original_schedule.npz') as z:old_schedule={k:z[k].copy() for k in z.files}
    with np.load(run/'support_target_directions.npz') as z:targets={n:z[n].copy() for n in cfg['source']['conditions']}
    begin=time.monotonic();state.update(status='smoke_running',no_active_GPU_job=False);put(run/'state.json',state)
    model,params=common.new_model(original,cfg['source']['model_seed'],['object']*5,run/'model_build.log')
    actual=common.encode(model,params,store.rows(list(range(10))))
    with np.load(reg['baseline_features']) as z:np.testing.assert_array_equal(actual,z['train_X'][:10])
    del model,params,actual;common.clear_cpu();torch.cuda.empty_cache()
    checkpoint=common.canonical.checkpoint_smoke(run,original,store.rows([0,1]),None)
    old_smokes=read(ROOT/cfg['parent_run']/'gpu_smoke.json')['all_three_conditions'];replay=[]
    for condition in ['raw_ce_kd_real','raw_ce_kd_shuffle']:
        folder=run/'arms'/('replay_'+condition);folder.mkdir()
        weights,rec,adapter=fitter.fit(folder,cfg,original,condition,store,old_schedule,smoke=True)
        ref=next(x for x in old_smokes if x['condition']==condition)
        for key in ['losses','label_losses','teacher_losses','gradient_norms']:np.testing.assert_array_equal(rec[key],ref[key])
        assert rec['delta_records']==ref['delta_records'];replay.append(dict(condition=condition,two_update_losses_gradients_deltas_bitexact=True))
        del weights,adapter;common.clear_cpu();torch.cuda.empty_cache()
    smokes=[]
    for condition in cfg['source']['conditions']:
        weights,rec,adapter=local_fit(run,cfg,original,condition,store,schedule,targets,True)
        assert rec['steps']==2 and rec['frozen_parameters_exact'] and rec['merged_feature_bitexact']
        smokes.append(rec);del weights,adapter;common.clear_cpu();torch.cuda.empty_cache()
    create(run/'gpu_smoke.json',dict(status='passed',FP32_checkpoint=checkpoint,original_replays=replay,all_three_conditions=smokes))
    state['status']='source_running';put(run/'state.json',state)
    for condition in cfg['source']['conditions']:
        weights,rec,_=local_fit(run,cfg,original,condition,store,schedule,targets,False)
        assert rec['successful_optimizer_steps_range']==[1024,1024]
        del weights;common.clear_cpu();torch.cuda.empty_cache()
        state['source_conditions_completed'].append(condition);state['GPU_seconds']=time.monotonic()-begin;put(run/'state.json',state)
    store.close();state.update(status='source_complete',no_active_GPU_job=True);put(run/'state.json',state)


def supervise(run):
    cfg=check(run,full=True)['config'];b=cfg['budget'];assert read(run/'state.json')['status']=='registered'
    begin=time.monotonic();rec=dict(status='running',supervisor_pid=os.getpid(),started_unix=time.time(),
        GPU_process_seconds_cap=4500,stages=[],peak_child_RSS_bytes=0,peak_observed_GPU_MiB=0,GPU_monitor_failures=0)
    create(run/'process.json',rec)
    for stage in ['fit','extract']:
        command=[sys.executable,str(Path(__file__).resolve()),stage,'--run',str(run)];started=time.monotonic()
        with (run/f'{stage}_stdout.log').open('x') as log:
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            rec.update(active_stage=stage,child_pid=child.pid);put(run/'process.json',rec);print(dict(stage=stage,child_pid=child.pid),flush=True)
            checked=0.
            while child.poll() is None:
                try:
                    status=Path(f'/proc/{child.pid}/status').read_text();rss=int(next(x.split()[1] for x in status.splitlines() if x.startswith('VmRSS:')))*1024
                    rec['peak_child_RSS_bytes']=max(rec['peak_child_RSS_bytes'],rss)
                    if rss>6*1024**3:rec['resource_violation']='host_RSS'
                    if time.monotonic()-checked>5:
                        try:
                            value=subprocess.check_output(['nvidia-smi','-i','6','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=3)
                            for line in value.splitlines():
                                pid,mb=[x.strip() for x in line.split(',')]
                                if pid==str(child.pid):
                                    rec['peak_observed_GPU_MiB']=max(rec['peak_observed_GPU_MiB'],int(mb))
                                    if int(mb)>2816:rec['resource_violation']='GPU_process_memory'
                        except (subprocess.SubprocessError,ValueError):rec['GPU_monitor_failures']+=1
                        checked=time.monotonic()
                    if time.monotonic()-begin>=4499:rec['resource_violation']='GPU_process_wall_time'
                    if 'resource_violation' in rec:
                        os.killpg(child.pid,signal.SIGTERM)
                        try:child.wait(timeout=.5)
                        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                except (FileNotFoundError,ProcessLookupError,StopIteration):pass
                time.sleep(.25)
            rec['stages'].append(dict(stage=stage,pid=child.pid,exit_code=child.returncode,seconds=time.monotonic()-started,command=command))
            rec['GPU_process_seconds']=time.monotonic()-begin
            if child.returncode:
                rec.update(status='failed',child_pid=None);put(run/'process.json',rec)
                state=read(run/'state.json');state.update(status='technical_or_resource_failure',no_active_GPU_job=True);state['failures'].append(rec);put(run/'state.json',state)
                raise SystemExit(child.returncode)
            put(run/'process.json',rec)
    rec.update(status='completed',child_pid=None,GPU_process_seconds=time.monotonic()-begin);put(run/'process.json',rec)
    env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']='';cpu_begin=time.monotonic()
    for script in ['source_support_target_binding_analysis.py','source_support_target_binding_response.py']:
        remaining=b['CPU_analysis_seconds']-(time.monotonic()-cpu_begin)
        assert remaining>0
        code=subprocess.run([sys.executable,str(ROOT/'scripts'/script),'--run',str(run)],env=env,timeout=remaining).returncode
        if code:rec['CPU_analysis_exit_code']=code;put(run/'process.json',rec);raise SystemExit(code)
    rec['CPU_analysis_exit_code']=0;rec['CPU_analysis_total_seconds']=time.monotonic()-cpu_begin;put(run/'process.json',rec)
    print(dict(status='GPU_and_analysis_completed',GPU_seconds=rec['GPU_process_seconds']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','fit','extract','supervise']);p.add_argument('--run');args=p.parse_args()
    if args.stage=='prepare':prepare()
    else:{'fit':gpu,'extract':binding.extract,'supervise':supervise}[args.stage]((ROOT/args.run).resolve())
