"""Missing neutral/label controls; archived source fitter and paired inputs unchanged."""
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

ROOT=common.ROOT
CONFIG=ROOT/'experiments/configs/source_support_mean_control.json'
read,sha,create,put,check=common.read,common.sha,common.create,common.put,common.check
MEAN='raw_ce_kd_support_mean'
LABEL='raw_ce_support_labels'


def prepare():
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    req=read(CONFIG);common.timer(req['budget']['CPU_prepare_seconds'])
    parent=ROOT/req['parent_run'];old=check(parent,full=True)
    assert read(parent/'completed_research_unit_receipt.json')['status']=='completed_and_curated'
    assert read(ROOT/req['cost_run']/'completed_research_unit_receipt.json')['status']=='completed_and_curated'
    with np.load(parent/'source_schedule.npz') as z:schedule={k:z[k].copy() for k in z.files}
    with np.load(parent/'support_target_directions.npz') as z:previous={k:z[k].copy() for k in z.files}
    import torch
    torch.set_num_threads(2)
    pair=torch.softmax(4*torch.from_numpy(schedule['teacher_directions']),dim=-1).numpy().reshape(512,2,25,5)
    desired=(pair[:,0]+pair[:,1])*.5
    direction=np.log(desired)/np.float32(4);direction-=direction.mean(-1,keepdims=True)
    assert direction.dtype==np.float32
    realized=torch.softmax(4*torch.from_numpy(direction),dim=-1).numpy()
    error=float(abs(realized-desired).max());assert error<=5e-7
    np.testing.assert_array_equal(realized.argmax(-1),desired.argmax(-1))
    targets={name:np.repeat(direction,2,axis=0) for name in req['conditions']}
    for d in targets.values():np.testing.assert_array_equal(d[::2],d[1::2])
    cfg=copy.deepcopy(old['config']);cfg.update(study=req['study'],parent_run=req['parent_run'])
    cfg['source'].update(conditions=req['conditions'],steps=1024,score_scale=4,student_raw_gain=8,
        checkpoint='Final1024updates only;exact parent pairedinput schedule;no selection.')
    cfg['budget'].update(GPU_total_seconds=3000,source_stage_seconds=3000,GPU_physical_index=6,
        GPU_memory_GiB=2.25,GPU_process_cap_GiB=2.75,minimum_free_GiB=3.125,host_RSS_GiB=6,
        CPU_threads=2,CPU_prepare_seconds=180,CPU_analysis_seconds=360,CPU_audit_seconds=180,
        source_fits=2,source_smoke_steps_per_arm=2,target_fits=0)
    from data.datamgr import TransformLoader
    TransformLoader(224).get_composed_transform(aug=False)
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_support_mean_control')
    run.mkdir();(run/'source_code').mkdir();(run/'arms').mkdir()
    for name in ['source_images.json','source_tasks.json','source_original_schedule.npz','source_context_assignments.npz',
                 'novel_B_contexts.json','novel_B_teacher_probability.npy']:shutil.copy2(parent/name,run/name)
    schedule['teacher_directions']=targets[MEAN];np.savez_compressed(run/'source_schedule.npz',**schedule)
    np.savez_compressed(run/'support_target_directions.npz',**targets,
        original_A=previous['original_A'],original_B=previous['original_B'],
        expected_mean_probabilities=desired,realized_CPU_mean_probabilities=realized,mean_direction=direction)
    with np.load(parent/'teacher_context_targets.npz') as z:refs={k:z[k].copy() for k in z.files}
    refs['Qwen_mean']=direction;np.savez_compressed(run/'teacher_context_targets.npz',**refs)
    with np.load(parent/'source_schedule.npz') as z:
        for key in z.files:
            if key!='teacher_directions':np.testing.assert_array_equal(schedule[key],z[key])
    create(run/'target_contract.json',dict(status='passed',paired1024input_schedule_and_order_bitexact=True,
        original_source_query_and_support_roles_unchanged=True,source_query_probabilities=12800,
        arithmetic_probability_mean=True,logit_averaging=False,teacher_row_L2_normalization=False,
        CPU_encoded_probability_max_error=error,numerical_probability_tolerance=5e-7,
        mean_teacher_argmax_unchanged_all_source_queries=True,two_context_targets_bitidentical=True,
        original_FP32_teacher_probability_pair_mean_simplex_error=float(abs(desired.sum(-1)-1).max()),
        label_condition_omits_KD=True,new_images=False,new_teacher_forward=False,new_labels=False,
        target_query_labels_used=False,new_method_claim=False))
    sources=dict(old['source_hashes'])
    for path in [CONFIG,Path(__file__).resolve(),ROOT/req['literature'],
                 ROOT/'scripts/source_support_mean_analysis.py',ROOT/'scripts/source_support_mean_response.py',
                 ROOT/'scripts/curate_source_support_mean_control.py']:sources[str(path)]=sha(path)
    for i,path in enumerate(sources):shutil.copy2(path,run/'source_code'/f'{i:02d}_{Path(path).name}')
    inputs=dict(old['input_hashes'])
    for name in ['registration.json','completed_research_unit_receipt.json','gpu_smoke.json','source_schedule.npz',
                 'support_target_directions.npz','analysis.json','response.json','paired_response_arrays.npz',
                 'paired_response_contributions.npz','scores.npz','seen_comparison_scores.npz','per_unique_query_image_counts.npz']:
        inputs[str(parent/name)]=sha(parent/name)
    for name in ['registration.json','curation.json','completed_research_unit_receipt.json']:
        path=ROOT/req['cost_run']/name;inputs[str(path)]=sha(path)
    for name,cmd in [('git_status.txt',['git','status','--short']),('tracked_dirty.diff',['git','diff','--binary']),
                     ('pip_freeze.txt',[sys.executable,'-m','pip','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    manifest=['source_schedule.npz','source_original_schedule.npz','source_images.json','source_tasks.json',
        'teacher_context_targets.npz','support_target_directions.npz','source_context_assignments.npz',
        'novel_B_contexts.json','novel_B_teacher_probability.npy','target_contract.json']
    create(run/'registration.json',dict(status='registered_before_two1024step_source_fits',UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg,request=req,source_hashes=sources,input_hashes=inputs,manifest_hashes={n:sha(run/n) for n in manifest},
        original_weights=old['original_weights'],baseline_features=old['baseline_features'],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),command=[sys.executable,*sys.argv],
        python=sys.version,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-begin,
        environment={k:os.environ.get(k) for k in ['PYTHONPATH','CUDA_VISIBLE_DEVICES','LD_LIBRARY_PATH','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        source_validation_exposed=True,source_test_used=False,new_target_fits=0,new_method_claim=False,goal_complete=False))
    create(run/'state.json',dict(status='registered',source_conditions_completed=[],failures=[],GPU_seconds=0,no_active_GPU_job=True))
    signal.setitimer(signal.ITIMER_REAL,0);print(str(run.relative_to(ROOT)),flush=True)


def local_fit(run,cfg,original,condition,store,schedule,targets,smoke):
    local=dict(schedule);local['teacher_directions']=targets[condition]
    alias='raw_ce_kd_real' if condition==MEAN else 'raw_ce_labels';assert condition in [MEAN,LABEL]
    folder=run/'arms'/(condition+('_smoke' if smoke else ''));folder.mkdir()
    weights,rec,adapter=fitter.fit(folder,cfg,original,alias,store,local,smoke=smoke)
    rec=copy.deepcopy(rec);rec.update(condition=condition,fitter_alias=alias,teacher_support_attachment=condition,
        teacher_target_kind='arithmetic_probability_mean' if condition==MEAN else 'inactive_placeholder',
        teacher_reference_per_class=10 if condition==MEAN else 0,
        teacher_reference_heads=[5,5] if condition==MEAN else [],teacher_reference_ridge=[1.,1.] if condition==MEAN else [],
        source_query_class_labels_used_for_target_repair=False,source_query_class_labels_used_for_control_permutation=False,
        target_query_labels_used=False,teacher_directions_archive_sha256=sha(run/'support_target_directions.npz'),
        actual_loss='1000*(CE(8*center(rawridge),source_y)+KL(mean teacher q||student p))' if condition==MEAN else '1000*CE(8*center(rawridge),source_y)')
    assert rec['teacher_loss_applied']==(condition==MEAN)
    if condition==LABEL:assert all(x==0 for x in rec['teacher_losses'])
    if not smoke:
        outputs={}
        for suffix in ['adapter.pt','canonical.pt','features.npz']:
            dest=run/f'source_{condition}_{suffix}';os.link(folder/f'source_{alias}_{suffix}',dest);outputs[dest.name]=sha(dest)
        rec.update(original_fitter_record=str((folder/f'source_{alias}_record.json').relative_to(run)),
            original_fitter_record_sha256=sha(folder/f'source_{alias}_record.json'),output_hashes=outputs)
        create(run/f'source_{condition}_record.json',rec)
    return weights,rec,adapter


def gpu(run):
    import torch
    cfg=binding.setup(run,'fit');reg=read(run/'registration.json');state=read(run/'state.json');assert state['status']=='registered'
    original=torch.jit.load(reg['original_weights'],map_location='cpu').state_dict()
    store=common.PixelRows(ROOT/cfg['pixel_run']/'train_pixels.npy')
    with np.load(run/'source_schedule.npz') as z:schedule={k:z[k].copy() for k in z.files}
    with np.load(run/'support_target_directions.npz') as z:
        targets={n:z[n].copy() for n in cfg['source']['conditions']};expected=z['expected_mean_probabilities'].copy()
    begin=time.monotonic();state.update(status='smoke_running',no_active_GPU_job=False);put(run/'state.json',state)
    actual=np.array([torch.softmax(4*torch.from_numpy(row).cuda(),dim=1).cpu().numpy() for row in targets[MEAN]])
    target_error=float(abs(actual[::2]-expected).max());assert target_error<=5e-7
    np.testing.assert_array_equal(actual[::2],actual[1::2]);np.testing.assert_array_equal(actual[::2].argmax(-1),expected.argmax(-1))
    np.save(run/'mean_GPU_probabilities.npy',actual)
    model,params=common.new_model(original,cfg['source']['model_seed'],['object']*5,run/'model_build.log')
    initial=common.encode(model,params,store.rows(list(range(10))))
    with np.load(reg['baseline_features']) as z:np.testing.assert_array_equal(initial,z['train_X'][:10])
    del model,params,initial;common.clear_cpu();torch.cuda.empty_cache()
    checkpoint=common.canonical.checkpoint_smoke(run,original,store.rows([0,1]),None)
    parent=ROOT/cfg['parent_run'];raw=ROOT/read(parent/'registration.json')['config']['parent_run'];replays=[]
    for folder,alias,reference_name,schedule_name in [(parent,'raw_ce_kd_real','raw_ce_kd_support_matched','source_schedule.npz'),
                                                    (raw,'raw_ce_labels','raw_ce_labels','source_schedule.npz')]:
        with np.load(folder/schedule_name) as z:legacy={k:z[k].copy() for k in z.files}
        out=run/'arms'/('replay_'+reference_name);out.mkdir()
        weights,rec,adapter=fitter.fit(out,cfg,original,alias,store,legacy,smoke=True)
        reference=next(v for v in read(folder/'gpu_smoke.json')['all_three_conditions'] if v['condition']==reference_name)
        for key in ['losses','label_losses','teacher_losses','gradient_norms']:np.testing.assert_array_equal(rec[key],reference[key])
        assert rec['delta_records']==reference['delta_records'];replays.append(dict(condition=reference_name,two_update_losses_gradients_deltas_bitexact=True))
        del weights,adapter;common.clear_cpu();torch.cuda.empty_cache()
    smokes=[]
    for condition in cfg['source']['conditions']:
        weights,rec,adapter=local_fit(run,cfg,original,condition,store,schedule,targets,True)
        assert rec['steps']==2 and rec['frozen_parameters_exact'] and rec['merged_feature_bitexact']
        smokes.append(rec);del weights,adapter;common.clear_cpu();torch.cuda.empty_cache()
    create(run/'gpu_smoke.json',dict(status='passed',FP32_checkpoint=checkpoint,original_replays=replays,
        all_two_conditions=smokes,GPU_encoded_mean_probability_max_error=target_error,
        actual_GPU_mean_probabilities_sha256=sha(run/'mean_GPU_probabilities.npy'),
        two_context_targets_bitidentical=True,all_mean_target_argmax_unchanged=True))
    state['status']='source_running';put(run/'state.json',state)
    for condition in cfg['source']['conditions']:
        weights,rec,_=local_fit(run,cfg,original,condition,store,schedule,targets,False)
        assert rec['successful_optimizer_steps_range']==[1024,1024]
        del weights;common.clear_cpu();torch.cuda.empty_cache()
        state['source_conditions_completed'].append(condition);state['GPU_seconds']=time.monotonic()-begin;put(run/'state.json',state)
    store.close();state.update(status='source_complete',no_active_GPU_job=True);put(run/'state.json',state)


def supervise(run):
    cfg=check(run,full=True)['config'];budget=cfg['budget'];assert read(run/'state.json')['status']=='registered'
    begin=time.monotonic();rec=dict(status='running',supervisor_pid=os.getpid(),started_unix=time.time(),
        GPU_process_seconds_cap=3000,stages=[],peak_child_RSS_bytes=0,peak_observed_GPU_MiB=0,GPU_monitor_failures=0)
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
                    if time.monotonic()-begin>=2999:rec['resource_violation']='GPU_process_wall_time'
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
    for script in ['source_support_mean_analysis.py','source_support_mean_response.py']:
        remaining=budget['CPU_analysis_seconds']-(time.monotonic()-cpu_begin);assert remaining>0
        code=subprocess.run([sys.executable,str(ROOT/'scripts'/script),'--run',str(run)],env=env,timeout=remaining).returncode
        if code:rec['CPU_analysis_exit_code']=code;put(run/'process.json',rec);raise SystemExit(code)
    rec['CPU_analysis_exit_code']=0;rec['CPU_analysis_total_seconds']=time.monotonic()-cpu_begin;put(run/'process.json',rec)
    print(dict(status='GPU_and_analysis_completed',GPU_seconds=rec['GPU_process_seconds']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','fit','extract','supervise']);parser.add_argument('--run');args=parser.parse_args()
    if args.stage=='prepare':prepare()
    else:{'fit':gpu,'extract':binding.extract,'supervise':supervise}[args.stage]((ROOT/args.run).resolve())
