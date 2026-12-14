"""One source class-assignment control using the unchanged canonical raw fitter."""
import argparse
import copy
from datetime import datetime,timezone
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

ROOT=common.ROOT;CONFIG=ROOT/'experiments/configs/source_non_target_identity_control.json'
read,sha,create,put,check=common.read,common.sha,common.create,common.put,common.check
X='raw_ce_kd_independent_crossed';P='raw_ce_kd_independent_crossed_permuted_non_target'


def probabilities(z):
    t=4*z.astype(np.float64);t-=t.max(-1,keepdims=True);q=np.exp(t);return q/q.sum(-1,keepdims=True)


def prepare():
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    req=read(CONFIG);common.timer(req['budget']['CPU_prepare_seconds']);parent=ROOT/req['parent_run'];old=check(parent,full=True)
    assert read(parent/'completed_research_unit_receipt.json')['status']=='completed_and_curated'
    with np.load(parent/'source_schedule.npz') as z:schedule={k:z[k].copy() for k in z.files}
    with np.load(parent/'support_target_directions.npz') as z:original=z[X].copy();frames=z['frames'].copy()
    assert original.shape==(1024,25,5) and schedule['indices'].shape==(1024,50)
    rng=np.random.default_rng(req['permutation_seed']);y=np.arange(5).repeat(5);indices=np.broadcast_to(np.arange(5),original.shape).copy()
    for t in range(1024):
        for j,label in enumerate(y):
            wrong=np.flatnonzero(np.arange(5)!=label);indices[t,j,wrong]=rng.permutation(wrong)
    permuted=np.take_along_axis(original,indices,axis=2)
    np.testing.assert_array_equal(np.sort(original,axis=2),np.sort(permuted,axis=2))
    np.testing.assert_array_equal(original[:,np.arange(25),y],permuted[:,np.arange(25),y])
    q,qp=probabilities(original),probabilities(permuted)
    expected=np.take_along_axis(q,indices,2);assert abs(qp-expected).max()<1e-14
    np.testing.assert_array_equal(q.argmax(2)==y,qp.argmax(2)==y)
    schedule['teacher_directions']=permuted
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_non_target_identity_control');run.mkdir();(run/'source_code').mkdir();(run/'arms').mkdir()
    for name in ['source_images.json','source_tasks.json','source_original_schedule.npz']:
        shutil.copy2(parent/name,run/name)
    np.savez_compressed(run/'source_schedule.npz',**schedule)
    np.savez_compressed(run/'non_target_assignments.npz',original_directions=original,permuted_directions=permuted,coordinate_indices=indices,frames=frames)
    create(run/'target_contract.json',dict(status='CPU_passed_GPU_pending',rows=25600,permutation_seed=req['permutation_seed'],
        uniform_four_coordinate_permutations=True,identity_draws_retained=True,true_class_direction_bitexact=True,sorted_direction_values_bitexact=True,
        FP64_probability_permutation_max_error=float(abs(qp-expected).max()),teacher_correctness_preserved_exact=True,
        changed_direction_rows=int(np.any(original!=permuted,axis=2).sum()),source_query_labels_used_to_fix_coordinate=True,
        target_query_labels_used=False,new_teacher_forward=False))
    cfg=copy.deepcopy(old['config']);cfg.update(study=req['study'],parent_run=req['parent_run'])
    cfg['source'].update(conditions=[P],steps=1024,score_scale=4,student_raw_gain=8,checkpoint='Final1024only;no selection',
        teacher='OriginalcrossedQwendirection values;only knownsource non-target coordinates uniformlypermuted. Unchanged canonical fitter.')
    cfg['budget']=copy.deepcopy(req['budget']);cfg['budget']['source_stage_seconds']=req['budget']['GPU_total_seconds']
    sources=dict(old['source_hashes'])
    for path in [CONFIG,Path(__file__).resolve(),ROOT/req['literature'],ROOT/'scripts/source_non_target_identity_analysis.py',ROOT/'scripts/curate_source_non_target_identity.py']:
        sources[str(path)]=sha(path)
    for j,path in enumerate(sources):shutil.copy2(path,run/'source_code'/f'{j:02d}_{Path(path).name}')
    inputs=dict(old['input_hashes'])
    for name in ['registration.json','completed_research_unit_receipt.json','source_schedule.npz','support_target_directions.npz','gpu_smoke.json',
                 'analysis.json','scores.npz','seen_comparison_scores.npz','per_unique_query_image_counts.npz','source_raw_ce_kd_independent_crossed_record.json']:
        inputs[str(parent/name)]=sha(parent/name)
    for name in ['completed_research_unit_receipt.json','analysis.json']:
        p=ROOT/req['accounting_run']/name;inputs[str(p)]=sha(p)
    ev=ROOT/cfg['evaluation_run'];bp=ROOT/cfg['binding_run'];raw=ROOT/read(bp/'registration.json')['config']['parent_run']
    for folder,names in [(ev,['tasks.json','scores.npz','image_bootstrap_draws.npz','candidate_images.json']),
                         (raw,['scores.npz'])]:
        for name in names:inputs[str(folder/name)]=sha(folder/name)
    for name,cmd in [('git_status.txt',['git','status','--short']),('tracked_dirty.diff',['git','diff','--binary']),('pip_freeze.txt',[sys.executable,'-m','pip','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    manifests=['source_images.json','source_tasks.json','source_original_schedule.npz','source_schedule.npz','non_target_assignments.npz','target_contract.json']
    create(run/'registration.json',dict(status='registered_before_one1024step_fit',UTC=datetime.now(timezone.utc).isoformat(),request=req,config=cfg,
        source_hashes=sources,input_hashes=inputs,manifest_hashes={n:sha(run/n) for n in manifests},original_weights=old['original_weights'],baseline_features=old['baseline_features'],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),command=[sys.executable,*sys.argv],
        python=sys.version,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-begin,
        environment={k:os.environ.get(k) for k in ['PYTHONPATH','CUDA_VISIBLE_DEVICES','LD_LIBRARY_PATH','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        source_validation_exposed=True,source_test_used=False,new_target_fits=0,new_method_claim=False,goal_complete=False))
    create(run/'state.json',dict(status='registered',source_conditions_completed=[],failures=[],GPU_seconds=0,no_active_GPU_job=True))
    signal.setitimer(signal.ITIMER_REAL,0);print(str(run.relative_to(ROOT)),flush=True)


def local_fit(run,cfg,original,store,schedule,smoke):
    folder=run/'arms'/('permuted_smoke' if smoke else 'permuted');folder.mkdir()
    weights,record,adapter=fitter.fit(folder,cfg,original,'raw_ce_kd_real',store,schedule,smoke=smoke)
    r=copy.deepcopy(record);r.update(condition=P,fitter_alias='raw_ce_kd_real',teacher_loss_applied=True,
        teacher_support_attachment='crossed_independent_A_C_with_non_target_coordinate_permutation',
        teacher_target_values_permuted_only=True,source_query_class_labels_used_for_control_permutation=True,
        source_query_class_labels_used_for_target_repair=False,target_query_labels_used=False,
        target_contract_sha256=sha(run/'GPU_target_invariants.json'),new_method_claim=False)
    if not smoke:
        outputs={}
        for suffix in ['adapter.pt','canonical.pt','features.npz']:
            dest=run/f'source_{P}_{suffix}';os.link(folder/f'source_raw_ce_kd_real_{suffix}',dest);outputs[dest.name]=sha(dest)
        r.update(output_hashes=outputs,original_fitter_record=str((folder/'source_raw_ce_kd_real_record.json').relative_to(run)),
            original_fitter_record_sha256=sha(folder/'source_raw_ce_kd_real_record.json'))
        create(run/f'source_{P}_record.json',r)
    return weights,r,adapter


def gpu(run):
    import torch
    cfg=binding.setup(run,'fit');reg=read(run/'registration.json');state=read(run/'state.json');assert state['status']=='registered'
    original=torch.jit.load(reg['original_weights'],map_location='cpu').state_dict();store=common.PixelRows(ROOT/cfg['pixel_run']/'train_pixels.npy')
    with np.load(run/'source_schedule.npz') as z:schedule={k:z[k].copy() for k in z.files}
    with np.load(run/'non_target_assignments.npz') as z:d=z['original_directions'].copy();dp=z['permuted_directions'].copy();idx=z['coordinate_indices'].copy()
    begin=time.monotonic();state.update(status='smoke_running',no_active_GPU_job=False);put(run/'state.json',state)
    # Use exactly the fitter's per-update25x5FP32softmax call,not a substituted batch shape.
    qa=torch.stack([torch.softmax(4*torch.from_numpy(v).cuda(),dim=1) for v in d])
    qb=torch.stack([torch.softmax(4*torch.from_numpy(v).cuda(),dim=1) for v in dp]);expected=qa.gather(2,torch.from_numpy(idx).cuda())
    y=torch.arange(5,device='cuda').repeat_interleave(5);rows=torch.arange(25,device='cuda')
    maximum=float((qb-expected).abs().max());mass=float((qa[:,rows,y]-qb[:,rows,y]).abs().max())
    ent=lambda q:-(q*q.log()).sum(-1)
    entropy=float((ent(qa)-ent(qb)).abs().max());assert maximum<=3e-7 and mass<=3e-7 and entropy<=1e-6
    assert torch.equal(qa.argmax(-1)==y,qb.argmax(-1)==y)
    create(run/'GPU_target_invariants.json',dict(status='passed',rows=25600,sorted_direction_values_bitexact=True,true_class_direction_bitexact=True,
        FP32_probability_permutation_max_error=maximum,FP32_true_class_probability_max_error=mass,FP32_entropy_max_error=entropy,
        probability_error_cap=3e-7,entropy_error_cap=1e-6,teacher_correctness_preserved_exact=True,source_query_labels_used_for_control=True,target_query_labels_used=False))
    del qa,qb,expected;common.clear_cpu();torch.cuda.empty_cache()
    model,params=common.new_model(original,cfg['source']['model_seed'],['object']*5,run/'model_build.log')
    actual=common.encode(model,params,store.rows(list(range(10))))
    with np.load(reg['baseline_features']) as z:np.testing.assert_array_equal(actual,z['train_X'][:10])
    del model,params,actual;common.clear_cpu();torch.cuda.empty_cache()
    checkpoint=common.canonical.checkpoint_smoke(run,original,store.rows([0,1]),None)
    replay=dict(schedule);replay['teacher_directions']=d;folder=run/'arms'/'original_crossed_replay';folder.mkdir()
    weights,r,adapter=fitter.fit(folder,cfg,original,'raw_ce_kd_real',store,replay,smoke=True)
    parent=ROOT/cfg['parent_run'];ref=next(v for v in read(parent/'gpu_smoke.json')['all_three_conditions'] if v['condition']==X)
    for key in ['losses','label_losses','teacher_losses','gradient_norms']:np.testing.assert_array_equal(r[key],ref[key][:2])
    assert r['delta_records']==ref['delta_records'];del weights,adapter;common.clear_cpu();torch.cuda.empty_cache()
    weights,r,adapter=local_fit(run,cfg,original,store,schedule,True)
    assert r['steps']==2 and r['frozen_parameters_exact'] and r['merged_feature_bitexact'];del weights,adapter
    common.clear_cpu();torch.cuda.empty_cache()
    create(run/'gpu_smoke.json',dict(status='passed',original_crossed_two_updates_losses_gradients_deltas_bitexact=True,
        baseline_first10features_bitexact=True,FP32_checkpoint=checkpoint,new_permuted_condition=r,target_invariants=read(run/'GPU_target_invariants.json')))
    state['status']='source_running';put(run/'state.json',state)
    weights,r,_=local_fit(run,cfg,original,store,schedule,False);assert r['successful_optimizer_steps_range']==[1024,1024]
    del weights;store.close();common.clear_cpu();torch.cuda.empty_cache()
    state.update(status='source_complete',source_conditions_completed=[P],GPU_seconds=time.monotonic()-begin,no_active_GPU_job=True);put(run/'state.json',state)


def supervise(run):
    cfg=check(run,full=True)['config'];assert read(run/'state.json')['status']=='registered';b=cfg['budget'];begin=time.monotonic()
    rec=dict(status='running',supervisor_pid=os.getpid(),started_unix=time.time(),GPU_process_seconds_cap=b['GPU_total_seconds'],stages=[],peak_child_RSS_bytes=0,peak_observed_GPU_MiB=0,GPU_monitor_failures=0)
    create(run/'process.json',rec)
    for stage in ['fit','extract']:
        cmd=[sys.executable,str(Path(__file__).resolve()),stage,'--run',str(run)];started=time.monotonic()
        with (run/f'{stage}_stdout.log').open('x') as log:
            child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);rec.update(active_stage=stage,child_pid=child.pid);put(run/'process.json',rec);print(dict(stage=stage,child_pid=child.pid),flush=True);checked=0.
            while child.poll() is None:
                try:
                    status=Path(f'/proc/{child.pid}/status').read_text();rss=int(next(x.split()[1] for x in status.splitlines() if x.startswith('VmRSS:')))*1024
                    rec['peak_child_RSS_bytes']=max(rec['peak_child_RSS_bytes'],rss)
                    if rss>b['host_RSS_GiB']*1024**3:rec['resource_violation']='host_RSS'
                    if time.monotonic()-checked>5:
                        try:
                            output=subprocess.check_output(['nvidia-smi','-i',str(b['GPU_physical_index']),'--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=3)
                            for line in output.splitlines():
                                pid,mb=[v.strip() for v in line.split(',')]
                                if pid==str(child.pid):
                                    rec['peak_observed_GPU_MiB']=max(rec['peak_observed_GPU_MiB'],int(mb))
                                    if int(mb)>b['GPU_process_cap_GiB']*1024:rec['resource_violation']='GPU_process_memory'
                        except (subprocess.SubprocessError,ValueError):rec['GPU_monitor_failures']+=1
                        checked=time.monotonic()
                    if time.monotonic()-begin>=b['GPU_total_seconds']-1:rec['resource_violation']='GPU_process_wall_time'
                    if 'resource_violation' in rec:
                        os.killpg(child.pid,signal.SIGTERM)
                        try:child.wait(timeout=.5)
                        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                except (FileNotFoundError,ProcessLookupError,StopIteration):pass
                time.sleep(.25)
            rec['stages'].append(dict(stage=stage,pid=child.pid,exit_code=child.returncode,seconds=time.monotonic()-started,command=cmd));rec['GPU_process_seconds']=time.monotonic()-begin
            if child.returncode:
                rec.update(status='failed',child_pid=None);put(run/'process.json',rec);state=read(run/'state.json');state.update(status='technical_or_resource_failure',no_active_GPU_job=True);state['failures'].append(rec);put(run/'state.json',state);raise SystemExit(child.returncode)
            put(run/'process.json',rec)
    rec.update(status='completed',child_pid=None,GPU_process_seconds=time.monotonic()-begin);put(run/'process.json',rec)
    env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']='';started=time.monotonic()
    code=subprocess.run([sys.executable,str(ROOT/'scripts/source_non_target_identity_analysis.py'),'--run',str(run)],env=env,timeout=b['CPU_analysis_seconds']).returncode
    rec.update(CPU_analysis_exit_code=code,CPU_analysis_total_seconds=time.monotonic()-started);put(run/'process.json',rec)
    if code:raise SystemExit(code)
    print(dict(status='GPU_and_analysis_completed',GPU_seconds=rec['GPU_process_seconds']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','fit','extract','supervise']);p.add_argument('--run');args=p.parse_args()
    if args.stage=='prepare':prepare()
    else:{'fit':gpu,'extract':binding.extract,'supervise':supervise}[args.stage]((ROOT/args.run).resolve())
