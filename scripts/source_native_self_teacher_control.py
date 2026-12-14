"""Matched original-CLIP self-teacher control; no new network or target-domain fit.

GPU execution and resource supervision reuse the previous source runner below,
with an additional exact CE-label smoke replay. The actual source fitter is unchanged.
"""
import argparse
import json
from datetime import datetime,timezone
import copy
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
import source_ce_kl_objective_control as control

ROOT=control.ROOT
CONFIG=ROOT/'experiments/configs/source_native_self_teacher_control.json'
read,sha,put,create,check=control.read,control.sha,control.put,control.create,control.check
training,canonical,core=control.training,control.canonical,control.core
PixelRows,clear_cpu,new_model,encode=control.PixelRows,control.clear_cpu,control.new_model,control.encode
unit=control.unit

def gpu(run):
    import torch
    cfg=check(run,full=True)['config'];state=read(run/'state.json');assert state['status']=='registered'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(cfg['budget']['GPU_physical_index'])
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(cfg['budget']['GPU_memory_GiB']*1024**3/torch.cuda.get_device_properties(0).total_memory)
    free,_=torch.cuda.mem_get_info();assert free>=cfg['budget']['minimum_free_GiB']*1024**3
    create(run/'environment.json',dict(command=[sys.executable,*sys.argv],python=sys.version,torch=torch.__version__,CUDA=torch.version.cuda,
        GPU=torch.cuda.get_device_name(),visible=os.environ['CUDA_VISIBLE_DEVICES'],initial_free_bytes=free,source_FP32=True,matmul_tf32=False,cudnn_tf32=True))
    (run/'gpu_pip_freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    (run/'nvidia_smi_start.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    reg=read(run/'registration.json');original=torch.jit.load(reg['original_weights'],map_location='cpu').state_dict()
    store=PixelRows(ROOT/cfg['pixel_run']/'train_pixels.npy')
    with np.load(run/'source_schedule.npz') as z:schedule={k:z[k].copy() for k in z.files}
    started=time.monotonic();state.update(status='source_smoke_running',no_active_GPU_job=False);put(run/'state.json',state)
    model,params=new_model(original,cfg['source']['model_seed'],['object']*5,run/'model_build.log')
    f=encode(model,params,store.rows(list(range(10))))
    with np.load(reg['baseline_features']) as z:np.testing.assert_array_equal(f,z['train_X'][:10])
    del model,params,f;clear_cpu();torch.cuda.empty_cache()
    cp=canonical.checkpoint_smoke(run,original,store.rows([0,1]),None)
    parent=ROOT/read(run/'self_control_registration.json')['parent_run']
    previous=next(r for r in read(parent/'gpu_smoke.json')['all_three_conditions'] if r['condition']=='ce_labels')
    ww,rr,aa=training.fit(run,cfg,original,'ce_labels',store,schedule,smoke=True)
    np.testing.assert_array_equal(rr['losses'],previous['losses'])
    np.testing.assert_array_equal(rr['label_losses'],previous['label_losses'])
    assert rr['delta_records']==previous['delta_records']
    create(run/'baseline_CE_smoke_replay.json',dict(status='passed_bitexact_two_update_baseline_losses_and_delta_norms',
        source_precision='FP32',unused_teacher_targets_replaced_but_label_only_updates_identical=True,
        canonical_merge_bitexact=rr['merged_feature_bitexact']))
    del ww,aa;clear_cpu();torch.cuda.empty_cache()
    smokes=[]
    for c in cfg['source']['conditions']:
        weights,rec,adapter=training.fit(run,cfg,original,c,store,schedule,smoke=True)
        assert len(rec['losses'])==2 and rec['merged_feature_bitexact'] and rec['frozen_parameters_exact']
        expected=np.array(rec['label_losses'])+(0 if c=='ce_labels' else np.array(rec['teacher_losses']))
        np.testing.assert_allclose(rec['losses'],expected,atol=1e-7,rtol=1e-6)
        smokes.append(rec);del weights,adapter;clear_cpu();torch.cuda.empty_cache()
    create(run/'gpu_smoke.json',dict(status='passed',baseline_first10features_bitexact=True,FP32_checkpoint=cp,
        all_conditions=smokes,target_images_passed=False,target_query_labels_passed=False,seconds=time.monotonic()-started))
    state['status']='source_running';put(run/'state.json',state)
    for c in cfg['source']['conditions']:
        weights,rec,_=training.fit(run,cfg,original,c,store,schedule)
        assert rec['steps']==512 and rec['successful_optimizer_steps_range']==[512,512]
        del weights;clear_cpu();torch.cuda.empty_cache()
        state['source_conditions_completed'].append(c);state['GPU_seconds']=time.monotonic()-started;put(run/'state.json',state)
    store.close();state.update(status='source_complete',GPU_seconds=time.monotonic()-started,no_active_GPU_job=True);put(run/'state.json',state)
    print(dict(status='source_complete',conditions=state['source_conditions_completed'],seconds=state['GPU_seconds']),flush=True)

def supervise(run):
    cfg=check(run)['config'];assert not (run/'process.json').exists()
    started=time.monotonic();cap=cfg['budget']['GPU_total_seconds']
    cmd=[sys.executable,str(Path(__file__).resolve()),'gpu','--run',str(run)]
    with (run/'gpu_stdout.log').open('x') as log:
        child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        receipt=dict(status='running',supervisor_pid=os.getpid(),child_pid=child.pid,command=cmd,started_unix=time.time(),
            GPU_process_seconds_cap=cap,peak_child_RSS_bytes=0,peak_observed_GPU_MiB=0,GPU_memory_monitor_failures=0)
        create(run/'process.json',receipt);print(dict(child_pid=child.pid,source_cap_seconds=cap),flush=True)
        lastcheck=0.
        while child.poll() is None:
            try:
                status=Path(f'/proc/{child.pid}/status').read_text();rss=int(next(x.split()[1] for x in status.splitlines() if x.startswith('VmRSS:')))*1024
                receipt['peak_child_RSS_bytes']=max(receipt['peak_child_RSS_bytes'],rss)
                if rss>cfg['budget']['host_RSS_GiB']*1024**3:receipt['resource_violation']='host_RSS'
                if time.monotonic()-lastcheck>5:
                    try:
                        mem=subprocess.check_output(['nvidia-smi','-i',str(cfg['budget']['GPU_physical_index']),
                            '--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=3)
                        for line in mem.splitlines():
                            pid,mb=[x.strip() for x in line.split(',')]
                            if pid==str(child.pid):
                                receipt['peak_observed_GPU_MiB']=max(receipt['peak_observed_GPU_MiB'],int(mb))
                                if int(mb)>cfg['budget']['GPU_process_cap_GiB']*1024:receipt['resource_violation']='GPU_process_memory'
                    except (subprocess.SubprocessError,ValueError):receipt['GPU_memory_monitor_failures']+=1
                    lastcheck=time.monotonic()
                if time.monotonic()-started>=cap-1:receipt['resource_violation']='GPU_process_wall_time'
                if 'resource_violation' in receipt:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=.5)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            except (FileNotFoundError,StopIteration,ProcessLookupError):pass
            time.sleep(.25)
        receipt.update(status='completed' if child.returncode==0 else 'failed',exit_code=child.returncode,wall_seconds=time.monotonic()-started)
        put(run/'process.json',receipt);state=read(run/'state.json');state.update(GPU_seconds=receipt['wall_seconds'],no_active_GPU_job=True)
        if child.returncode:state.update(status='source_failed');state['failures'].append(receipt)
        put(run/'state.json',state);print(receipt,flush=True)
        if child.returncode:sys.exit(1)
    env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']=''
    analysis=subprocess.run([sys.executable,str(Path(__file__).resolve()),'analyze','--run',str(run)],env=env,timeout=cfg['budget']['CPU_analysis_seconds']+15)
    receipt['CPU_analysis_exit_code']=analysis.returncode;put(run/'process.json',receipt)
    if analysis.returncode:sys.exit(analysis.returncode)


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();request=read(CONFIG);control.timer(request['CPU_prepare_seconds'])
    parent=ROOT/request['parent_run'];old=control.check(parent,full=True)
    receipt=read(parent/'completed_research_unit_receipt.json')
    assert receipt['status']=='completed_and_curated' and receipt['source_fits']==3 and receipt['no_live_workers']
    proc=read(parent/'process.json')
    assert not any(Path('/proc',str(pid)).exists() for pid in [proc['child_pid'],proc['supervisor_pid']])
    cfg=copy.deepcopy(old['config']);cfg['study']=request['study'];cfg['parent_run']=request['parent_run']
    cfg['four_part_card']=request['four_part_card'];cfg['source']['conditions']=[request['source_condition']]
    cfg['source']['teacher']='Original frozen CLIP native feature-bank full5shot task probabilities;not ce_labels trained features. No newexternalmodel information.'
    cfg['analysis']=request['analysis'];cfg['budget'].update(GPU_total_seconds=900,source_stage_seconds=900,source_fits=1,
        CPU_prepare_seconds=request['CPU_prepare_seconds'],CPU_analysis_seconds=request['CPU_analysis_seconds'],boundary=request['budget_boundary'])
    assert cfg['source']['steps']==request['source_steps']==512
    with np.load(parent/'source_schedule.npz') as z:schedule={k:z[k].copy() for k in z.files}
    with np.load(old['baseline_features']) as z:original_features=z['train_X'].copy()
    from audit_source_task_direction_kd import primal
    targets=[];maxerr=0.
    for ids in schedule['indices']:
        feature=original_features[ids]
        score=core.task_numpy(feature);independent=primal(feature)
        np.testing.assert_allclose(score,independent,atol=1e-9,rtol=0)
        np.testing.assert_array_equal(score.argmax(1),independent.argmax(1))
        maxerr=max(maxerr,float(np.max(abs(score-independent))))
        targets.append(unit(score).astype(np.float32))
    schedule['teacher_directions']=np.array(targets)
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_native_self_teacher_control')
    run.mkdir();(run/'source_code').mkdir()
    np.savez_compressed(run/'source_schedule.npz',**schedule)
    with np.load(parent/'source_schedule.npz') as z:
        for k in z.files:
            if k!='teacher_directions':np.testing.assert_array_equal(z[k],schedule[k])
    for name in ['source_images.json','source_tasks.json']:shutil.copy2(parent/name,run/name)
    create(run/'math_smoke.json',control.objective_smoke())
    create(run/'self_control_registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),request=request,
        parent_run=request['parent_run'],independent_self_teacher_head_solutions=512,
        maximum_primal_dual_error=maxerr,baseline_feature_file=old['baseline_features'],
        baseline_feature_sha256=sha(old['baseline_features']),
        same_indices_permutations_classes=True,source_teacher_targets_changed_only=True,
        new_teacher_neural_training=0,new_teacher_forwards=0,new_target_fits=0))
    source_hashes=dict(old['source_hashes'])
    for p in [CONFIG,Path(__file__).resolve()]:source_hashes[str(p)]=sha(p)
    for i,p in enumerate(source_hashes):shutil.copy2(p,run/'source_code'/f'{i:02d}_{Path(p).name}')
    inputs=dict(old['input_hashes'])
    for p in [parent/'registration.json',parent/'completed_research_unit_receipt.json',parent/'analysis.json',
              parent/'source_scores.npz',parent/'gpu_smoke.json',ROOT/request['evidence']]:inputs[str(p)]=sha(p)
    for name,cmd in [('git_status.txt',['git','status','--short']),('tracked_dirty.diff',['git','diff','--binary'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    create(run/'registration.json',dict(status='registered_before_self_student_outputs',UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg,source_hashes=source_hashes,input_hashes=inputs,
        manifest_hashes={name:sha(run/name) for name in ['source_schedule.npz','source_images.json','source_tasks.json','math_smoke.json','self_control_registration.json']},
        original_weights=old['original_weights'],baseline_features=old['baseline_features'],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),command=[sys.executable,*sys.argv],
        python=sys.version,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-start,
        new_target_fits=0,new_method_claim=False,independent_confirmation=False,goal_complete=False))
    create(run/'state.json',dict(status='registered',source_conditions_completed=[],target_fits_completed=0,
        failures=[],GPU_seconds=0,no_active_GPU_job=True))
    signal.setitimer(signal.ITIMER_REAL,0)
    print(str(run.relative_to(ROOT)),flush=True)


def analyze(run):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    started=time.monotonic();cfg=check(run,full=True)['config'];control.timer(cfg['budget']['CPU_analysis_seconds'])
    assert read(run/'process.json')['status']=='completed' and read(run/'state.json')['status']=='source_complete'
    parent=ROOT/read(run/'self_control_registration.json')['parent_run'];previous=read(parent/'analysis.json')
    rows_by_id={r['task_id']:r for r in previous['rows']};tasks=read(run/'source_tasks.json')
    name='ce_kd_self';record=read(run/f'source_{name}_record.json')
    assert record['successful_optimizer_steps_range']==[512,512] and record['frozen_parameters_exact'] and record['merged_feature_bitexact']
    for p,h in record['output_hashes'].items():assert sha(run/p)==h,p
    with np.load(run/f'source_{name}_features.npz') as z:features={sp:z[sp].copy() for sp in ['train','validation']}
    with np.load(parent/'source_scores.npz') as z:scores={k:z[k].copy() for k in z.files}
    from audit_source_task_direction_kd import primal
    audits=0;maxerr=0.
    for task in tasks:
        feature=features[task['split']][task['assignments']['rows']]
        score=core.task_numpy(feature);independent=primal(feature);audits+=1
        np.testing.assert_allclose(score,independent,atol=1e-9,rtol=0)
        np.testing.assert_array_equal(score.argmax(1),independent.argmax(1))
        maxerr=max(maxerr,float(np.max(abs(score-independent))));scores[task['task_id']+'__'+name]=score
    assert audits==224
    np.savez_compressed(run/'source_scores.npz',**scores)
    create(run/'scores_frozen_before_correctness_join.json',dict(source_score_arrays=len(scores),sha256=sha(run/'source_scores.npz'),
        new_self_validation_outcomes_opened=False,target_outcomes_opened=False))
    names=list(previous['summary']['validation']['correct'])+[name];truth=np.repeat(np.arange(5),5);rows=[];oldchecks=0
    for task in tasks:
        tid=task['task_id'];z={m:scores[tid+'__'+m] for m in names};u={m:unit(s) for m,s in z.items()}
        good={m:s.argmax(1)==truth for m,s in z.items()};B,L,T=[good[m] for m in ['baseline','ce_labels','Qwen']]
        counts={m:int(g.sum()) for m,g in good.items()};mse={m:float(np.mean((s-u['Qwen'])**2)) for m,s in u.items()}
        for m in previous['summary']['validation']['correct']:
            assert counts[m]==rows_by_id[tid]['counts'][m]
            assert abs(mse[m]-rows_by_id[tid]['teacher_direction_MSE'][m])<1e-13;oldchecks+=1
        cells={}
        for b in [0,1]:
            for l in [0,1]:
                for t in [0,1]:
                    mask=(B==b)&(L==l)&(T==t)
                    cells[f'B{b}_L{l}_T{t}']=dict(n=int(mask.sum()),correct={m:int((mask&g).sum()) for m,g in good.items()})
        pairs={}
        for left,right in [('ce_kd_real','ce_kd_self'),('ce_kd_self','ce_labels')]:
            a,b=good[left],good[right]
            pairs[left+'_minus_'+right]=dict(wins=int((a&~b).sum()),losses=int((~a&b).sum()),
                rescued_native_errors_difference=int((a&~B).sum()-(b&~B).sum()),
                damaged_native_successes_difference=int((~a&B).sum()-(~b&B).sum()))
        rows.append(dict(task_id=tid,split=task['split'],focal_class=task['focal_class'],counts=counts,
            teacher_direction_MSE=mse,native_direction_MSE={m:float(np.mean((s-u['baseline'])**2)) for m,s in u.items()},cells=cells,pairs=pairs,
            corrects_baseline={m:int((g&~B).sum()) for m,g in good.items()},breaks_baseline={m:int((~g&B).sum()) for m,g in good.items()}))
    assert oldchecks==2240
    summary={};rng=np.random.default_rng(20261105)
    for sp in ['train','validation']:
        rr=[r for r in rows if r['split']==sp];focal=sorted({r['focal_class'] for r in rr})
        blocks=np.array([[np.mean([r['counts'][m]/25 for r in rr if r['focal_class']==c]) for m in names] for c in focal])
        draws=rng.integers(len(focal),size=(4000,len(focal)));samples=100*blocks[draws].mean(1);primary={}
        for left,right in [('ce_kd_real','ce_kd_self'),('ce_kd_self','ce_labels')]:
            i,j=names.index(left),names.index(right);delta=samples[:,i]-samples[:,j]
            scalar=np.array([100*np.mean([blocks[k,i]-blocks[k,j] for k in draw]) for draw in draws])
            np.testing.assert_allclose(delta,scalar,atol=1e-12,rtol=0)
            primary[left+'_minus_'+right]=dict(mean_pp=float(100*(blocks[:,i]-blocks[:,j]).mean()),
                descriptive_97_5CI_pp=np.quantile(delta,[.0125,.9875]).tolist())
        counts={m:sum(r['counts'][m] for r in rr) for m in names}
        cells={key:dict(n=sum(r['cells'][key]['n'] for r in rr),correct={m:sum(r['cells'][key]['correct'][m] for r in rr) for m in names}) for key in rr[0]['cells']}
        pairs={key:{k:sum(r['pairs'][key][k] for r in rr) for k in rr[0]['pairs'][key]} for key in rr[0]['pairs']}
        for v in pairs.values():assert v['wins']-v['losses']==v['rescued_native_errors_difference']-v['damaged_native_successes_difference']
        summary[sp]=dict(tasks=len(rr),query_allocations=25*len(rr),correct=counts,
            accuracy_percent={m:100*c/(25*len(rr)) for m,c in counts.items()},
            descriptive_accuracy95CI_percent={m:np.quantile(samples[:,i],[.025,.975]).tolist() for i,m in enumerate(names)},
            teacher_direction_MSE={m:float(np.mean([r['teacher_direction_MSE'][m] for r in rr])) for m in names},
            native_direction_MSE={m:float(np.mean([r['native_direction_MSE'][m] for r in rr])) for m in names},
            corrects_baseline={m:sum(r['corrects_baseline'][m] for r in rr) for m in names},breaks_baseline={m:sum(r['breaks_baseline'][m] for r in rr) for m in names},
            cells=cells,pairs=pairs,primary=primary)
    output=dict(status='completed_self_teacher_fit_and_fixed_source_audits',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)),summary=summary,rows=rows,independent_primal_solutions=audits,max_primal_dual_error=maxerr,
        old_count_MSE_replays=oldchecks,both_primary_intervals_scalar_replayed=True,
        CPU_seconds=time.monotonic()-started,new_target_fits=0,new_teacher_forwards=0,
        source_validation_exposed=True,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    create(run/'analysis.json',output)
    create(ROOT/'experiments/results/source_native_self_teacher_control_20261024.json',{k:v for k,v in output.items() if k!='rows'})
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(status=output['status'],validation_correct=summary['validation']['correct'],
        validation_primary=summary['validation']['primary'],validation_pairs=summary['validation']['pairs']),ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','gpu','supervise','analyze']);p.add_argument('--run');args=p.parse_args()
    if args.stage=='prepare':prepare();return
    run=(ROOT/args.run).resolve()
    if args.stage=='supervise':supervise(run);return
    if args.stage=='analyze':analyze(run);return
    try:gpu(run)
    except BaseException as e:
        state=read(run/'state.json');state['failures'].append(dict(type=type(e).__name__,message=str(e),UTC=datetime.now(timezone.utc).isoformat()))
        state.update(status='source_failed',no_active_GPU_job=True);put(run/'state.json',state);raise

if __name__=='__main__':main()
