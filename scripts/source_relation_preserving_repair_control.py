"""Bounded matched-confidence repair control; no imported-baseline changes."""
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
import compare_adaptation  # Establish imported baseline paths before TransformLoader.
import source_ce_kl_objective_control as control
import source_relation_preserving_repair_fit as fitter
import source_teacher_binding_recovery as binding

ROOT = control.ROOT
CONFIG = ROOT/'experiments/configs/source_relation_preserving_repair_control.json'
read, sha, create, put, check = control.read, control.sha, control.create, control.put, control.check


def mathematical_smoke(schedule, audit):
    import torch
    from torch.nn.functional import one_hot
    torch.set_num_threads(2)
    with np.load(audit/'conditional_control_targets.npz') as z:
        expected = z['corrected_mass_original_relations'].copy()
    y = torch.arange(5).repeat_interleave(5); rows = torch.arange(25)
    mask = one_hot(y, 5).bool()
    errors = dict(FP32_vs_FP64=0., simplex=0., conditional=0.)
    changed = 0
    for i in range(512):
        q = (4*torch.tensor(schedule['teacher_directions'][i])).softmax(1)
        out = fitter.relation_preserving_repair(q)
        ps = fitter.probability_shift(q); p = torch.tensor(schedule['permutations'][i])
        torch.testing.assert_close(out[rows,y], ps[rows,y], atol=0, rtol=0)
        wrong = q.argmax(1) != y; changed += int(wrong.sum())
        torch.testing.assert_close(out[~wrong], q[~wrong], atol=0, rtol=0)
        torch.testing.assert_close(out[p], fitter.relation_preserving_repair(q[p]), atol=0, rtol=0)
        r = q.masked_select(~mask).reshape(25,4); r = r/r.sum(1,keepdim=True)
        rr = out.masked_select(~mask).reshape(25,4); rr = rr/rr.sum(1,keepdim=True)
        errors['conditional'] = max(errors['conditional'], float(abs(r-rr).max()))
        errors['simplex'] = max(errors['simplex'], float(abs(out.sum(1)-1).max()))
        errors['FP32_vs_FP64'] = max(errors['FP32_vs_FP64'], float(abs(out.numpy()-expected[i]).max()))
        assert bool((out > 0).all()) and torch.equal(out.argmax(1), y)
    assert changed == 382 and max(errors.values()) < 1e-6
    return dict(status='passed', allocations=12800, changed_rows=changed,
        errors=errors, corrected_true_class_mass_bitexact=True,
        natural_conditional_weight_bitexact=True, correct_rows_bitexact=True,
        same_class_repair_permutation_commutes_bitexact=True,
        target_renormalization_after_edit=False, first_two_steps_changed_rows=int(sum(
            np.count_nonzero(d.argmax(1)!=y.numpy()) for d in schedule['teacher_directions'][:2])))


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    started = time.monotonic(); control.timer(180); request = read(CONFIG)
    parent = ROOT/request['parent_run']; old = check(parent, full=True)
    assert read(parent/'completed_research_unit_receipt.json')['status'] == 'completed_and_curated'
    audit_record = read(ROOT/request['mathematical_audit']); audit = ROOT/audit_record['run']
    assert audit_record['modified_rows'] == 382 and audit_record['true_class_mass_bitexact']
    cfg = copy.deepcopy(old['config']); ev = ROOT/cfg['evaluation_run']
    cfg.update(study=request['study'], parent_run=request['parent_run'],
        seen_comparison_run=request['parent_run'], four_part_card=request['four_part_card'],
        analysis=request['evaluation'])
    for k in ['steps','lr','weight_decay','model_seed','dropout_seed']:
        assert cfg['source'][k] == request['source'][k], k
    assert cfg['source']['score_scale'] == 4
    assert cfg['source']['schedule_seed'] == request['source']['schedule_seed']
    assert cfg['source']['derangement_seed'] == request['source']['donor_seed']
    cfg['source']['conditions'] = request['arms']['new_if_implemented']
    cfg['source']['loss'] = 'Same 1000*(CE+KL), matched PS corrected probability and original conditional relations.'
    b = request['budget_if_launched']
    cfg['budget'].update(GPU_physical_index=b['single_GPU_physical_index'], GPU_count=1,
        GPU_total_seconds=b['total_GPU_process_seconds'], GPU_memory_GiB=b['GPU_allocator_GiB'],
        GPU_process_cap_GiB=b['GPU_process_GiB'], minimum_free_GiB=3.125,
        host_RSS_GiB=b['host_RSS_GiB'], CPU_threads=b['CPU_threads'], CPU_prepare_seconds=180,
        CPU_analysis_seconds=b['CPU_analysis_seconds'], source_fits=2, target_fits=0,
        source_smoke_steps_per_arm=2, source_stage_seconds=b['total_GPU_process_seconds'])
    assert sha(parent/'source_schedule.npz') == request['source']['source_schedule_sha256']
    with np.load(parent/'source_schedule.npz') as z: schedule={k:z[k].copy() for k in z.files}
    smoke = mathematical_smoke(schedule, audit)
    assert smoke['first_two_steps_changed_rows'] > 0
    from data.datamgr import TransformLoader
    TransformLoader(224).get_composed_transform(aug=False)
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_relation_preserving_repair_control')
    run.mkdir(); (run/'source_code').mkdir()
    for n in ['source_schedule.npz','source_images.json','source_tasks.json']: shutil.copy2(parent/n,run/n)
    create(run/'mathematical_smoke.json',smoke)
    sources = dict(old['source_hashes'])
    for p in [CONFIG, Path(__file__).resolve(), Path(fitter.__file__).resolve(), Path(binding.__file__).resolve(),
        ROOT/'scripts/source_relation_preserving_repair_analysis.py', ROOT/'scripts/curate_source_relation_preserving_repair.py',
        ROOT/'scripts/curate_source_probability_shift.py']:
        sources[str(p)] = sha(p)
    for i,p in enumerate(sources): shutil.copy2(p,run/'source_code'/f'{i:02d}_{Path(p).name}')
    inputs = dict(old['input_hashes'])
    paths = [parent/n for n in ['registration.json','gpu_smoke.json','completed_research_unit_receipt.json',
        'analysis.json','scores.npz','per_unique_query_image_counts.npz','seen_comparison_scores.npz']]
    for c in old['config']['source']['conditions']:
        paths += [parent/f'source_{c}_record.json',parent/f'source_{c}_features.npz']
    paths += [audit/n for n in ['registration.json','result.json','conditional_control_targets.npz']]
    paths += [ROOT/request[k] for k in ['mathematical_audit','literature','evidence']]
    for p in paths: inputs[str(p)] = sha(p)
    for name,cmd in [('git_status.txt',['git','status','--short']),('tracked_dirty.diff',['git','diff','--binary']),
        ('pip_freeze.txt',[sys.executable,'-m','pip','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    create(run/'registration.json',dict(status='registered_before_new_source_fit',UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg,request=request,source_hashes=sources,input_hashes=inputs,
        manifest_hashes={n:sha(run/n) for n in ['source_schedule.npz','source_images.json','source_tasks.json','mathematical_smoke.json']},
        original_weights=old['original_weights'],baseline_features=old['baseline_features'],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-started,
        inherited_LD_LIBRARY_PATH_removed='LD_LIBRARY_PATH' not in os.environ,
        actual_training_scope='Source visual LoRA only; CoOp/text frozen, SDR off. Not final target joint baseline.',
        source_query_class_labels_used_for_target_repair=True,source_query_class_labels_used_for_control_permutation=True,
        source_validation_development=True,new_target_fits=0,new_method_claim=False,goal_complete=False))
    create(run/'state.json',dict(status='registered',source_conditions_completed=[],feature_banks_completed=[],
        failures=[],GPU_seconds=0,no_active_GPU_job=True))
    signal.setitimer(signal.ITIMER_REAL,0); print(str(run.relative_to(ROOT)),flush=True)


def replay(run):
    import torch
    cfg = binding.setup(run,'replay'); reg = read(run/'registration.json')
    original = torch.jit.load(reg['original_weights'],map_location='cpu').state_dict()
    store = control.PixelRows(ROOT/cfg['pixel_run']/'train_pixels.npy')
    with np.load(run/'source_schedule.npz') as z: schedule={k:z[k].copy() for k in z.files}
    refs = read(ROOT/cfg['parent_run']/'gpu_smoke.json')['all_three_conditions']; rows=[]
    for c in ['ce_kd_probability_shift','ce_kd_probability_shift_shuffle']:
        weights,rec,adapter=fitter.fit(run,cfg,original,c,store,schedule,smoke=True)
        ref=next(v for v in refs if v['condition']==c)
        for k in ['losses','label_losses','teacher_losses','gradient_norms']: np.testing.assert_array_equal(rec[k],ref[k])
        assert rec['delta_records']==ref['delta_records']
        rows.append(dict(condition=c,two_update_losses_gradients_deltas_bitexact=True))
        del weights,rec,adapter; control.clear_cpu(); torch.cuda.empty_cache()
    store.close(); create(run/'original_source_replay.json',dict(status='passed',rows=rows))
    print(dict(stage='replay',status='passed'),flush=True)


def fit(run):
    assert read(run/'original_source_replay.json')['status']=='passed'
    control.training=fitter; control.gpu(run)


def extract(run): binding.extract(run)


def supervise(run):
    cfg=check(run,full=True)['config'];assert read(run/'state.json')['status']=='registered'
    assert not (run/'process.json').exists();b=cfg['budget'];begin=time.monotonic()
    rec=dict(status='running',supervisor_pid=os.getpid(),started_unix=time.time(),
        GPU_process_seconds_cap=b['GPU_total_seconds'],stages=[],peak_child_RSS_bytes=0,
        peak_observed_GPU_MiB=0,GPU_monitor_failures=0)
    create(run/'process.json',rec)
    for stage in ['replay','fit','extract']:
        cmd=[sys.executable,str(Path(__file__).resolve()),stage,'--run',str(run)]
        stage_begin=time.monotonic()
        with (run/f'{stage}_stdout.log').open('x') as log:
            child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            rec.update(active_stage=stage,child_pid=child.pid);put(run/'process.json',rec)
            print(dict(stage=stage,child_pid=child.pid,total_cap_seconds=b['GPU_total_seconds']),flush=True)
            last=0.
            while child.poll() is None:
                try:
                    s=Path(f'/proc/{child.pid}/status').read_text()
                    rss=int(next(v.split()[1] for v in s.splitlines() if v.startswith('VmRSS:')))*1024
                    rec['peak_child_RSS_bytes']=max(rec['peak_child_RSS_bytes'],rss)
                    if rss>b['host_RSS_GiB']*1024**3:rec['resource_violation']='host_RSS'
                    if time.monotonic()-last>5:
                        try:
                            out=subprocess.check_output(['nvidia-smi','-i',str(b['GPU_physical_index']),
                                '--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=3)
                            for line in out.splitlines():
                                pid,mb=[v.strip() for v in line.split(',')]
                                if pid==str(child.pid):
                                    rec['peak_observed_GPU_MiB']=max(rec['peak_observed_GPU_MiB'],int(mb))
                                    if int(mb)>b['GPU_process_cap_GiB']*1024:rec['resource_violation']='GPU_process_memory'
                        except (subprocess.SubprocessError,ValueError):rec['GPU_monitor_failures']+=1
                        last=time.monotonic()
                    if time.monotonic()-begin>=b['GPU_total_seconds']-1:rec['resource_violation']='GPU_process_wall_time'
                    if 'resource_violation' in rec:
                        os.killpg(child.pid,signal.SIGTERM)
                        try:child.wait(timeout=.5)
                        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                except (FileNotFoundError,ProcessLookupError,StopIteration):pass
                time.sleep(.25)
            rec['stages'].append(dict(stage=stage,pid=child.pid,exit_code=child.returncode,
                seconds=time.monotonic()-stage_begin,command=cmd))
            rec['GPU_process_seconds']=time.monotonic()-begin
            if child.returncode:
                rec.update(status='failed',child_pid=None);put(run/'process.json',rec)
                state=read(run/'state.json');state.update(status='technical_failure',no_active_GPU_job=True)
                state['failures'].append(rec);put(run/'state.json',state)
                print(rec,flush=True);sys.exit(1)
            put(run/'process.json',rec)
    rec.update(status='completed',child_pid=None,GPU_process_seconds=time.monotonic()-begin)
    put(run/'process.json',rec);print(dict(status='GPU_completed',seconds=rec['GPU_process_seconds']),flush=True)
    env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']=''
    result=subprocess.run([sys.executable,str(ROOT/'scripts/source_relation_preserving_repair_analysis.py'),
        '--run',str(run)],env=env,timeout=b['CPU_analysis_seconds']+10)
    rec['CPU_analysis_exit_code']=result.returncode;put(run/'process.json',rec)
    if result.returncode:sys.exit(result.returncode)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','replay','fit','extract','supervise']);p.add_argument('--run')
    a=p.parse_args()
    if a.stage=='prepare': prepare();return
    run=(ROOT/a.run).resolve()
    {'replay':replay,'fit':fit,'extract':extract,'supervise':supervise}[a.stage](run)


if __name__=='__main__': main()
