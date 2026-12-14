"""Bounded finite source probability-binding control; baseline files stay intact."""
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
import source_ce_kl_objective_control as control
import source_teacher_binding_fit as fitter

ROOT = control.ROOT
CONFIG = ROOT / 'experiments/configs/source_teacher_binding_control.json'
read, sha, create, put, check = control.read, control.sha, control.create, control.put, control.check


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    begin = time.monotonic(); request = read(CONFIG)
    control.timer(request['budget']['CPU_prepare_seconds'])
    parent = ROOT / request['parent_run']; old = check(parent, full=True)
    assert read(parent/'completed_research_unit_receipt.json')['status'] == 'completed_and_curated'
    ev = ROOT / request['evaluation_run']; ec = read(ev/'completed_research_unit_receipt.json')
    assert ec['status'] == 'completed_and_curated' and not any(ec['live_workers'].values())
    audit = ROOT / request['target_audit']
    ar = read(audit/'result.json')
    assert ar['factor_attachment_max_error'] < 1e-12 and ar['new_fits'] == 0
    cfg = copy.deepcopy(old['config'])
    cfg.update(study=request['study'], parent_run=request['parent_run'],
        evaluation_run=request['evaluation_run'], four_part_card=request['four_part_card'],
        analysis=request['evaluation'])
    cfg['source']['conditions'] = request['conditions']
    cfg['source']['loss'] = '1000*(same hard CE + KL(hybrid teacher probability || same student probability))'
    cfg['budget'].update(request['budget']); cfg['budget']['source_stage_seconds'] = 1800
    cfg['budget']['source_smoke_steps_per_arm'] = 2
    assert cfg['source']['steps'] == 512 and cfg['source']['score_scale'] == 4
    # Validate the exact implemented probability manipulation without a neural forward.
    import torch
    with np.load(parent/'source_schedule.npz') as z:
        directions = z['teacher_directions'][:2].copy(); perms = z['permutations'][:2].copy()
    with np.load(audit/'factor_targets.npz') as z:
        expected = {c:z[c][:2].copy() for c in ['C_shuffled_R_original','C_original_R_shuffled']}
    cpu_errors = {}
    for condition, target_name in zip(request['conditions'], expected):
        value = []
        for i in range(2):
            q = torch.softmax(4*torch.tensor(directions[i], dtype=torch.float64),1)
            value.append(fitter.bind_teacher_probability(q,torch.tensor(perms[i]),condition).numpy())
        err = float(abs(np.array(value)-expected[target_name]).max())
        assert err < 1e-12
        cpu_errors[condition] = err
    run = ROOT/'experiments/runs'/(
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_teacher_binding_control')
    run.mkdir(); (run/'source_code').mkdir()
    for name in ['source_schedule.npz','source_images.json','source_tasks.json']:
        shutil.copy2(parent/name, run/name)
    source_hashes = dict(old['source_hashes'])
    extra_code = [CONFIG, Path(__file__).resolve(), Path(fitter.__file__).resolve(),
                  ROOT/'scripts/source_teacher_binding_analysis.py',
                  ROOT/'scripts/source_new_image_analysis.py']
    for p in extra_code: source_hashes[str(p)] = sha(p)
    for i,p in enumerate(source_hashes): shutil.copy2(p,run/'source_code'/f'{i:02d}_{Path(p).name}')
    inputs = dict(old['input_hashes'])
    extras = [parent/'registration.json',parent/'gpu_smoke.json',parent/'completed_research_unit_receipt.json',
        ev/'registration.json',ev/'tasks.json',ev/'candidate_images.json',ev/'roles.json',
        ev/'analysis.json',ev/'scores.npz',ev/'image_bootstrap_draws.npz',
        ev/'per_unique_query_image_counts.npz',ev/'features_frozen_before_correctness.json',
        ev/'completed_research_unit_receipt.json',audit/'registration.json',audit/'result.json',
        audit/'factor_targets.npz',ROOT/request['literature']]
    for rec in read(ev/'features_frozen_before_correctness.json')['banks'].values():
        p = ev/rec['path']; assert sha(p) == rec['sha256']; extras.append(p)
    candidate = read(ev/'candidate_images.json'); extras.append(Path(candidate['array_path']))
    for p in extras: inputs[str(p)] = sha(p)
    for n,cmd in [('tracked_dirty.diff',['git','diff','--binary']),('git_status.txt',['git','status','--short'])]:
        (run/n).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    (run/'pip_freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    create(run/'registration.json',dict(status='registered_before_hybrid_student_outputs',
        UTC=datetime.now(timezone.utc).isoformat(),config=cfg,request=request,
        source_hashes=source_hashes,input_hashes=inputs,
        manifest_hashes={n:sha(run/n) for n in ['source_schedule.npz','source_images.json','source_tasks.json']},
        original_weights=old['original_weights'],baseline_features=old['baseline_features'],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,
        CPU_prepare_seconds=time.monotonic()-begin,CPU_hybrid_target_max_errors=cpu_errors,
        inherited_LD_LIBRARY_PATH_removed='LD_LIBRARY_PATH' not in os.environ,
        first_prepare_environment_failure='experiments/runtime/source_teacher_binding_prepare_failure_20261024.json',
        source_validation_exposed=True,target_inputs_opened=False,
        new_target_fits=0,new_method_claim=False,goal_complete=False))
    create(run/'state.json',dict(status='registered',source_conditions_completed=[],
        feature_banks_completed=[],failures=[],GPU_seconds=0,no_active_GPU_job=True))
    signal.setitimer(signal.ITIMER_REAL,0)
    print(str(run.relative_to(ROOT)),flush=True)


def setup(run,stage):
    import torch
    cfg = check(run,full=True)['config']; b = cfg['budget']
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(b['GPU_physical_index'])
    torch.set_num_threads(2); torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(b['GPU_memory_GiB']*1024**3/torch.cuda.get_device_properties(0).total_memory)
    free,_ = torch.cuda.mem_get_info(); assert free >= b['minimum_free_GiB']*1024**3
    create(run/f'{stage}_environment.json',dict(command=[sys.executable,*sys.argv],
        python=sys.version,torch=torch.__version__,CUDA=torch.version.cuda,
        GPU=torch.cuda.get_device_name(),GPU_physical_index=b['GPU_physical_index'],
        free_bytes=free,matmul_TF32=False,cudnn_TF32=True))
    (run/f'{stage}_nvidia_smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    return cfg


def replay(run):
    import torch
    cfg = setup(run,'replay'); reg = read(run/'registration.json')
    original = torch.jit.load(reg['original_weights'],map_location='cpu').state_dict()
    store = control.PixelRows(ROOT/cfg['pixel_run']/'train_pixels.npy')
    with np.load(run/'source_schedule.npz') as z: schedule={k:z[k].copy() for k in z.files}
    old = read(ROOT/cfg['parent_run']/'gpu_smoke.json')['all_three_conditions']; records=[]
    for condition in ['ce_kd_real','ce_kd_shuffle']:
        weights,rec,adapter = fitter.fit(run,cfg,original,condition,store,schedule,smoke=True)
        ref = next(v for v in old if v['condition']==condition)
        for key in ['losses','label_losses','teacher_losses','gradient_norms']:
            np.testing.assert_array_equal(rec[key],ref[key])
        assert rec['delta_records'] == ref['delta_records']
        records.append(dict(condition=condition,two_update_losses_gradients_deltas_bitexact=True,
                            canonical_merge_bitexact=rec['merged_feature_bitexact']))
        del weights,rec,adapter; control.clear_cpu(); torch.cuda.empty_cache()
    store.close(); create(run/'original_source_replay.json',dict(status='passed',conditions=records))
    print(dict(stage='replay',status='passed'),flush=True)


def fit(run):
    assert read(run/'original_source_replay.json')['status']=='passed'
    # Inject an isolated source fitter; the imported baseline and parent driver are unchanged.
    control.training = fitter
    control.gpu(run)


def extract(run):
    import torch
    from PIL import Image
    cfg = setup(run,'extract'); ev = ROOT/cfg['evaluation_run']
    assert read(run/'state.json')['status']=='source_complete'
    from data.datamgr import TransformLoader
    transform=TransformLoader(224).get_composed_transform(aug=False)
    candidate=read(ev/'candidate_images.json');raw=np.load(candidate['array_path'],mmap_mode='r')
    store=control.PixelRows(ROOT/cfg['pixel_run']/'train_pixels.npy');records=[]
    for condition in cfg['source']['conditions']:
        record=read(run/f'source_{condition}_record.json')
        for name,h in record['output_hashes'].items(): assert sha(run/name)==h
        weights=torch.load(run/f'source_{condition}_canonical.pt',map_location='cpu',weights_only=True)
        model,params=control.new_model(weights,cfg['source']['model_seed'],['object']*5,run/'extraction_model_build.log')
        actual=control.encode(model,params,store.rows(list(range(10))))
        with np.load(run/f'source_{condition}_features.npz') as z:
            np.testing.assert_array_equal(actual,z['train'][:10])
        path=run/f'features_{condition}.npy'; assert not path.exists()
        out=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(4096,512))
        for lo in range(0,4096,10):
            ids=candidate['array_ids'][lo:lo+10]
            pixels=np.stack([transform(Image.fromarray(raw[i]).convert('RGB')).numpy() for i in ids])
            value=control.encode(model,params,pixels); assert np.isfinite(value).all()
            out[lo:lo+len(ids)]=value
        out.flush(); del out,model,params,weights;control.clear_cpu();torch.cuda.empty_cache()
        records.append(dict(condition=condition,path=path.name,sha256=sha(path),
                            first10_source_features_bitexact=True,images=4096))
    store.close();create(run/'features_frozen_before_correctness.json',dict(
        UTC=datetime.now(timezone.utc).isoformat(),banks=records,
        hybrid_query_outcomes_opened=False,target_inputs_opened=False))
    state=read(run/'state.json');state.update(status='features_complete',no_active_GPU_job=True)
    put(run/'state.json',state);print(dict(stage='extract',status='completed'),flush=True)


def supervise(run):
    cfg=check(run,full=True)['config']; assert read(run/'state.json')['status']=='registered'
    assert not (run/'process.json').exists(); b=cfg['budget']; begin=time.monotonic()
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
    result=subprocess.run([sys.executable,str(ROOT/'scripts/source_teacher_binding_analysis.py'),
        '--run',str(run)],env=env,timeout=b['CPU_analysis_seconds']+10)
    rec['CPU_analysis_exit_code']=result.returncode;put(run/'process.json',rec)
    if result.returncode:sys.exit(result.returncode)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','replay','fit','extract','supervise'])
    p.add_argument('--run');a=p.parse_args()
    if a.stage=='prepare':prepare();return
    run=(ROOT/a.run).resolve()
    {'replay':replay,'fit':fit,'extract':extract,'supervise':supervise}[a.stage](run)


if __name__=='__main__':main()
