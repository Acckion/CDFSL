"""One fixed source binary-target/conditional-weight control; no imported edits."""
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
import compare_adaptation
import source_ce_kl_objective_control as control
import source_binary_weight_fit as fitter
import source_teacher_binding_recovery as binding
ROOT=control.ROOT
CONFIG=ROOT/'experiments/configs/source_binary_weight_control.json'
read,sha,create,put,check=control.read,control.sha,control.create,control.put,control.check


def mathematical_smoke(schedule):
    import torch
    from audit_source_binary_weight import parts
    q=(4*torch.tensor(schedule['teacher_directions'],dtype=torch.float64)).softmax(-1)
    perm=torch.tensor(schedule['permutations'])
    mask=torch.nn.functional.one_hot(torch.arange(5).repeat_interleave(5),5).to(torch.float64)
    a=(q*mask).sum(-1);ap=torch.gather(a,1,perm)
    g=torch.Generator().manual_seed(20261115)
    raw=torch.randn(q.shape,generator=g,dtype=torch.float64,requires_grad=True)
    c=raw-raw.mean(-1,keepdim=True);z=4*c/c.norm(dim=-1,keepdim=True);lp=z.log_softmax(-1)
    direct=parts(lp,q,mask,ap,1-a)[0].mean()
    actual=-(lp*mask).sum(-1).mean()+torch.nn.functional.kl_div(lp,q,reduction='none').sum(-1).mean()+fitter.binary_mass_correction(z,q,perm)
    torch.testing.assert_close(actual,direct,atol=1e-12,rtol=0)
    g1=torch.autograd.grad(actual,raw,retain_graph=True)[0];g2=torch.autograd.grad(direct,raw)[0]
    torch.testing.assert_close(g1,g2,atol=1e-12,rtol=0)
    return dict(allocations=12800,loss_absolute_error=float(abs(actual-direct).detach()),
        normalized_score_gradient_max_error=float(abs(g1-g2).max()),new_model_forward=False)


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    begin=time.monotonic();request=read(CONFIG);control.timer(request['budget']['CPU_prepare_seconds'])
    parent=ROOT/request['parent_run'];old=check(parent,full=True)
    br=ROOT/request['binding_run'];ev=ROOT/request['evaluation_run'];audit=ROOT/request['loss_audit_run']
    completed=read(br/'completed_research_unit_receipt.json')
    assert completed['status']=='completed_and_curated' and not any(completed['no_live_workers'].values())
    assert read(audit/'result.json')['same_unconstrained_probability_optimum_as_mass_shuffled']
    cfg=copy.deepcopy(old['config']);cfg.update(study=request['study'],parent_run=request['parent_run'],
        reference_binding_run=request['binding_run'],evaluation_run=request['evaluation_run'],
        four_part_card=request['four_part_card'],analysis=request['evaluation'])
    cfg['source']['conditions']=[request['condition']];cfg['source']['loss']=request['loss']
    cfg['budget'].update(request['budget']);cfg['budget']['source_smoke_steps_per_arm']=2
    cfg['budget']['source_stage_seconds']=request['budget']['GPU_total_seconds']
    assert cfg['source']['steps']==512
    with np.load(parent/'source_schedule.npz') as z:schedule={k:z[k].copy() for k in z.files}
    smoke=mathematical_smoke(schedule)
    from data.datamgr import TransformLoader
    TransformLoader(224).get_composed_transform(aug=False)
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_binary_weight_control')
    run.mkdir();(run/'source_code').mkdir()
    for name in ['source_schedule.npz','source_images.json','source_tasks.json']:shutil.copy2(parent/name,run/name)
    create(run/'mathematical_smoke.json',smoke)
    sources=dict(old['source_hashes'])
    for p in [CONFIG,Path(__file__).resolve(),Path(fitter.__file__).resolve(),Path(binding.__file__).resolve(),
        ROOT/'scripts/source_teacher_binding_fit_stable.py',ROOT/'scripts/source_binary_weight_analysis.py',
        ROOT/'scripts/audit_source_binary_weight.py']:
        sources[str(p)]=sha(p)
    for i,p in enumerate(sources):shutil.copy2(p,run/'source_code'/f'{i:02d}_{Path(p).name}')
    inputs=dict(old['input_hashes'])
    for p in [parent/'registration.json',parent/'gpu_smoke.json',parent/'completed_research_unit_receipt.json',
        br/'registration.json',br/'gpu_smoke.json',br/'completed_research_unit_receipt.json',br/'analysis.json',
        br/'scores.npz',br/'per_unique_query_image_counts.npz',br/'paired_transition_accounting.json',
        ev/'registration.json',ev/'candidate_images.json',ev/'tasks.json',ev/'scores.npz',ev/'analysis.json',
        ev/'image_bootstrap_draws.npz',audit/'registration.json',audit/'result.json',ROOT/request['literature']]:
        inputs[str(p)]=sha(p)
    candidate=read(ev/'candidate_images.json');inputs[candidate['array_path']]=sha(candidate['array_path'])
    (run/'git_status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=ROOT))
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    (run/'pip_freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    create(run/'registration.json',dict(status='registered_before_new_source_fit',UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg,request=request,source_hashes=sources,input_hashes=inputs,
        manifest_hashes={n:sha(run/n) for n in ['source_schedule.npz','source_images.json','source_tasks.json','mathematical_smoke.json']},
        original_weights=old['original_weights'],baseline_features=old['baseline_features'],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,
        CPU_prepare_seconds=time.monotonic()-begin,inherited_LD_LIBRARY_PATH_removed='LD_LIBRARY_PATH' not in os.environ,
        source_validation_development=True,new_target_fits=0,new_method_claim=False,goal_complete=False))
    create(run/'state.json',dict(status='registered',source_conditions_completed=[],feature_banks_completed=[],
        failures=[],GPU_seconds=0,no_active_GPU_job=True))
    signal.setitimer(signal.ITIMER_REAL,0);print(str(run.relative_to(ROOT)),flush=True)


def setup(run,stage):return binding.setup(run,stage)


def replay(run):
    import torch
    cfg=setup(run,'replay');reg=read(run/'registration.json')
    weights=torch.jit.load(reg['original_weights'],map_location='cpu').state_dict()
    store=control.PixelRows(ROOT/cfg['pixel_run']/'train_pixels.npy')
    with np.load(run/'source_schedule.npz') as z:schedule={k:z[k].copy() for k in z.files}
    originals=read(ROOT/cfg['parent_run']/'gpu_smoke.json')['all_three_conditions']
    bounds=read(ROOT/cfg['reference_binding_run']/'gpu_smoke.json')['all_three_conditions'];rows=[]
    for condition,refs in [('ce_kd_real',originals),('ce_kd_mass_shuffled',bounds)]:
        merged,rec,adapter=fitter.fit(run,cfg,weights,condition,store,schedule,smoke=True)
        ref=next(x for x in refs if x['condition']==condition)
        for k in ['losses','label_losses','teacher_losses','gradient_norms']:np.testing.assert_array_equal(rec[k],ref[k])
        assert rec['delta_records']==ref['delta_records']
        rows.append(dict(condition=condition,two_update_losses_gradients_deltas_bitexact=True))
        del merged,rec,adapter;control.clear_cpu();torch.cuda.empty_cache()
    store.close();create(run/'original_source_replay.json',dict(status='passed',rows=rows))
    print(dict(stage='replay',status='passed'),flush=True)


def fit(run):
    assert read(run/'original_source_replay.json')['status']=='passed'
    control.training=fitter;control.gpu(run)


def extract(run):binding.extract(run)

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
    result=subprocess.run([sys.executable,str(ROOT/'scripts/source_binary_weight_analysis.py'),
        '--run',str(run)],env=env,timeout=b['CPU_analysis_seconds']+10)
    rec['CPU_analysis_exit_code']=result.returncode;put(run/'process.json',rec)
    if result.returncode:sys.exit(result.returncode)



def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','replay','fit','extract','supervise']);p.add_argument('--run');a=p.parse_args()
    if a.stage=='prepare':prepare();return
    run=(ROOT/a.run).resolve();{'replay':replay,'fit':fit,'extract':extract,'supervise':supervise}[a.stage](run)


if __name__=='__main__':main()
