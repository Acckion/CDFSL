"""One bounded common-parameterization source factorial; no baseline-file edits."""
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
import compare_adaptation
import source_ce_kl_objective_control as control
import source_raw_score_repair_fit as fitter
import source_teacher_binding_recovery as binding

ROOT=control.ROOT
CONFIG=ROOT/'experiments/configs/source_raw_score_repair_control.json'
read,sha,create,put,check=control.read,control.sha,control.create,control.put,control.check


def math_smoke(schedule,audit):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(2)
    with np.load(audit/'conditional_control_targets.npz') as z:
        expected={n:z[n].copy() for n in ['original','PS','corrected_mass_original_relations']}
    y=torch.arange(5).repeat_interleave(5)
    onehot=F.one_hot(y,5).double();maximum=0.;changed=0
    for step in range(512):
        q=(4*torch.tensor(schedule['teacher_directions'][step])).softmax(1)
        changed+=int((q.argmax(1)!=y).sum())
        perm=torch.tensor(schedule['permutations'][step])
        target={'original':q,'PS':fitter.probability_shift(q),
            'corrected_mass_original_relations':fitter.relation_preserving_repair(q)}
        torch.testing.assert_close(target['PS'][torch.arange(25),y],target['corrected_mass_original_relations'][torch.arange(25),y],atol=0,rtol=0)
        for name,value in target.items(): maximum=max(maximum,float(abs(value.numpy()-expected[name][step]).max()))
        for transform in [fitter.probability_shift,fitter.relation_preserving_repair]:
            torch.testing.assert_close(transform(q)[perm],transform(q[perm]),atol=0,rtol=0)
    assert maximum<1e-6 and changed==382
    raw=torch.randn((25,5),dtype=torch.float64,generator=torch.Generator().manual_seed(20261120),requires_grad=True)
    conditions=read(CONFIG)['conditions'];errors={}
    for condition in conditions:
        c=condition[4:];step=0;perm=schedule['permutations'][step]
        key='PS' if 'probability_shift' in c else 'corrected_mass_original_relations' if 'relation_preserving' in c else 'original'
        q=torch.tensor(expected[key][step][perm] if c.endswith('_shuffle') else expected[key][step])
        z=8*(raw-raw.mean(1,keepdim=True));lp=z.log_softmax(1);prob=lp.exp()
        ce=F.cross_entropy(z,y);kd=F.kl_div(lp,q,reduction='batchmean')
        actual=1000*(ce if c=='ce_labels' else ce+kd)
        scalar=-sum(lp[i,y[i]] for i in range(25))/25
        if c!='ce_labels':scalar+=sum(q[i,j]*(q[i,j].log()-lp[i,j]) for i in range(25) for j in range(5))/25
        scalar*=1000
        grad=torch.autograd.grad(actual,raw,retain_graph=True)[0]
        analytic=prob-onehot
        if c!='ce_labels':analytic=analytic+prob*q.sum(1,keepdim=True)-q
        analytic*=1000*8/25;analytic-=analytic.mean(1,keepdim=True)
        loss_error=float(abs(actual-scalar).detach());gradient_error=float(abs(grad-analytic).max())
        assert loss_error<1e-10 and gradient_error<1e-10
        errors[condition]=dict(loss_error=loss_error,gradient_error=gradient_error)
    return dict(status='passed',source_target_rows=12800,repaired_rows=382,source_target_FP32_FP64_max_error=maximum,
        repaired_mass_and_natural_weight_bitexact=True,repair_classshuffle_commutes_bitexact=True,
        raw_gain_fixed=8,teacher_score_scale_unchanged=4,scalar_loss_and_gradient_errors=errors)


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    started=time.monotonic();request=read(CONFIG);control.timer(request['budget_if_launched']['CPU_prepare_seconds'])
    parent=ROOT/request['parent_run'];old=check(parent,full=True)
    assert read(parent/'completed_research_unit_receipt.json')['status']=='completed_and_curated'
    ca=read(ROOT/request['contract_audit']);oa=read(ROOT/request['original_target_contract_audit'])
    assert ca['common_gain_calibrated_from_source_targets']==oa['common_gain_fixed']==8
    assert all(v==12800 for v in ca['candidate_gain_feasible_counts'].values())
    assert oa['status']=='passed_original_target_extension' and all(v==12800 for v in oa['feasible_counts'].values())
    ar=read(ROOT/'experiments/results/source_relation_preserving_repair_audit_20261025.json');audit=ROOT/ar['run']
    cfg=copy.deepcopy(old['config']);cfg.update(study=request['study'],parent_run=request['parent_run'],
        seen_comparison_run=request['parent_run'],four_part_card=request['four_part_card'],analysis=request['evaluation'],
        teacher_target_audit=str(audit.relative_to(ROOT)))
    for k in ['steps','lr','weight_decay','model_seed','dropout_seed']:assert cfg['source'][k]==request['source'][k],k
    assert cfg['source']['score_scale']==4
    cfg['source'].update(conditions=request['conditions'],student_raw_gain=8,
        loss=request['score_contract']['loss'],score_parameterization='centered_raw_ridge')
    b=request['budget_if_launched']
    cfg['budget'].update(GPU_physical_index=b['single_GPU_physical_index'],GPU_count=1,
        GPU_total_seconds=b['total_GPU_process_seconds'],GPU_memory_GiB=b['GPU_allocator_GiB'],
        GPU_process_cap_GiB=b['GPU_process_GiB'],minimum_free_GiB=b['minimum_free_GiB'],host_RSS_GiB=b['host_RSS_GiB'],
        CPU_threads=b['CPU_threads'],CPU_prepare_seconds=b['CPU_prepare_seconds'],CPU_analysis_seconds=b['CPU_analysis_and_curation_seconds'],
        source_fits=7,target_fits=0,source_smoke_steps_per_arm=2,source_stage_seconds=b['total_GPU_process_seconds'])
    assert sha(parent/'source_schedule.npz')==request['source']['source_schedule_sha256']
    with np.load(parent/'source_schedule.npz') as z:schedule={k:z[k].copy() for k in z.files}
    smoke=math_smoke(schedule,audit)
    from data.datamgr import TransformLoader
    TransformLoader(224).get_composed_transform(aug=False)
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_raw_score_repair_control')
    run.mkdir();(run/'source_code').mkdir()
    for n in ['source_schedule.npz','source_images.json','source_tasks.json']:shutil.copy2(parent/n,run/n)
    create(run/'mathematical_smoke.json',smoke)
    sources=dict(old['source_hashes'])
    for p in [CONFIG,Path(__file__).resolve(),Path(fitter.__file__).resolve(),
        ROOT/'scripts/source_raw_score_repair_analysis.py',ROOT/'scripts/curate_source_raw_score_repair.py']:
        sources[str(p)]=sha(p)
    for i,p in enumerate(sources):shutil.copy2(p,run/'source_code'/f'{i:02d}_{Path(p).name}')
    inputs=dict(old['input_hashes'])
    paths=[parent/n for n in ['registration.json','completed_research_unit_receipt.json','analysis.json','scores.npz',
        'per_unique_query_image_counts.npz','seen_comparison_scores.npz','gpu_smoke.json']]
    paths += [ROOT/request[k] for k in ['contract_audit','original_target_contract_audit','literature','evidence']]
    paths += [ROOT/ca['run']/n for n in ['registration.json','result.json','completed_research_unit_receipt.json',
        'source_minimum_gain.npz','original_target_extension/registration.json','original_target_extension/result.json']]
    for p in paths:inputs[str(p)]=sha(p)
    for name,cmd in [('git_status.txt',['git','status','--short']),('tracked_dirty.diff',['git','diff','--binary']),
        ('pip_freeze.txt',[sys.executable,'-m','pip','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    create(run/'registration.json',dict(status='registered_before_seven_raw_source_fits',UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg,request=request,source_hashes=sources,input_hashes=inputs,
        manifest_hashes={n:sha(run/n) for n in ['source_schedule.npz','source_images.json','source_tasks.json','mathematical_smoke.json']},
        original_weights=old['original_weights'],baseline_features=old['baseline_features'],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),command=[sys.executable,*sys.argv],
        python=sys.version,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-started,
        inherited_LD_LIBRARY_PATH_removed='LD_LIBRARY_PATH' not in os.environ,
        actual_training_scope='Source visual LoRA only; base/text/CoOp frozen, SDR off. Imported target joint baseline unchanged.',
        source_query_labels_used=True,source_validation_development=True,new_target_fits=0,new_method_claim=False,goal_complete=False))
    create(run/'state.json',dict(status='registered',source_conditions_completed=[],feature_banks_completed=[],
        failures=[],GPU_seconds=0,no_active_GPU_job=True))
    signal.setitimer(signal.ITIMER_REAL,0);print(str(run.relative_to(ROOT)),flush=True)


def replay(run):
    import torch
    cfg=binding.setup(run,'replay');reg=read(run/'registration.json')
    original=torch.jit.load(reg['original_weights'],map_location='cpu').state_dict()
    store=control.PixelRows(ROOT/cfg['pixel_run']/'train_pixels.npy')
    with np.load(run/'source_schedule.npz') as z:schedule={k:z[k].copy() for k in z.files}
    parent=ROOT/cfg['parent_run'];ps=ROOT/read(parent/'registration.json')['config']['parent_run'];rows=[]
    for source,conditions in [(ps,['ce_kd_probability_shift','ce_kd_probability_shift_shuffle']),
        (parent,['ce_kd_relation_preserving_repair','ce_kd_relation_preserving_repair_shuffle'])]:
        refs=read(source/'gpu_smoke.json')['all_three_conditions']
        for c in conditions:
            weights,rec,adapter=fitter.fit(run,cfg,original,c,store,schedule,smoke=True)
            ref=next(v for v in refs if v['condition']==c)
            for k in ['losses','label_losses','teacher_losses','gradient_norms']:np.testing.assert_array_equal(rec[k],ref[k])
            assert rec['delta_records']==ref['delta_records']
            rows.append(dict(condition=c,two_update_losses_gradients_deltas_bitexact=True))
            del weights,rec,adapter;control.clear_cpu();torch.cuda.empty_cache()
    store.close();create(run/'original_source_replay.json',dict(status='passed',rows=rows))
    print(dict(stage='replay',status='passed'),flush=True)


def fit(run):
    assert read(run/'original_source_replay.json')['status']=='passed'
    control.training=fitter;control.gpu(run)


def extract(run):binding.extract(run)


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
    result=subprocess.run([sys.executable,str(ROOT/'scripts/source_raw_score_repair_analysis.py'),
        '--run',str(run)],env=env,timeout=b['CPU_analysis_seconds']+10)
    rec['CPU_analysis_exit_code']=result.returncode;put(run/'process.json',rec)
    if result.returncode:sys.exit(result.returncode)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','replay','fit','extract','supervise']);p.add_argument('--run')
    args=p.parse_args()
    if args.stage=='prepare':prepare();return
    run=(ROOT/args.run).resolve();{'replay':replay,'fit':fit,'extract':extract,'supervise':supervise}[args.stage](run)


if __name__=='__main__':main()
