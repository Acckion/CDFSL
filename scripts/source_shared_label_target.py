"""Fixed full target continuation for the common-label source KD control.

No source-outcome performance gate. This program adds no loss, selector or
query-time teacher; it invokes the already audited original target fit_one.
"""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
import source_shared_label_kd as source
from source_visual_relation_kd import ROOT,read,write,sha
from resume_source_visual_relation_kd import PixelRows,clear_cpu,fit_one,is_live
from run_observer_readout_match import ridge,processed
from analyze_source_task_direction_kd import statistics
from audit_source_task_direction_kd import primal


def check(run):
    reg=read(run/'target_registration.json')
    for p,h in reg['input_hashes'].items():assert sha(p)==h,p
    return reg


def register(run):
    base=source.check(run,full=True);cfg=base['config'];prior=ROOT/cfg['parent_run']
    assert not (run/'target_registration.json').exists()
    assert read(run/'state.json')['source_conditions_completed']==cfg['source']['conditions']
    assert read(run/'process.json')['status']=='completed'
    assert read(run/'gpu_smoke.json')['status']=='passed'
    assert read(run/'source_analysis.json')['status']=='completed_source_only_comparison_independent_primal_replay'
    # Free-memory availability controls scheduling only, never scientific selection.
    budget=cfg['budget']['GPU_total_seconds']-read(run/'process.json')['wall_seconds'];assert budget>0
    paths=[Path(__file__),run/'registration.json',run/'process.json',run/'gpu_smoke.json',run/'source_analysis.json',
           ROOT/'scripts/resume_source_visual_relation_kd.py',ROOT/'scripts/compare_adaptation.py',
           ROOT/'scripts/analyze_source_task_direction_kd.py',ROOT/'scripts/audit_source_task_direction_kd.py',
           ROOT/'scripts/source_shared_label_kd.py',prior/'analysis.json',prior/'target_records.json',
           prior/'completed_research_unit_receipt.json',run/'tasks.json']
    for c in cfg['source']['conditions']:paths += [run/f'source_{c}_canonical.pt',run/f'source_{c}_record.json']
    for d in ('outputs','adapters'):(run/d).mkdir(exist_ok=True)
    write(run/'target_registration.json',dict(status='registered_before_new_target_outputs',UTC=datetime.now(timezone.utc).isoformat(),
          question=cfg['four_part_card'],future_target_protocol=cfg['future_target'],
          input_hashes={str(p):sha(p) for p in paths},command=[sys.executable,*sys.argv],
          prior_source_seconds=read(run/'process.json')['wall_seconds'],remaining_target_seconds=budget,
          planned_pairs=[(t['task_id'],c) for t in read(run/'tasks.json') for c in cfg['source']['conditions']],
          GPU_physical_index=cfg['budget']['GPU_physical_index'],GPU_memory_GiB=cfg['budget']['future_target_GPU_memory_GiB'],
          minimum_free_GiB=4.25,host_RSS_GiB=6,planned_target_fits=160,parity_fits=1,
          analysis='All80tasks,all6methods,finaltext primary. Three primary comparisons98.333333% descriptive paired intervals,4000draws seed20261031. Fixed all task/count/transition/readout accounting;no coefficient selection.',
          source_performance_gate=False,extra_target_training_images=0,target_query_label_training_or_tuning=False,
          old_development_tasks=True,independent_confirmation=False,new_method_claim=False,goal_complete=False))
    shutil.copy2(__file__,run/'source_code/source_shared_label_target.py')
    print(dict(target_stage_registered=True,remaining_seconds=budget),flush=True)


def gpu(run):
    import torch
    reg=check(run);cfg=source.check(run)['config'];state=read(run/'state.json')
    assert state['status']=='source_complete'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(reg['GPU_physical_index'])
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(reg['GPU_memory_GiB']*1024**3/torch.cuda.get_device_properties(0).total_memory)
    free,_=torch.cuda.mem_get_info();assert free>=reg['minimum_free_GiB']*1024**3,free
    pcfg=read(ROOT/cfg['pixel_run']/'registration.json')['config']
    images=read(ROOT/cfg['pixel_run']/'target_images.json');tasks=read(run/'tasks.json')
    store=PixelRows(ROOT/cfg['pixel_run']/'target_pixels.npy')
    original=torch.jit.load(str(ROOT/pcfg['weights']),map_location='cpu').state_dict()
    t=next(t for t in tasks if t['episode_id']==0 and t['dataset']=='CropDiseases')
    pixels=store.rows([images[k]['row'] for k in t['image_keys']])
    rec=fit_one(run,t,'baseline_replay',original,pixels,cfg)
    with np.load(run/rec['output']) as z,np.load(t['cached']['output']) as old:
        for a,b in [('frozen_features','frozen_F'),('initial_logits','initial_logits'),('joint_logits','native_logits'),('joint_features','adapted_F')]:np.testing.assert_array_equal(z[a],old[b])
    write(run/'target_gpu_smoke.json',dict(status='passed',task_id=t['task_id'],all_four_outputs_bitexact=True,
          steps=100,initial_adapters_bitexact=True,query_labels_passed=False,record=rec,initial_free_bytes=free))
    del original,pixels;clear_cpu();torch.cuda.empty_cache()
    weights={c:torch.load(run/f'source_{c}_canonical.pt',map_location='cpu',weights_only=True) for c in cfg['source']['conditions']}
    records=[];state.update(status='target_running',no_active_GPU_job=False);write(run/'state.json',state)
    for t in tasks:
        pixels=store.rows([images[k]['row'] for k in t['image_keys']])
        for k,x in zip(t['image_keys'],pixels):assert source.core.digest_array(x)==images[k]['pixel_sha256']
        for c in cfg['source']['conditions']:
            rec=fit_one(run,t,c,weights[c],pixels,cfg);records.append(rec);write(run/'target_records.json',records)
            state['target_fits_completed']=len(records);write(run/'state.json',state)
        del pixels;clear_cpu()
    store.close();state.update(status='gpu_complete',no_active_GPU_job=True);write(run/'state.json',state)
    print(dict(status='gpu_complete',target_fits=len(records)),flush=True)


def supervise(run):
    reg=check(run);assert not (run/'target_process.json').exists();started=time.monotonic()
    command=[sys.executable,str(Path(__file__).resolve()),'gpu','--run',str(run)]
    with (run/'target_stdout.log').open('x') as log:
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        receipt=dict(status='running',supervisor_pid=os.getpid(),child_pid=child.pid,command=command,
                     started_unix=time.time(),peak_child_RSS_bytes=0,wall_seconds_cap=reg['remaining_target_seconds'])
        write(run/'target_process.json',receipt);print(dict(target_child_pid=child.pid,remaining_seconds=reg['remaining_target_seconds']),flush=True)
        while child.poll() is None:
            try:
                s=Path(f'/proc/{child.pid}/status').read_text();rss=int(next(x.split()[1] for x in s.splitlines() if x.startswith('VmRSS:')))*1024
                receipt['peak_child_RSS_bytes']=max(receipt['peak_child_RSS_bytes'],rss)
                if rss>reg['host_RSS_GiB']*1024**3:receipt['resource_violation']='host_RSS'
                if time.monotonic()-started>=reg['remaining_target_seconds']-1:receipt['resource_violation']='cumulative_process_wall_time'
                if 'resource_violation' in receipt:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=.5)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            except (FileNotFoundError,StopIteration,ProcessLookupError):pass
            time.sleep(.25)
        receipt.update(status='completed' if child.returncode==0 else 'failed',exit_code=child.returncode,
                       wall_seconds=time.monotonic()-started,total_study_seconds=reg['prior_source_seconds']+time.monotonic()-started)
        write(run/'target_process.json',receipt);state=read(run/'state.json');state.update(GPU_seconds=receipt['total_study_seconds'],no_active_GPU_job=True)
        if child.returncode:state['status']='target_failed';state['failures'].append(receipt)
        write(run/'state.json',state);print(receipt,flush=True)
        if child.returncode:sys.exit(1)


def evaluate(run):
    start=time.monotonic();reg=check(run);cfg=source.check(run)['config']
    assert read(run/'state.json')['status']=='gpu_complete'
    process=read(run/'target_process.json');assert process['status']=='completed'
    assert process['total_study_seconds']<=cfg['budget']['GPU_total_seconds']
    assert process['peak_child_RSS_bytes']<=6*1024**3
    assert read(run/'target_gpu_smoke.json')['all_four_outputs_bitexact']
    prior=ROOT/cfg['parent_run'];newrecords=read(run/'target_records.json');oldrecords=read(prior/'target_records.json')
    tasks=read(run/'tasks.json');assert [(r['task_id'],r['condition']) for r in newrecords]==[(t['task_id'],c) for t in tasks for c in cfg['source']['conditions']]
    assert len(newrecords)==160
    newmap={(r['task_id'],r['condition']):r for r in newrecords};oldmap={(r['task_id'],r['condition']):r for r in oldrecords}
    oldanalysis=read(prior/'analysis.json');oldrows={r['task_id']:r for r in oldanalysis['target_rows']}
    rows=[];predictions={};truth=np.repeat(np.arange(5),15);nsvd=0;maxerr=0.
    methods=['baseline','labels','teacher','within_class_shuffle',*cfg['source']['conditions']]
    for t in tasks:
        tid=t['task_id'];assert sha(t['cached']['output'])==t['cached']['output_sha256']
        scores={}
        for c in methods:
            if c=='baseline':
                path=t['cached']['output'];keymap={'joint_text':'native_logits','initial_text':'initial_logits','frozen_ridge':'frozen_F','joint_ridge':'adapted_F'}
            else:
                directory=run if c in cfg['source']['conditions'] else prior
                rr=(newmap if c in cfg['source']['conditions'] else oldmap)[tid,c]
                for k,h in [('output','output_sha256'),('adapters','adapters_sha256')]:assert sha(directory/rr[k])==rr[h]
                assert rr['steps']==100 and rr['frozen_parameters_exact']
                assert rr['initial_adapters_sha256']==t['cached']['initial_adapters_sha256']
                assert not rr['options']['use_sdr'] and not rr['query_labels_passed'] and not rr['teacher_at_query']
                cap=reg['GPU_memory_GiB'] if c in cfg['source']['conditions'] else 3.75
                assert rr['peak_reserved_bytes']<=cap*1024**3
                path=directory/rr['output'];keymap={'joint_text':'joint_logits','initial_text':'initial_logits','frozen_ridge':'frozen_features','joint_ridge':'joint_features'}
            with np.load(path) as z:
                for head,key in keymap.items():
                    if 'ridge' in head:
                        v=ridge(processed(z[key]))[25:];ind=primal(z[key]);nsvd+=1
                        maxerr=max(maxerr,float(np.max(abs(v-ind))));np.testing.assert_allclose(v,ind,atol=1e-9,rtol=0)
                        np.testing.assert_array_equal(v.argmax(1),ind.argmax(1))
                    else:v=z[key][25:]
                    scores[c+'_'+head]=v
        pp={k:v.argmax(1) for k,v in scores.items()};good=pp['baseline_joint_text']==truth
        row=dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],nquery=75,
                 counts={k:int((v==truth).sum()) for k,v in pp.items()},
                 transitions_vs_native={k:dict(corrected=int((~good&(v==truth)).sum()),broken=int((good&(v!=truth)).sum()),changed=int((v!=pp['baseline_joint_text']).sum())) for k,v in pp.items()})
        for k,v in oldrows[tid]['counts'].items():assert row['counts'][k]==v
        for k,v in pp.items():
            change=row['transitions_vs_native'][k];assert change['corrected']-change['broken']==row['counts'][k]-row['counts']['baseline_joint_text']
            predictions[tid+'__'+k]=v
        rows.append(row)
    left='shared_label_teacher_joint_text'
    contrasts={name:statistics(rows,left,right,cfg,1-.05/3) for name,right in [('vs_labels','labels_joint_text'),('vs_shared_label_shuffle','shared_label_shuffle_joint_text'),('vs_native','baseline_joint_text')]}
    # Independent scalar replay of every registered primary bootstrap interval.
    draws=np.random.default_rng(20261031).integers(0,20,(4000,4,20))
    for name,right in [('vs_labels','labels_joint_text'),('vs_shared_label_shuffle','shared_label_shuffle_joint_text'),('vs_native','baseline_joint_text')]:
        dif=[[r['counts'][left]-r['counts'][right] for r in rows if r['dataset']==d] for d in cfg['datasets']]
        vals=[sum(dif[d][int(i)] for d in range(4) for i in draws[j,d])*100/6000 for j in range(4000)]
        np.testing.assert_allclose(np.quantile(vals,[.05/6,1-.05/6]),contrasts[name]['descriptive_CI_pp'],atol=1e-12,rtol=0)
    counts={k:sum(r['counts'][k] for r in rows) for k in rows[0]['counts']}
    result=dict(status='completed_target_comparison_with_independent_primal_and_scalar_audit',UTC=datetime.now(timezone.utc).isoformat(),
          run=str(run.relative_to(ROOT)),source_analysis_sha256=sha(run/'source_analysis.json'),target_registration_sha256=sha(run/'target_registration.json'),
          target_counts=counts,target_accuracy={k:statistics(rows,k,None,cfg) for k in counts},target_primary=contrasts,
          teacher_shared_minus_teacher_only=statistics(rows,left,'teacher_joint_text',cfg),target_rows=rows,
          transitions_vs_native={k:{m:sum(r['transitions_vs_native'][k][m] for r in rows) for m in ['corrected','broken','changed']} for k in counts},
          new_target_fits=160,reused_legacy_target_fits=240,independent_primal_solutions=nsvd,max_primal_dual_score_error=maxerr,
          all_legacy_target_counts_reconciled=True,three_primary_intervals_scalar_replayed=True,total_process_seconds=process['total_study_seconds'],
          scope='Exposed development tasks,no independent confirmation. Common label direction MSE plus direction KD,not standard CE+KL reproduction. No novel method established by adding hard labels.',
          new_method_claim=False,goal_complete=False)
    np.savez_compressed(run/'target_predictions.npz',**predictions);write(run/'target_analysis.json',result)
    write(ROOT/'experiments/results/source_shared_label_kd_target_20261024.json',{k:v for k,v in result.items() if k!='target_rows'})
    print(dict(status=result['status'],target_counts={k:v for k,v in counts.items() if k.endswith('_joint_text')},primary=contrasts),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['register','gpu','supervise','evaluate']);p.add_argument('--run',required=True);a=p.parse_args();run=(ROOT/a.run).resolve()
    if a.stage=='register':register(run)
    elif a.stage=='supervise':supervise(run)
    elif a.stage=='evaluate':assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';source.timer(240);evaluate(run)
    else:
        try:gpu(run)
        except BaseException as e:
            state=read(run/'state.json');state['failures'].append(dict(type=type(e).__name__,message=str(e),UTC=datetime.now(timezone.utc).isoformat()))
            state.update(status='target_failed',no_active_GPU_job=True);write(run/'state.json',state);raise


if __name__=='__main__':main()
