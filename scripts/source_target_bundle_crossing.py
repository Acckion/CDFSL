"""Finite checkpoint crossing. No training, factor interpolation or method search."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from source_visual_relation_kd import ROOT, read, write, sha, new_model, encode, digest_array
from resume_source_visual_relation_kd import PixelRows, clear_cpu

CONFIG = ROOT/'experiments/configs/source_target_bundle_crossing.json'
CORNERS = ['S0_A0','S0_A1','S1_A0','S1_A1']


def get_inputs():
    cfg=read(CONFIG);parent=ROOT/cfg['parent_run'];pcfg=read(parent/'registration.json')['config']
    legacy=ROOT/pcfg['parent_run'];relation=ROOT/read(legacy/'registration.json')['config']['parent_run']
    weights=ROOT/read(relation/'registration.json')['config']['weights']
    pixelrun=ROOT/pcfg['pixel_run'];tasks=read(parent/'tasks.json')
    records={r['task_id']:r for r in read(parent/'target_records.json') if r['condition']=='shared_label_teacher'}
    return cfg,parent,pixelrun,weights,tasks,records


def register():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();cfg,parent,pixelrun,weights,tasks,records=get_inputs()
    assert read(parent/'completed_research_unit_receipt.json')['target_fits']==160
    assert len(tasks)==len(records)==80
    for dataset in cfg['datasets']:assert sum(t['dataset']==dataset for t in tasks)==20
    files=[CONFIG,Path(__file__),ROOT/cfg['evidence'],ROOT/cfg['literature'],parent/'tasks.json',
           parent/'registration.json',parent/'target_analysis.json',parent/'target_records.json',
           parent/'completed_research_unit_receipt.json',parent/'source_shared_label_teacher_canonical.pt',
           pixelrun/'target_images.json',weights,
           ROOT/'scripts/compare_adaptation.py',ROOT/'scripts/source_visual_relation_kd.py',
           ROOT/'scripts/resume_source_visual_relation_kd.py',ROOT/'scripts/source_shared_label_target.py',
           ROOT/'clip_baseline/coop_lora_trainer.py']
    for task in tasks:
        old=task['cached'];record=records[task['task_id']]
        for key,hkey in [('adapters','adapters_sha256'),('output','output_sha256')]:
            assert sha(old[key])==old[hkey]
            assert sha(parent/record[key])==record[hkey]
            files.extend([Path(old[key]),parent/record[key]])
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_target_bundle_crossing')
    run.mkdir();(run/'outputs').mkdir();(run/'source_code').mkdir()
    for path in [Path(__file__),CONFIG,ROOT/cfg['literature']]:shutil.copy2(path,run/'source_code'/path.name)
    write(run/'tasks.json',tasks)
    pixels=pixelrun/'target_pixels.npy'
    reg=dict(status='registered_before_any_new_crossed_forward',UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg,config_sha256=sha(CONFIG),input_hashes={str(p):sha(p) for p in files},
        pixel_file=dict(path=str(pixels),size=pixels.stat().st_size,mtime_ns=pixels.stat().st_mtime_ns,
                        identity='EveryusednormalizedrowmustmatchthearchivedpixelSHA256beforeforward;noimagechanges.'),
        original_weights=str(weights),source_weights=str(parent/'source_shared_label_teacher_canonical.pt'),
        pixel_run=str(pixelrun),parent_run=str(parent),
        command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
        CPU_preflight_seconds=time.monotonic()-start,
        diagonal_smoke_tasks=[t['task_id'] for t in tasks if t['episode_id']==0],
        query_label_use='NoneinGPUworker;supportlabelsusedonlyforfixedCPUreadoutafteroutputsfreeze.',
        new_training_fits=0,new_method_claim=False,independent_confirmation=False,goal_complete=False)
    assert reg['CPU_preflight_seconds']<cfg['budget']['CPU_preflight_seconds']
    write(run/'registration.json',reg)
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--no-ext-diff'],cwd=ROOT))
    write(run/'state.json',dict(status='registered',corners_completed=0,planned_corners=320,new_training_fits=0))
    write(ROOT/'experiments/results/source_target_bundle_crossing_pointer_20261024.json',dict(run=str(run.relative_to(ROOT)),status='registered',goal_complete=False))
    print(str(run.relative_to(ROOT)),flush=True)


def check(run):
    reg=read(run/'registration.json')
    for path in [CONFIG,Path(__file__),ROOT/'scripts/compare_adaptation.py',ROOT/'scripts/source_visual_relation_kd.py',
                 ROOT/'scripts/resume_source_visual_relation_kd.py',ROOT/'scripts/source_shared_label_target.py',
                 ROOT/'clip_baseline/coop_lora_trainer.py']:
        assert sha(path)==reg['input_hashes'][str(path)],path
    assert read(run/'tasks.json')==read(Path(reg['parent_run'])/'tasks.json')
    return reg


def gpu(run):
    import torch
    import compare_adaptation as base
    from run_support_seed_diagnostic import parameter_hash
    reg=check(run);cfg=reg['config'];budget=cfg['budget']
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(budget['GPU_physical_index'])
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    free,total=torch.cuda.mem_get_info()
    assert free>=budget['minimum_initial_free_GiB']*1024**3,free
    torch.cuda.set_per_process_memory_fraction(budget['GPU_memory_GiB']*1024**3/total)
    torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    parent=Path(reg['parent_run']);tasks=read(run/'tasks.json')
    images=read(Path(reg['pixel_run'])/'target_images.json')
    store=PixelRows(Path(reg['pixel_run'])/'target_pixels.npy')
    records={r['task_id']:r for r in read(parent/'target_records.json') if r['condition']=='shared_label_teacher'}
    for path in [Path(reg['original_weights']),Path(reg['source_weights'])]:assert sha(path)==reg['input_hashes'][str(path)]
    weights=[torch.jit.load(reg['original_weights'],map_location='cpu').state_dict(),
             torch.load(reg['source_weights'],map_location='cpu',weights_only=True)]
    output_records={};smoke=[]
    def pixels_for(task):
        pix=store.rows([images[k]['row'] for k in task['image_keys']])
        assert pix.shape==(100,3,224,224)
        for key,x in zip(task['image_keys'],pix):assert digest_array(x)==images[key]['pixel_sha256']
        return pix
    def bundles_for(task):
        rr=records[task['task_id']]
        paths=[Path(task['cached']['adapters']),parent/rr['adapters']]
        for path in paths:assert sha(path)==reg['input_hashes'][str(path)]
        native=torch.load(paths[0],map_location='cpu',weights_only=True)['trained']
        shared=torch.load(paths[1],map_location='cpu',weights_only=True)
        return [native,shared]
    def save(task,s,a,model,params,initial,names,bundle,pixels,smoke_only=False):
        corner=f'S{s}_A{a}';key=(task['task_id'],corner)
        if key in output_records:return
        full=initial.copy();full.update(bundle)
        base.restore(model,full)  # train/unmerge,then reload everyfrozen tensor before evaluation.
        loaded=base.snapshot(model)
        for name in initial:
            torch.testing.assert_close(loaded[name],bundle[name] if name in names else initial[name],atol=0,rtol=0)
        loaded_hash=parameter_hash(loaded,names)
        del loaded,full
        logits=base.predict(model,params,torch.from_numpy(pixels).cuda(),10).numpy()
        features=encode(model,params,pixels)
        assert np.isfinite(logits).all() and np.isfinite(features).all()
        diagonal=(s==a)
        if diagonal:
            original=task['cached']['output'] if s==0 else parent/records[task['task_id']]['output']
            with np.load(original) as old:
                np.testing.assert_array_equal(logits,old['native_logits' if s==0 else 'joint_logits'])
                np.testing.assert_array_equal(features,old['adapted_F' if s==0 else 'joint_features'])
        path=run/'outputs'/f'{task["task_id"]}__{corner}.npz'
        assert not path.exists();np.savez_compressed(path,joint_logits=logits,joint_features=features)
        output_records[key]=dict(task_id=task['task_id'],dataset=task['dataset'],corner=corner,source_state=s,
            adapter_bundle=a,output=str(path.relative_to(run)),output_sha256=sha(path),
            adapter_tensor_count=len(names),loaded_adapter_hash=loaded_hash,full_unmerged_state_restored=True,
            diagonal_bitexact=diagonal,smoke=smoke_only,query_labels_passed=False,new_training_fits=0)
        write(run/'records.json',list(output_records.values()))
        write(run/'state.json',dict(status='smoke_running' if smoke_only else 'crossed_forwards_running',
                                   corners_completed=len(output_records),planned_corners=320,new_training_fits=0))
        del logits,features
    # All four domains and both diagonals before any off-diagonal evaluation.
    for task in [t for t in tasks if t['episode_id']==0]:
        pixels=pixels_for(task);bundles=bundles_for(task)
        for s in [0,1]:
            model,params=new_model(weights[s],task['initialization_seed'],task['class_names'],run/'model_build.log')
            initial=base.snapshot(model);names=[n for n in initial if base.adaptation_group(n) is not None]
            assert set(names)==set(bundles[0])==set(bundles[1])
            assert parameter_hash(initial,names)==task['cached']['initial_adapters_sha256']
            save(task,s,s,model,params,initial,names,bundles[s],pixels,True)
            smoke.append(dict(task_id=task['task_id'],source_state=s,diagonal_bitexact=True))
            del model,params,initial;clear_cpu();torch.cuda.empty_cache()
        del pixels,bundles;clear_cpu()
    assert len(smoke)==8
    write(run/'gpu_smoke.json',dict(status='all8diagonal_outputs_bitexact_before_crossed_forwards',rows=smoke,
        peak_reserved_GiB=torch.cuda.max_memory_reserved()/1024**3,seconds=time.monotonic()-start))
    for task in tasks:
        pixels=pixels_for(task);bundles=bundles_for(task)
        for s in [0,1]:
            model,params=new_model(weights[s],task['initialization_seed'],task['class_names'],run/'model_build.log')
            initial=base.snapshot(model);names=[n for n in initial if base.adaptation_group(n) is not None]
            assert set(names)==set(bundles[0])==set(bundles[1])
            assert parameter_hash(initial,names)==task['cached']['initial_adapters_sha256']
            for a in [0,1]:save(task,s,a,model,params,initial,names,bundles[a],pixels)
            del model,params,initial;clear_cpu();torch.cuda.empty_cache()
        del pixels,bundles;clear_cpu()
    store.close();assert len(output_records)==320
    write(run/'outputs_frozen_before_truth_join.json',dict(records_sha256=sha(run/'records.json'),
        corners=320,query_accuracy_read=False,new_training_fits=0,peak_reserved_GiB=torch.cuda.max_memory_reserved()/1024**3,
        GPU_seconds=time.monotonic()-start))
    write(run/'state.json',dict(status='GPU_complete',corners_completed=320,planned_corners=320,new_training_fits=0))
    print('All320fixedcornerforwardoutputscomplete;noqueryaccuracyopened.',flush=True)


def evaluate(run):
    from source_shared_label_target import ridge,processed
    from audit_source_task_direction_kd import primal
    reg=check(run);assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert read(run/'state.json')['status']=='GPU_complete'
    records=read(run/'records.json');frozen=read(run/'outputs_frozen_before_truth_join.json')
    assert sha(run/'records.json')==frozen['records_sha256'] and len(records)==320
    tasks=read(run/'tasks.json');parent=Path(reg['parent_run']);old=read(parent/'target_analysis.json')
    oldrows={r['task_id']:r for r in old['target_rows']};mapping={(r['task_id'],r['corner']):r for r in records}
    truth=np.repeat(np.arange(5),15);rows=[];predictions={};nprimal=0
    for task in tasks:
        counts={}
        for corner in CORNERS:
            rr=mapping[task['task_id'],corner];path=run/rr['output'];assert sha(path)==rr['output_sha256']
            with np.load(path) as data:
                visual=ridge(processed(data['joint_features']))[25:];independent=primal(data['joint_features'])
                np.testing.assert_allclose(visual,independent,atol=1e-9,rtol=0);nprimal+=1
                scores=dict(joint_text=data['joint_logits'][25:],joint_ridge=visual)
                for head,values in scores.items():
                    pred=values.argmax(1);key=corner+'_'+head
                    counts[key]=int((pred==truth).sum());predictions[task['task_id']+'__'+key]=pred
                    if corner in ['S0_A0','S1_A1']:
                        ref=('baseline' if corner=='S0_A0' else 'shared_label_teacher')+'_'+head
                        assert counts[key]==oldrows[task['task_id']]['counts'][ref]
        rows.append(dict(task_id=task['task_id'],dataset=task['dataset'],counts=counts))
    cfg=reg['config'];domains=cfg['datasets'];boot=cfg['protocol']['bootstrap']
    draws=np.random.default_rng(boot['seed']).integers(0,20,(boot['draws'],4,20))
    contrasts={};expressions={
        'S1_A0_minus_S1_A1':{'S1_A0':1,'S1_A1':-1},
        'S1_A0_minus_S0_A0':{'S1_A0':1,'S0_A0':-1},
        'source_effect_A1_minus_source_effect_A0':{'S1_A1':1,'S0_A1':-1,'S1_A0':-1,'S0_A0':1}}
    alpha=(1-boot['confidence_level'])/2
    for name,expression in expressions.items():
        values=np.array([[sum(w*r['counts'][c+'_joint_text'] for c,w in expression.items()) for r in rows if r['dataset']==domain] for domain in domains])
        sampled=values[np.arange(4)[None,:,None],draws].sum(axis=(1,2))*100/6000
        scalar=[sum(int(values[d,int(i)]) for d in range(4) for i in draws[j,d])*100/6000 for j in range(boot['draws'])]
        np.testing.assert_allclose(sampled,scalar,atol=1e-12,rtol=0)
        contrasts[name]=dict(mean_pp=float(values.sum()*100/6000),descriptive_CI_pp=np.quantile(sampled,[alpha,1-alpha]).tolist(),
            by_dataset_pp={domain:float(values[i].sum()*100/1500) for i,domain in enumerate(domains)})
    totals={k:sum(r['counts'][k] for r in rows) for k in rows[0]['counts']}
    result=dict(status='completed_allfourcorners_diagonal_replay_primal_and_scalar_interval_audits',
        UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),counts=totals,
        accuracy_percent={k:100*v/6000 for k,v in totals.items()},primary=contrasts,rows=rows,
        by_dataset={d:{k:sum(r['counts'][k] for r in rows if r['dataset']==d) for k in totals} for d in domains},
        independent_primal_solutions=nprimal,all_diagonal_counts_reconciled=True,three_intervals_scalar_replayed=True,
        new_training_fits=0,new_method_claim=False,independent_confirmation=False,goal_complete=False,
        scope=cfg['protocol']['interpretation'],interaction_limit='Accuracy nonadditivity alone isnot proof of nonlinear encoder or gradient interference.')
    np.savez_compressed(run/'predictions.npz',**predictions);write(run/'analysis.json',result)
    write(ROOT/'experiments/results/source_target_bundle_crossing_20261024.json',{k:v for k,v in result.items() if k!='rows'})
    print(dict(status=result['status'],accuracy=result['accuracy_percent'],primary=contrasts),flush=True)


def supervise(run):
    reg=check(run);budget=reg['config']['budget'];path=run/'process.json';assert not path.exists()
    command=[sys.executable,str(Path(__file__).resolve()),'gpu','--run',str(run)]
    with (run/'GPU_stdout.log').open('x') as log:
        begin=time.monotonic();child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        receipt=dict(status='GPU_running',child_pid=child.pid,supervisor_pid=os.getpid(),command=command,
                     started_unix=time.time(),peak_child_RSS_bytes=0,wall_seconds_cap=budget['GPU_process_seconds'])
        write(path,receipt)
        while child.poll() is None:
            stat=Path(f'/proc/{child.pid}/status')
            if stat.exists():
                rss=next((int(x.split()[1])*1024 for x in stat.read_text().splitlines() if x.startswith('VmRSS:')),0)
                receipt['peak_child_RSS_bytes']=max(receipt['peak_child_RSS_bytes'],rss)
                if rss>budget['host_RSS_GiB']*1024**3:receipt['resource_violation']='host_RSS'
            if time.monotonic()-begin>=budget['GPU_process_seconds']-1:receipt['resource_violation']='process_wall_time'
            if 'resource_violation' in receipt:
                os.killpg(child.pid,signal.SIGKILL);child.wait();break
            time.sleep(.25)
        receipt.update(status='GPU_completed' if child.returncode==0 else 'GPU_failed',exit_code=child.returncode,wall_seconds=time.monotonic()-begin)
        write(path,receipt)
    if child.returncode:raise RuntimeError(f'GPUworker exited{child.returncode};noautomaticretry')
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=''
    command=[sys.executable,str(Path(__file__).resolve()),'evaluate','--run',str(run)]
    with (run/'CPU_analysis.log').open('x') as log:
        analysis=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=budget['CPU_analysis_seconds'])
    receipt.update(status='completed_fixed_analysis' if analysis.returncode==0 else 'CPU_analysis_failed',CPU_analysis_exit_code=analysis.returncode)
    write(path,receipt)
    if analysis.returncode:raise RuntimeError('FixedCPUanalysisfailed;noautomaticretry')
    print(receipt,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['register','supervise','gpu','evaluate']);p.add_argument('--run');args=p.parse_args()
    if args.stage=='register':register();return
    run=(ROOT/args.run).resolve()
    {'supervise':supervise,'gpu':gpu,'evaluate':evaluate}[args.stage](run)


if __name__=='__main__':main()
