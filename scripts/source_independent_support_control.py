"""Independent-reference pairing and equal-budget normalized-label source controls."""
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
from audit_source_task_direction_kd import primal

ROOT=common.ROOT;CONFIG=ROOT/'experiments/configs/source_independent_support_control.json'
read,sha,create,put,check=common.read,common.sha,common.create,common.put,common.check
M='raw_ce_kd_independent_matched';X='raw_ce_kd_independent_crossed';N='ce_independent_labels'
def prob(z):
    z=z-z.max(-1,keepdims=True);p=np.exp(z);return p/p.sum(-1,keepdims=True)
def prepare():
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';req=read(CONFIG);common.timer(req['budget']['CPU_prepare_seconds'])
    parent=ROOT/req['parent_run'];old=check(parent,full=True);bp=ROOT/req['binding_run'];sp=ROOT/req['sampling_run']
    assert read(parent/'completed_research_unit_receipt.json')['status']=='completed_and_curated'
    assert read(sp/'curation.json')['status']=='independently_curated'
    with np.load(parent/'source_original_schedule.npz') as z:original={k:z[k].copy() for k in z.files}
    A=original['indices'];classes=original['classes'];C=A.copy();rng=np.random.default_rng(req['source_protocol']['support_sampling_seed'])
    for t,(rows,cl) in enumerate(zip(A,classes)):
        for j,c in enumerate(cl):
            pool=np.setdiff1d(np.arange(32*c,32*c+32),rows[25+5*j:30+5*j]);assert len(pool)==27
            C[t,5*j:5*j+5]=rng.choice(pool,5,replace=False)
        assert len(set(C[t]))==50
    teacher_path=ROOT/old['config']['source_teacher_run']/'source_qwen_features.npz'
    with np.load(teacher_path) as z:T=z['train_V'].copy()
    da=[];dc=[];err=0.
    for a,c in zip(A,C):
        va=common.core.task_numpy(T[a]);vc=common.core.task_numpy(T[c]);w=primal(T[c])
        np.testing.assert_allclose(vc,w,atol=1e-9,rtol=0);err=max(err,float(abs(vc-w).max()))
        da.append(common.unit(va).astype(np.float32));dc.append(common.unit(vc).astype(np.float32))
    da,dc=np.array(da),np.array(dc);np.testing.assert_array_equal(da,original['teacher_directions'])
    flips=np.random.default_rng(req['source_protocol']['pair_orientation_seed']).integers(0,2,512)
    indices=[];matched=[];crossed=[];frames=[]
    for t,flip in enumerate(flips):
        for f in [int(flip),1-int(flip)]:
            indices.append([A,C][f][t]);matched.append([da,dc][f][t]);crossed.append([da,dc][1-f][t]);frames.append(f)
    with np.load(bp/'support_target_directions.npz') as z:np.testing.assert_array_equal(frames,z['frames'])
    schedule={k:np.repeat(v,2,axis=0) for k,v in original.items()};schedule['indices']=np.array(indices);schedule['teacher_directions']=np.array(matched)
    targets={M:np.array(matched),X:np.array(crossed),N:np.array(matched)}
    np.testing.assert_array_equal(targets[M].reshape(512,2,25,5),targets[X].reshape(512,2,25,5)[:,::-1])
    np.testing.assert_array_equal(schedule['indices'][:,25:],np.repeat(A[:,25:],2,axis=0))
    ev=ROOT/old['config']['evaluation_run'];tasks=[t for t in read(ev/'tasks.json') if t['mode']=='uniform'];rng=np.random.default_rng(req['analysis']['response_sampling_seed'])
    tf=np.load(ev/'features_Qwen.npy',mmap_mode='r');novel=[];nq=[]
    for t in tasks:
        support=[]
        for cl in t['classes']:support.extend(rng.choice(np.arange(256*cl+4,256*cl+32),5,replace=False).tolist())
        rows=support+t['query'][t['focal_local']];assert len(set(rows))==249
        v=common.core.task_numpy(tf[rows]);w=primal(tf[rows]);np.testing.assert_allclose(v,w,atol=1e-9,rtol=0)
        nq.append(prob(4*common.unit(v)));novel.append(dict(task_id=t['task_id'],rows=rows,support=support,focal_class=t['focal_class'],focal_local=t['focal_local']))
    cfg=copy.deepcopy(old['config']);cfg.update(study=req['study'],parent_run=req['parent_run'],binding_run=req['binding_run'])
    cfg['source'].update(conditions=req['conditions'],steps=1024,score_scale=4,student_raw_gain=8,
        loss='RawKD uses1000*(CE8raw+KLq);normalizedlabel uses1000*CE4unit withoutappliedKD.',
        teacher='Own orcrossed independent5reference Qwen heads,unitdirections;no teacherforward.',
        score_preprocessing='Common full5shot ridge(lambda1),uniformprior.2,supportmean/RMS. RawKD centerscores,gain8;labelcontrol centeredunit scores,gain4.',
        score_parameterization={M:'centered_raw_ridge',X:'centered_raw_ridge',N:'centered_unit_ridge'},checkpoint='Final1024updates only;no selection.')
    cfg['budget']=copy.deepcopy(req['budget']);cfg['budget']['source_stage_seconds']=4500
    from data.datamgr import TransformLoader
    TransformLoader(224).get_composed_transform(aug=False)
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_independent_support_control');run.mkdir();(run/'source_code').mkdir();(run/'arms').mkdir()
    for n in ['source_images.json','source_tasks.json','source_original_schedule.npz','teacher_context_targets.npz']:shutil.copy2(parent/n,run/n)
    np.savez_compressed(run/'source_schedule.npz',**schedule)
    np.savez_compressed(run/'source_context_assignments.npz',A=A,C=C,classes=classes)
    np.savez_compressed(run/'support_target_directions.npz',**targets,original_A=da,independent_C=dc,frames=np.array(frames))
    create(run/'novel_C_contexts.json',novel);np.save(run/'novel_C_teacher_probability.npy',np.array(nq))
    overlap=[len(set(a[:25])&set(c[:25])) for a,c in zip(A,C)]
    create(run/'target_contract.json',dict(status='passed',all512_original_A_teacher_directions_bitexact=True,all512_query_class_assignments_unchanged=True,
        paired_teacher_direction_multisets_bitexact=True,same1024inputs_order_and_seeds_acrossnewarms=True,
        all_heads_exclude_query=True,independent_support_allows_overlap=True,mean_source_overlap_out_of25=float(np.mean(overlap)),expected_source_overlap=125/27,
        conditional_independence_boundary='Givenfixedquery/classes/finitepool;not independence of pretrainedbias or population uncertainty.',
        teacher_C_primal_dual_max_error=err,normalizedlabel_has_no_appliedKD=True,new_teacher_forward=False,new_target_fits=0))
    # Locate the actual historical normalized-label endpoint for a two-step replay.
    ancestor=parent;normref=None
    for _ in range(16):
        if (ancestor/'source_ce_labels_record.json').exists():normref=ancestor;break
        rr=read(ancestor/'registration.json');nxt=rr['config'].get('parent_run')
        if not nxt:break
        ancestor=ROOT/nxt
    assert normref is not None
    cfg['normalized_replay_run']=str(normref.relative_to(ROOT))
    sources=dict(old['source_hashes'])
    for path in [CONFIG,Path(__file__).resolve(),ROOT/req['literature'],ROOT/'scripts/source_independent_support_analysis.py',
                 ROOT/'scripts/source_independent_support_response.py',ROOT/'scripts/curate_source_independent_support.py']:
        sources[str(path)]=sha(path)
    for j,path in enumerate(sources):shutil.copy2(path,run/'source_code'/f'{j:02d}_{Path(path).name}')
    inputs=dict(old['input_hashes'])
    for folder,names in [(parent,['registration.json','completed_research_unit_receipt.json','gpu_smoke.json','analysis.json','scores.npz','seen_comparison_scores.npz',
        'per_unique_query_image_counts.npz','paired_response_arrays.npz']),
        (bp,['registration.json','gpu_smoke.json','source_schedule.npz','support_target_directions.npz']),
        (sp,['registration.json','curation.json','result.json']),
        (normref,['source_ce_labels_record.json','source_schedule.npz'])]:
        for n in names:inputs[str(folder/n)]=sha(folder/n)
    for n in ['raw_ce_kd_support_matched','raw_ce_kd_support_crossed']:
        for suffix in ['features.npz','record.json']:
            path=bp/f'source_{n}_{suffix}';inputs[str(path)]=sha(path)
        path=bp/f'features_{n}.npy';inputs[str(path)]=sha(path)
    for name,cmd in [('git_status.txt',['git','status','--short']),('tracked_dirty.diff',['git','diff','--binary']),('pip_freeze.txt',[sys.executable,'-m','pip','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    manifest=['source_schedule.npz','source_original_schedule.npz','source_images.json','source_tasks.json','teacher_context_targets.npz','source_context_assignments.npz',
        'support_target_directions.npz','novel_C_contexts.json','novel_C_teacher_probability.npy','target_contract.json']
    create(run/'registration.json',dict(status='registered_before_three1024step_fits',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,request=req,
        source_hashes=sources,input_hashes=inputs,manifest_hashes={n:sha(run/n) for n in manifest},original_weights=old['original_weights'],baseline_features=old['baseline_features'],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-begin,
        environment={k:os.environ.get(k) for k in ['PYTHONPATH','CUDA_VISIBLE_DEVICES','LD_LIBRARY_PATH','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        source_validation_exposed=True,source_test_used=False,new_target_fits=0,new_method_claim=False,goal_complete=False))
    create(run/'state.json',dict(status='registered',source_conditions_completed=[],failures=[],GPU_seconds=0,no_active_GPU_job=True))
    signal.setitimer(signal.ITIMER_REAL,0);print(str(run.relative_to(ROOT)),flush=True)

def local_fit(run,cfg,original,n,store,schedule,targets,smoke):
    local=dict(schedule);local['teacher_directions']=targets[n];alias='ce_labels' if n==N else 'raw_ce_kd_real'
    folder=run/'arms'/(n+('_smoke' if smoke else ''));folder.mkdir();weights,record,adapter=fitter.fit(folder,cfg,original,alias,store,local,smoke=smoke)
    r=copy.deepcopy(record);r.update(condition=n,fitter_alias=alias,teacher_support_attachment=n,teacher_reference_per_class=0 if n==N else 5,
        teacher_loss_applied=n!=N,teacher_directions_archive_sha256=sha(run/'support_target_directions.npz'),
        actual_loss='1000*CE(4*centered_unit(ridge),y)' if n==N else '1000*(CE(8*center(ridge),y)+KL(teacherq||studentp))',
        source_query_class_labels_used_for_target_repair=False,source_query_class_labels_used_for_control_permutation=False,target_query_labels_used=False)
    if n==N:
        np.testing.assert_array_equal(r['losses'],r['label_losses']);r.update(score_parameterization='centered_unit_ridge',output_row_L2_normalization=True,
            teacher_losses_definition='Computed historical diagnostic KL values;not applied to normalizedlabel loss. Originalfitterrecord retained.',teacher_diagnostic_KL_not_applied=True)
    if not smoke:
        outputs={}
        for suffix in ['adapter.pt','canonical.pt','features.npz']:
            dest=run/f'source_{n}_{suffix}';os.link(folder/f'source_{alias}_{suffix}',dest);outputs[dest.name]=sha(dest)
        r.update(original_fitter_record=str((folder/f'source_{alias}_record.json').relative_to(run)),original_fitter_record_sha256=sha(folder/f'source_{alias}_record.json'),output_hashes=outputs)
        create(run/f'source_{n}_record.json',r)
    return weights,r,adapter

def gpu(run):
    import torch
    cfg=binding.setup(run,'fit');reg=read(run/'registration.json');state=read(run/'state.json');assert state['status']=='registered'
    original=torch.jit.load(reg['original_weights'],map_location='cpu').state_dict();store=common.PixelRows(ROOT/cfg['pixel_run']/'train_pixels.npy')
    with np.load(run/'source_schedule.npz') as z:schedule={k:z[k].copy() for k in z.files}
    with np.load(run/'support_target_directions.npz') as z:targets={n:z[n].copy() for n in cfg['source']['conditions']}
    begin=time.monotonic();state.update(status='smoke_running',no_active_GPU_job=False);put(run/'state.json',state)
    model,params=common.new_model(original,cfg['source']['model_seed'],['object']*5,run/'model_build.log');actual=common.encode(model,params,store.rows(list(range(10))))
    with np.load(reg['baseline_features']) as z:np.testing.assert_array_equal(actual,z['train_X'][:10])
    del model,params,actual;common.clear_cpu();torch.cuda.empty_cache()
    checkpoint=common.canonical.checkpoint_smoke(run,original,store.rows([0,1]),None);replays=[]
    bp=ROOT/cfg['binding_run'];nr=ROOT/cfg['normalized_replay_run']
    for folder,alias,reference_name in [(bp,'raw_ce_kd_real','raw_ce_kd_support_matched'),(nr,'ce_labels','ce_labels')]:
        with np.load(folder/'source_schedule.npz') as z:old={k:z[k].copy() for k in z.files}
        out=run/'arms'/('replay_'+reference_name);out.mkdir();weights,r,adapter=fitter.fit(out,cfg,original,alias,store,old,smoke=True)
        ref=next(v for v in read(folder/'gpu_smoke.json')['all_three_conditions'] if v['condition']==reference_name) if folder==bp else read(folder/'source_ce_labels_record.json')
        for k in ['losses','label_losses','teacher_losses','gradient_norms']:np.testing.assert_array_equal(r[k],ref[k][:2])
        if folder==bp:assert r['delta_records']==ref['delta_records']
        replays.append(dict(condition=reference_name,two_update_losses_gradients_bitexact=True,delta_records_replayed=folder==bp))
        del weights,adapter;common.clear_cpu();torch.cuda.empty_cache()
    smokes=[]
    for n in cfg['source']['conditions']:
        weights,r,adapter=local_fit(run,cfg,original,n,store,schedule,targets,True)
        assert r['steps']==2 and r['frozen_parameters_exact'] and r['merged_feature_bitexact'];smokes.append(r)
        del weights,adapter;common.clear_cpu();torch.cuda.empty_cache()
    create(run/'gpu_smoke.json',dict(status='passed',FP32_checkpoint=checkpoint,original_replays=replays,all_three_conditions=smokes,baseline_first10features_bitexact=True))
    state['status']='source_running';put(run/'state.json',state)
    for n in cfg['source']['conditions']:
        weights,r,_=local_fit(run,cfg,original,n,store,schedule,targets,False);assert r['successful_optimizer_steps_range']==[1024,1024]
        del weights;common.clear_cpu();torch.cuda.empty_cache();state['source_conditions_completed'].append(n);state['GPU_seconds']=time.monotonic()-begin;put(run/'state.json',state)
    store.close();state.update(status='source_complete',no_active_GPU_job=True);put(run/'state.json',state)

def supervise(run):
    cfg=check(run,full=True)['config'];b=cfg['budget'];assert read(run/'state.json')['status']=='registered';begin=time.monotonic()
    rec=dict(status='running',supervisor_pid=os.getpid(),started_unix=time.time(),GPU_process_seconds_cap=4500,stages=[],peak_child_RSS_bytes=0,peak_observed_GPU_MiB=0,GPU_monitor_failures=0)
    create(run/'process.json',rec)
    for stage in ['fit','extract']:
        command=[sys.executable,str(Path(__file__).resolve()),stage,'--run',str(run)];started=time.monotonic()
        with (run/f'{stage}_stdout.log').open('x') as log:
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);rec.update(active_stage=stage,child_pid=child.pid);put(run/'process.json',rec);print(dict(stage=stage,child_pid=child.pid),flush=True);checked=0.
            while child.poll() is None:
                try:
                    s=Path(f'/proc/{child.pid}/status').read_text();rss=int(next(x.split()[1] for x in s.splitlines() if x.startswith('VmRSS:')))*1024
                    rec['peak_child_RSS_bytes']=max(rec['peak_child_RSS_bytes'],rss)
                    if rss>6*1024**3:rec['resource_violation']='host_RSS'
                    if time.monotonic()-checked>5:
                        try:
                            out=subprocess.check_output(['nvidia-smi','-i','6','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=3)
                            for line in out.splitlines():
                                pid,mb=[v.strip() for v in line.split(',')]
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
            rec['stages'].append(dict(stage=stage,pid=child.pid,exit_code=child.returncode,seconds=time.monotonic()-started,command=command));rec['GPU_process_seconds']=time.monotonic()-begin
            if child.returncode:
                rec.update(status='failed',child_pid=None);put(run/'process.json',rec);state=read(run/'state.json');state.update(status='technical_or_resource_failure',no_active_GPU_job=True);state['failures'].append(rec);put(run/'state.json',state);raise SystemExit(child.returncode)
            put(run/'process.json',rec)
    rec.update(status='completed',child_pid=None,GPU_process_seconds=time.monotonic()-begin);put(run/'process.json',rec)
    env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']='';begin=time.monotonic()
    for script in ['source_independent_support_analysis.py','source_independent_support_response.py']:
        remaining=b['CPU_analysis_seconds']-(time.monotonic()-begin);assert remaining>0
        code=subprocess.run([sys.executable,str(ROOT/'scripts'/script),'--run',str(run)],env=env,timeout=remaining).returncode
        if code:rec['CPU_analysis_exit_code']=code;put(run/'process.json',rec);raise SystemExit(code)
    rec.update(CPU_analysis_exit_code=0,CPU_analysis_total_seconds=time.monotonic()-begin);put(run/'process.json',rec);print(dict(status='GPU_and_analysis_completed',GPU_seconds=rec['GPU_process_seconds']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','fit','extract','supervise']);p.add_argument('--run');args=p.parse_args()
    if args.stage=='prepare':prepare()
    else:{'fit':gpu,'extract':binding.extract,'supervise':supervise}[args.stage]((ROOT/args.run).resolve())
