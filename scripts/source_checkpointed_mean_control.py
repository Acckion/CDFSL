"""Fresh bounded U attempt with continuation checkpoints; pinned science unchanged."""
import argparse
import ast
import copy
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/source_checkpointed_mean_control_20261026.json'
X='raw_ce_kd_independent_crossed'
P='raw_ce_kd_independent_crossed_permuted_non_target'
N='ce_independent_labels'
U='raw_ce_kd_uniform_non_target'


def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()
def put(p,o):
    p=Path(p);t=p.with_name(p.name+'.writing')
    with t.open('x') as f:json.dump(o,f,ensure_ascii=False,indent=2);f.write('\n')
    os.replace(t,p)
def create(p,o):assert not Path(p).exists(),p;put(p,o)
def timer(seconds):
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Registered stage cap')))
    signal.setitimer(signal.ITIMER_REAL,seconds)
def check(run,full=False):
    r=read(run/'registration.json')
    for p,h in r['source_hashes'].items():assert sha(p)==h,p
    for n,h in r['manifest_hashes'].items():assert sha(run/n)==h,n
    if full:
        for p,h in r['input_hashes'].items():assert sha(p)==h,p
    return r
def authorization(run):
    r=check(run);a=read(run/'resource_approval.json')
    assert a['approval_source']=='explicit_user_reply' and a['user_reply']
    assert a['approved_GPU_seconds']==r['config']['budget']['GPU_total_seconds']==3600
    assert a['GPU_physical_index']==5 and a['source_fits']==1 and a['target_fits']==0
    assert a['GPU_process_cap_GiB']==2.75
    return r,a


def fitter_ast_audit():
    a=ast.parse((ROOT/'scripts/source_raw_score_repair_fit.py').read_text())
    b=ast.parse((ROOT/'scripts/source_mean_non_target_fit.py').read_text())
    original=next(n for n in a.body if isinstance(n,ast.FunctionDef) and n.name=='fit')
    proposed=next(n for n in b.body if isinstance(n,ast.FunctionDef) and n.name=='fit')
    class StripU(ast.NodeTransformer):
        def visit_If(self,n):
            if ast.unparse(n.test)=="logical == 'ce_kd_uniform_non_target'":return None
            return self.generic_visit(n)
    cleaned=StripU().visit(copy.deepcopy(proposed))
    assert ast.dump(original,include_attributes=False)==ast.dump(cleaned,include_attributes=False)
    return dict(original_fit_AST_equal_after_removing_only_two_U_branches=True,
        original_fitter_sha256=sha(ROOT/'scripts/source_raw_score_repair_fit.py'),
        U_fitter_sha256=sha(ROOT/'scripts/source_mean_non_target_fit.py'))


def cpu_contract(d):
    import torch
    import torch.nn.functional as F
    from source_mean_non_target_fit import uniform_non_target_probability
    torch.set_num_threads(2)
    y=torch.arange(5).repeat_interleave(5);rows=torch.arange(25)
    qlist=[];ulist=[];max_sum=0.
    for v in d:
        q=F.softmax(4*torch.from_numpy(v.copy()),dim=1);u=uniform_non_target_probability(q)
        assert torch.equal(u[rows,y],q[rows,y])
        mask=F.one_hot(y,5).bool()
        expected=((1-q[rows,y])/4)[:,None].expand_as(q)
        assert torch.equal(u[~mask],expected[~mask])
        max_sum=max(max_sum,float((u.sum(1)-1).abs().max()));qlist.append(q.numpy());ulist.append(u.numpy())
    rng=np.random.default_rng(20261220);raw=torch.tensor(rng.normal(size=(25,5)),dtype=torch.float64,requires_grad=True)
    q=F.softmax(4*torch.from_numpy(d[0].copy()).double(),dim=1);u=uniform_non_target_probability(q)
    wrong=torch.stack([torch.tensor([j for j in range(5) if j!=int(label)]) for label in y])
    perm_losses=[];z=8*(raw-raw.mean(1,keepdim=True))
    for perm in itertools.permutations(range(4)):
        qp=q.clone();qp.scatter_(1,wrong,q.gather(1,wrong)[:,perm])
        perm_losses.append(F.cross_entropy(z,y)+F.kl_div(F.log_softmax(z,dim=1),qp,reduction='batchmean'))
    average=torch.stack(perm_losses).mean()
    mean_loss=F.cross_entropy(z,y)+F.kl_div(F.log_softmax(z,dim=1),u,reduction='batchmean')
    ga=torch.autograd.grad(average,raw,retain_graph=True)[0];gu=torch.autograd.grad(mean_loss,raw)[0]
    error=float((ga-gu).abs().max());assert error<1e-12
    entropy=lambda t:-(t*t.log()).sum(1).mean()
    loss_error=float(abs(average.detach()-mean_loss.detach()-(entropy(u)-entropy(q))))
    assert loss_error<1e-12 and not torch.cuda.is_initialized()
    return dict(status='passed',source_target_rows=25600,true_class_FP32_probability_bitexact=True,
        all_non_target_FP32_values_equal=True,max_FP32_simplex_error=max_sum,
        original24permutation_gradient_vs_U_max_error=error,
        KL_constant_entropy_gap_max_error=loss_error,abstract_logits_only=True,
        no_neural_model_constructed=True,CUDA_initialized=False),np.array(qlist),np.array(ulist)


def prepare():
    start=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    req=read(CONFIG);timer(req['budget']['CPU_prepare_seconds'])
    import source_ce_kl_objective_control as common
    from resume_source_visual_relation_kd import PixelRows
    parent=ROOT/req['parent_run'];pr=ROOT/req['permuted_run']
    old=common.check(pr,full=True);common.check(parent,full=True)
    assert read(parent/'completed_research_unit_receipt.json')['status']=='completed_and_curated'
    assert read(pr/'curation.json')['status']=='independently_curated'
    with np.load(parent/'source_schedule.npz') as z:schedule={k:z[k].copy() for k in z.files}
    with np.load(parent/'support_target_directions.npz') as z:d=z[X].copy();frames=z['frames'].copy()
    assert d.shape==(1024,25,5) and d.dtype==np.float32
    schedule['teacher_directions']=d
    with np.load(parent/'source_original_schedule.npz') as z:original_indices=z['indices'].copy()
    positions=2*np.arange(512)+(frames.reshape(512,2)!=0).argmin(1)
    assert np.all(frames[positions]==0)
    np.testing.assert_array_equal(schedule['indices'][positions],original_indices)
    ast_audit=fitter_ast_audit();contract,q,u=cpu_contract(d)
    cfg=copy.deepcopy(old['config']);cfg.update(study=req['study'],date=req['date'],parent_run=req['parent_run'],permuted_run=req['permuted_run'],four_part_card=req['four_part_card'],analysis=req['analysis'])
    cfg['source'].update(conditions=[U],teacher=req['source_protocol']['teacher_target'],loss='1000*(CE8raw+KL(U(softmax4teacher)||student8raw))',score_parameterization={U:'centered_raw_ridge'},checkpoint='Final1024only;no selection')
    cfg['budget']=copy.deepcopy(req['budget']);cfg['budget']['source_stage_seconds']=3600
    pixel_smokes=[]
    for split in ['train','validation']:
        store=PixelRows(ROOT/cfg['pixel_run']/(split+'_pixels.npy'));v=store.rows([0,1]);store.close()
        assert v.shape==(2,3,224,224) and np.isfinite(v).all();pixel_smokes.append(dict(split=split,rows=2,finite=True))
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_mean_non_target_control')
    run.mkdir();(run/'source_code').mkdir();(run/'arms').mkdir()
    for n in ['source_images.json','source_tasks.json','source_original_schedule.npz']:shutil.copy2(parent/n,run/n)
    np.savez_compressed(run/'source_schedule.npz',**schedule)
    np.savez_compressed(run/'teacher_targets_CPU.npz',original_directions=d,frames=frames,original_probability=q,uniform_probability=u)
    create(run/'CPU_contract.json',dict(**contract,fitter_AST=ast_audit,data_smokes=pixel_smokes))
    sources=dict(old['source_hashes'])
    for p in [CONFIG,Path(__file__).resolve(),ROOT/'scripts/source_mean_non_target_fit.py',ROOT/'scripts/analyze_checkpointed_mean_control.py',ROOT/req['literature'],ROOT/'scripts/source_checkpointed_mean_fit.py',ROOT/'scripts/source_training_resume_state.py',ROOT/'experiments/results/source_checkpointed_mean_fit_AST_20261026.json']:sources[str(p)]=sha(p)
    for i,p in enumerate(sources):shutil.copy2(p,run/'source_code'/f'{i:02d}_{Path(p).name}')
    inputs=dict(old['input_hashes'])
    for folder,names in [(parent,['registration.json','analysis.json','scores.npz','seen_comparison_scores.npz','source_schedule.npz','support_target_directions.npz','gpu_smoke.json','completed_research_unit_receipt.json']),
                         (pr,['registration.json','analysis.json','scores.npz','source_A_scores.npy','source_raw_ce_kd_independent_crossed_permuted_non_target_record.json','curation.json',
                              'features_frozen_before_correctness.json',f'features_{P}.npy',f'source_{P}_features.npz','per_unique_query_image_counts.npz'])]:
        for n in names:inputs[str(folder/n)]=sha(folder/n)
    manifests=['source_images.json','source_tasks.json','source_original_schedule.npz','source_schedule.npz','teacher_targets_CPU.npz','CPU_contract.json']
    for n,cmd in [('git_status.txt',['git','status','--short']),('tracked_dirty.diff',['git','diff','--binary']),('pip_freeze.txt',[sys.executable,'-m','pip','freeze'])]:
        (run/n).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    create(run/'registration.json',dict(status='prepared_CPU_verified_GPU_approval_required',UTC=datetime.now(timezone.utc).isoformat(),request=req,config=cfg,
        source_hashes=sources,input_hashes=inputs,manifest_hashes={n:sha(run/n) for n in manifests},
        original_weights=old['original_weights'],baseline_features=old['baseline_features'],
        command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        Python=sys.version,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-start,
        source_validation_exposed=True,source_test_used=False,new_target_fits=0,new_method_claim=False,goal_complete=False))
    create(run/'state.json',dict(status='registered_pending_approval',source_conditions_completed=[],failures=[],no_active_GPU_job=True,new_target_fits=0))
    from analyze_source_mean_non_target_control import legacy_analysis_smoke,legacy_bootstrap_smoke
    legacy_analysis_smoke(run)
    legacy_bootstrap_smoke(run)
    create(run/'CPU_preparation_receipt.json',dict(status='passed',total_CPU_seconds=time.monotonic()-start,
        cap_seconds=req['budget']['CPU_prepare_seconds'],GPU_initialized=False,new_neural_fits=0,new_model_forwards=0))
    signal.setitimer(signal.ITIMER_REAL,0);print(str(run.relative_to(ROOT)),flush=True)


def gpu(run):
    reg,_=authorization(run)  # Refuse before importing Torch or initializing CUDA.
    import torch
    import source_ce_kl_objective_control as common
    import source_teacher_binding_recovery as binding
    import source_checkpointed_mean_fit as fitter
    cfg=binding.setup(run,'fit');state=read(run/'state.json');assert state['status']=='registered_pending_approval'
    timer(3594);start=time.monotonic();state.update(status='smoke_running',no_active_GPU_job=False);put(run/'state.json',state)
    original=torch.jit.load(reg['original_weights'],map_location='cpu').state_dict()
    store=common.PixelRows(ROOT/cfg['pixel_run']/'train_pixels.npy')
    with np.load(run/'source_schedule.npz') as z:schedule={k:z[k].copy() for k in z.files}
    qlist=[];ulist=[];mass_error=0.;sum_error=0.
    for d in schedule['teacher_directions']:
        q=torch.softmax(4*torch.from_numpy(d.copy()).cuda(),dim=1);u=fitter.uniform_non_target_probability(q)
        y=torch.arange(5,device='cuda').repeat_interleave(5);rows=torch.arange(25,device='cuda')
        assert torch.equal(u[rows,y],q[rows,y]);sum_error=max(sum_error,float((u.sum(1)-1).abs().max()))
        qlist.append(q.cpu().numpy());ulist.append(u.cpu().numpy())
    np.savez_compressed(run/'teacher_targets_GPU.npz',original_probability=np.array(qlist),uniform_probability=np.array(ulist))
    with np.load(run/'teacher_targets_CPU.npz') as z:
        max_error=max(float(abs(z['original_probability']-qlist).max()),float(abs(z['uniform_probability']-ulist).max()))
    assert max_error<=3e-7
    create(run/'GPU_target_invariants.json',dict(status='passed',rows=25600,true_class_FP32_probability_bitexact=True,
        CPU_GPU_probability_max_error=max_error,FP32_simplex_max_error=sum_error,direct_probability_construction=True,
        target_GPU_arrays_sha256=sha(run/'teacher_targets_GPU.npz'),target_query_labels_used=False))
    del qlist,ulist,q,u;common.clear_cpu();torch.cuda.empty_cache()
    model,params=common.new_model(original,cfg['source']['model_seed'],['object']*5,run/'model_build.log')
    actual=common.encode(model,params,store.rows(list(range(10))))
    with np.load(reg['baseline_features']) as z:np.testing.assert_array_equal(actual,z['train_X'][:10])
    del model,params,actual;common.clear_cpu();torch.cuda.empty_cache()
    cp=common.canonical.checkpoint_smoke(run,original,store.rows([0,1]),None)
    folder=run/'arms'/'X_two_update_replay';folder.mkdir()
    weights,r,adapter=fitter.fit(folder,cfg,original,'raw_ce_kd_real',store,schedule,smoke=True)
    ref=next(v for v in read(ROOT/cfg['parent_run']/'gpu_smoke.json')['all_three_conditions'] if v['condition']==X)
    for k in ['losses','label_losses','teacher_losses','gradient_norms']:np.testing.assert_array_equal(r[k],ref[k][:2])
    assert r['delta_records']==ref['delta_records'];del weights,adapter;common.clear_cpu();torch.cuda.empty_cache()
    folder=run/'arms'/'U_two_update_smoke';folder.mkdir()
    weights,r,adapter=fitter.fit(folder,cfg,original,U,store,schedule,smoke=True)
    assert r['successful_optimizer_steps_range']==[2,2] and r['frozen_parameters_exact'] and r['merged_feature_bitexact']
    del weights,adapter;common.clear_cpu();torch.cuda.empty_cache()
    create(run/'gpu_smoke.json',dict(status='passed',baseline_first10features_bitexact=True,
        original_X_two_update_losses_gradients_deltas_bitexact=True,U_smoke=r,checkpoint_smoke=cp))
    state['status']='source_running';put(run/'state.json',state)
    weights,r,_=fitter.fit(run,cfg,original,U,store,schedule,smoke=False,
        checkpoint_binding=dict(initial_CLIP_sha256=sha(reg['original_weights']),
            source_schedule_sha256=sha(run/'source_schedule.npz'),
            scientific_fitter_sha256=sha(ROOT/'scripts/source_mean_non_target_fit.py')),checkpoint_every=128)
    assert r['successful_optimizer_steps_range']==[1024,1024]
    del weights;store.close();common.clear_cpu();torch.cuda.empty_cache()
    state.update(status='source_complete',source_conditions_completed=[U],no_active_GPU_job=False);put(run/'state.json',state)
    binding.extract(run)
    state=read(run/'state.json');state.update(GPU_worker_seconds=time.monotonic()-start);put(run/'state.json',state)
    signal.setitimer(signal.ITIMER_REAL,0)


def terminate(child):
    if child.poll() is not None:return
    try:os.killpg(child.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:child.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        child.wait()


def supervise(run):
    reg,_=authorization(run)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='5'
    assert read(run/'state.json')['status']=='registered_pending_approval' and not (run/'process.json').exists()
    timer(60);check(run,full=True);signal.setitimer(signal.ITIMER_REAL,0)
    command=[sys.executable,str(Path(__file__).resolve()),'gpu','--run',str(run.relative_to(ROOT))]
    start=time.monotonic()
    with (run/'gpu_stdout.log').open('x') as log:
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        rec=dict(status='running',supervisor_pid=os.getpid(),child_pid=child.pid,command=command,
            started_unix=time.time(),GPU_cap_seconds=3600,peak_child_RSS_bytes=0,peak_observed_GPU_MiB=0)
        put(run/'process.json',rec);tick=0
        try:
            while child.poll() is None:
                try:
                    lines=Path(f'/proc/{child.pid}/status').read_text().splitlines()
                    rss=int(next(x for x in lines if x.startswith('VmRSS:')).split()[1])*1024
                    rec['peak_child_RSS_bytes']=max(rec['peak_child_RSS_bytes'],rss)
                    if rss>6*1024**3:rec['resource_violation']='host_RSS'
                    if time.monotonic()-start>=3594:rec['resource_violation']='wall_time'
                    if tick%5==0:
                        raw=subprocess.check_output(['nvidia-smi','--id=5','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=3)
                        for row in raw.splitlines():
                            pid,used=row.split(',')
                            if int(pid)==child.pid:
                                rec['peak_observed_GPU_MiB']=max(rec['peak_observed_GPU_MiB'],int(used))
                                if int(used)>2816:rec['resource_violation']='GPU_memory'
                        put(run/'process.json',rec)
                    if 'resource_violation' in rec:terminate(child)
                except (FileNotFoundError,StopIteration):pass
                tick+=1;time.sleep(1)
        except BaseException as exc:
            rec['monitor_error']=dict(type=type(exc).__name__,message=str(exc));terminate(child)
        rec.update(status='completed' if child.returncode==0 and 'monitor_error' not in rec else 'failed',exit_code=child.returncode,wall_seconds=time.monotonic()-start)
        put(run/'process.json',rec)
    state=read(run/'state.json');state['no_active_GPU_job']=True
    if rec['status']!='completed':state['status']='technical_or_resource_failure';state['failures'].append(rec)
    put(run/'state.json',state)
    assert rec['status']=='completed' and rec['wall_seconds']<=3600,'Preserve prefix,no automatic retry or analysis'
    env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']='';env.pop('LD_LIBRARY_PATH',None)
    stages=[]
    for stage in ['analyze','audit']:
        start=time.monotonic();command=[sys.executable,str(ROOT/'scripts/analyze_checkpointed_mean_control.py'),stage,'--run',str(run.relative_to(ROOT))]
        with (run/f'{stage}_stdout.log').open('x') as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env,timeout=180)
        stages.append(dict(name=stage,exit_code=result.returncode,wall_seconds=time.monotonic()-start,log_sha256=sha(run/f'{stage}_stdout.log')))
        put(run/'postprocess.json',dict(stages=stages,status='running' if stage=='analyze' else 'finished'))
        assert result.returncode==0,stage
    print(dict(status='GPU_and_CPU_stages_complete',GPU_seconds=rec['wall_seconds']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','gpu','supervise']);p.add_argument('--run');a=p.parse_args()
    if a.stage=='prepare':prepare()
    elif a.stage=='gpu':gpu(ROOT/a.run)
    else:supervise(ROOT/a.run)
