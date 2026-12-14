"""Source-only fixed objective control, bounded GPU worker and frozen-score analysis."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np

import source_ce_kl_fit as training
import canonical_source_task_direction_kd as canonical
import source_task_direction_kd as core
from resume_source_visual_relation_kd import PixelRows,clear_cpu
from source_visual_relation_kd import new_model,encode

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/source_ce_kl_objective_control.json'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def put(p,v):
    p=Path(p);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def create(p,v):
    assert not Path(p).exists(),p
    put(p,v)
def timer(seconds):
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('registered CPU cap')))
    signal.setitimer(signal.ITIMER_REAL,seconds)
def check(run,full=False):
    r=read(run/'registration.json')
    for p,h in r['source_hashes'].items():assert sha(p)==h,p
    for p,h in r['manifest_hashes'].items():assert sha(run/p)==h,p
    if full:
        for p,h in r['input_hashes'].items():assert sha(p)==h,p
    return r
def unit(z):
    z=z-z.mean(1,keepdims=True)
    n=np.linalg.norm(z,axis=1,keepdims=True);assert (n>1e-12).all()
    return z/n

def objective_smoke():
    import torch
    import torch.nn.functional as F
    rng=np.random.default_rng(20261104)
    raw=torch.tensor(rng.normal(size=(25,5)),dtype=torch.float64,requires_grad=True)
    centered=raw-raw.mean(1,keepdim=True);z=4*centered/centered.norm(dim=1,keepdim=True)
    t=torch.tensor(unit(rng.normal(size=(25,5))),dtype=torch.float64)
    pt=(4*t).softmax(1);y=torch.arange(5).repeat_interleave(5)
    direct=F.cross_entropy(z,y)+F.kl_div(z.log_softmax(1),pt,reduction='batchmean')
    mix=(torch.eye(5,dtype=torch.float64)[y]+pt)/2
    entropy=-(pt*pt.log()).sum(1).mean()
    equivalent=-2*(mix*z.log_softmax(1)).sum(1).mean()-entropy
    g1=torch.autograd.grad(direct,raw,retain_graph=True)[0];g2=torch.autograd.grad(equivalent,raw)[0]
    torch.testing.assert_close(direct,equivalent,atol=1e-14,rtol=1e-14)
    torch.testing.assert_close(g1,g2,atol=1e-14,rtol=1e-14)
    p=np.concatenate([np.roll(np.arange(5*c,5*c+5),1) for c in range(5)])
    np.testing.assert_array_equal(y.numpy()[p],y.numpy())
    np.testing.assert_array_equal(np.sort(pt.numpy().reshape(5,5,5),axis=1),np.sort(pt.numpy()[p].reshape(5,5,5),axis=1))
    return dict(status='passed',CE_KL_softtarget_identity=True,gradient_max_error=float((g1-g2).abs().max()),
                shuffle_preserves_source_labels_and_perclass_probabilities=True)

def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    started=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_seconds'])
    parent=ROOT/cfg['parent_run'];old=read(parent/'registration.json')
    assert read(parent/'completed_research_unit_receipt.json')['status'].startswith('completed')
    for p,h in old['source_hashes'].items():assert sha(p)==h,p
    for k in ['steps','schedule_seed','derangement_seed','model_seed','dropout_seed','lr','weight_decay']:
        assert cfg['source'][k]==old['config']['source'][k],k
    pixel=ROOT/cfg['pixel_run'];pcfg=read(pixel/'registration.json')['config']
    source_features=ROOT/pcfg['source_run']/'source_features.npz'
    weights=ROOT/pcfg['weights']
    data_paths=[pixel/'train_pixels.npy',pixel/'validation_pixels.npy',source_features,weights,
                parent/'source_schedule.npz',parent/'source_images.json',parent/'source_scores.npz',parent/'source_analysis.json',
                parent/'registration.json',parent/'completed_research_unit_receipt.json',
                ROOT/cfg['source_teacher_run']/'tasks.json',ROOT/cfg['evidence']]
    hashes={str(p):sha(p) for p in data_paths}
    for p in [pixel/'train_pixels.npy',pixel/'validation_pixels.npy',weights]:
        assert old['input_hashes'][str(p)]==hashes[str(p)],p
    with np.load(parent/'source_schedule.npz') as z:
        assert z['indices'].shape==(512,50) and z['teacher_directions'].shape==(512,25,5)
        assert np.isfinite(z['teacher_directions']).all()
        np.testing.assert_allclose(np.linalg.norm(z['teacher_directions'],axis=2),1,atol=1e-6,rtol=0)
        for p in z['permutations']:
            assert np.array_equal(np.repeat(np.arange(5),5)[p],np.repeat(np.arange(5),5))
            assert np.all(p!=np.arange(25))
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_ce_kl_objective_control');run.mkdir();(run/'source_code').mkdir()
    for name in ['source_schedule.npz','source_images.json']:shutil.copy2(parent/name,run/name)
    shutil.copy2(ROOT/cfg['source_teacher_run']/'tasks.json',run/'source_tasks.json')
    create(run/'math_smoke.json',objective_smoke())
    sources=dict(old['source_hashes'])
    for p in [CONFIG,Path(__file__),Path(training.__file__).resolve()]:sources[str(p)]=sha(p)
    for i,p in enumerate(sources):shutil.copy2(p,run/'source_code'/f'{i:02d}_{Path(p).name}')
    for name,cmd in [('git_status.txt',['git','status','--short']),('tracked_dirty.diff',['git','diff','--binary'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    create(run/'registration.json',dict(status='registered_before_new_source_outputs',UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg,source_hashes=sources,input_hashes=hashes,
        manifest_hashes={f:sha(run/f) for f in ['source_schedule.npz','source_images.json','source_tasks.json','math_smoke.json']},
        original_weights=str(weights),baseline_features=str(source_features),
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),command=[sys.executable,*sys.argv],
        python=sys.version,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-started,
        scope='Objective-form source control only;unit taskscore staysfixed. Not a new method or complete standardKDrecipe. ImportedCoOp+visual/textLoRA+SDRbaseline remainsunchanged;SDRoff. No targetimages/querylabels used.',
        source_validation_exposed=True,new_method_claim=False,goal_complete=False))
    create(run/'state.json',dict(status='registered',source_conditions_completed=[],target_fits_completed=0,
                                failures=[],GPU_seconds=0,no_active_GPU_job=True))
    signal.setitimer(signal.ITIMER_REAL,0)
    print(str(run.relative_to(ROOT)),flush=True)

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
    smokes=[]
    for c in cfg['source']['conditions']:
        weights,rec,adapter=training.fit(run,cfg,original,c,store,schedule,smoke=True)
        assert len(rec['losses'])==2 and rec['merged_feature_bitexact'] and rec['frozen_parameters_exact']
        expected=np.array(rec['label_losses'])+(0 if c=='ce_labels' else np.array(rec['teacher_losses']))
        np.testing.assert_allclose(rec['losses'],expected,atol=1e-7,rtol=1e-6)
        smokes.append(rec);del weights,adapter;clear_cpu();torch.cuda.empty_cache()
    create(run/'gpu_smoke.json',dict(status='passed',baseline_first10features_bitexact=True,FP32_checkpoint=cp,
        all_three_conditions=smokes,target_images_passed=False,target_query_labels_passed=False,seconds=time.monotonic()-started))
    state['status']='source_running';put(run/'state.json',state)
    for c in cfg['source']['conditions']:
        weights,rec,_=training.fit(run,cfg,original,c,store,schedule)
        assert rec['steps']==512 and rec['successful_optimizer_steps_range']==[512,512]
        del weights;clear_cpu();torch.cuda.empty_cache()
        state['source_conditions_completed'].append(c);state['GPU_seconds']=time.monotonic()-started;put(run/'state.json',state)
    store.close();state.update(status='source_complete',GPU_seconds=time.monotonic()-started,no_active_GPU_job=True);put(run/'state.json',state)
    print(dict(status='source_complete',conditions=state['source_conditions_completed'],seconds=state['GPU_seconds']),flush=True)

def analyze(run):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    started=time.monotonic();cfg=check(run,full=True)['config'];timer(cfg['budget']['CPU_analysis_seconds'])
    assert read(run/'state.json')['status']=='source_complete'
    assert read(run/'process.json')['status']=='completed' and not (run/'analysis.json').exists()
    parent=ROOT/cfg['parent_run'];old=read(parent/'source_analysis.json')
    oldrows={r['task_id']:r for r in old['rows']};tasks=read(run/'source_tasks.json');scores={};features={};audits=0
    with np.load(parent/'source_scores.npz') as z:
        for k in z.files:scores[k]=z[k].copy()
    for c in cfg['source']['conditions']:
        rec=read(run/f'source_{c}_record.json');assert rec['steps']==512 and rec['frozen_parameters_exact'] and rec['merged_feature_bitexact']
        for p,h in rec['output_hashes'].items():assert sha(run/p)==h,p
        with np.load(run/f'source_{c}_features.npz') as z:features[c]={sp:z[sp].copy() for sp in ['train','validation']}
    from audit_source_task_direction_kd import primal
    maxerror=0.
    for task in tasks:
        ids=task['assignments']['rows'];sp=task['split'];tid=task['task_id']
        for c,b in features.items():
            value=core.task_numpy(b[sp][ids]);independent=primal(b[sp][ids]);audits+=1
            maxerror=max(maxerror,float(np.max(abs(value-independent))))
            np.testing.assert_allclose(value,independent,atol=1e-9,rtol=0)
            np.testing.assert_array_equal(value.argmax(1),independent.argmax(1));scores[tid+'__'+c]=value
    assert audits==672
    np.savez_compressed(run/'source_scores.npz',**scores)
    create(run/'scores_frozen_before_correctness_join.json',dict(source_task_functions=len(tasks),score_arrays=len(scores),
        source_scores_sha256=sha(run/'source_scores.npz'),new_source_query_outcomes_opened=False,target_outputs_opened=False))
    names=list(old['summary']['validation']['correct'])+cfg['source']['conditions'];truth=np.repeat(np.arange(5),5);rows=[];legacy_checks=0
    for task in tasks:
        tid=task['task_id'];z={m:scores[tid+'__'+m] for m in names};u={m:unit(a) for m,a in z.items()}
        good={m:s.argmax(1)==truth for m,s in z.items()};b,t=good['baseline'],good['Qwen']
        counts={m:int(v.sum()) for m,v in good.items()};mse={m:float(np.mean((s-u['Qwen'])**2)) for m,s in u.items()}
        for m in old['summary']['validation']['correct']:
            assert counts[m]==oldrows[tid]['counts'][m]
            assert abs(mse[m]-oldrows[tid]['teacher_direction_MSE'][m])<1e-13;legacy_checks+=1
        cohorts={'B'+str(a)+'_T'+str(c):{'n':int(((b==a)&(t==c)).sum()),
            'correct':{m:int((v&(b==a)&(t==c)).sum()) for m,v in good.items()}}
            for a in [0,1] for c in [0,1]}
        rows.append(dict(task_id=tid,split=task['split'],focal_class=task['focal_class'],nquery=25,counts=counts,
            teacher_direction_MSE=mse,cohorts=cohorts,
            corrects_baseline={m:int((~b&v).sum()) for m,v in good.items()},breaks_baseline={m:int((b&~v).sum()) for m,v in good.items()},
            pairs={ref:dict(wins=int((good['ce_kd_real']&~good[ref]).sum()),losses=int((~good['ce_kd_real']&good[ref]).sum()))
                   for ref in ['ce_labels','ce_kd_shuffle','shared_label_teacher','labels']}))
    assert legacy_checks==1568
    summary={};rng=np.random.default_rng(20261104)
    for sp in ['train','validation']:
        rr=[r for r in rows if r['split']==sp];focal=sorted({r['focal_class'] for r in rr})
        block=np.array([[np.mean([r['counts'][m]/25 for r in rr if r['focal_class']==c]) for m in names] for c in focal])
        draws=rng.integers(len(focal),size=(4000,len(focal)));samples=100*block[draws].mean(1)
        primary={}
        real=names.index('ce_kd_real')
        for ref in ['ce_labels','ce_kd_shuffle']:
            ri=names.index(ref);deltas=samples[:,real]-samples[:,ri]
            scalar=np.array([100*np.mean([block[i,real]-block[i,ri] for i in draw]) for draw in draws])
            np.testing.assert_allclose(deltas,scalar,atol=1e-12,rtol=0)
            primary['ce_kd_real_minus_'+ref]=dict(mean_pp=float(100*(block[:,real]-block[:,ri]).mean()),
                descriptive_97_5CI_pp=np.quantile(deltas,[.0125,.9875]).tolist())
        counts={m:sum(r['counts'][m] for r in rr) for m in names}
        summary[sp]=dict(tasks=len(rr),focal_classes=len(focal),query_allocations=25*len(rr),correct=counts,
            accuracy_percent={m:100*v/(25*len(rr)) for m,v in counts.items()},
            descriptive_accuracy95CI_percent={m:np.quantile(samples[:,i],[.025,.975]).tolist() for i,m in enumerate(names)},
            teacher_direction_MSE={m:float(np.mean([r['teacher_direction_MSE'][m] for r in rr])) for m in names},
            teacher_only_correct={m:sum(r['cohorts']['B0_T1']['correct'][m] for r in rr) for m in names},
            corrects_baseline={m:sum(r['corrects_baseline'][m] for r in rr) for m in names},
            breaks_baseline={m:sum(r['breaks_baseline'][m] for r in rr) for m in names},primary=primary)
    out=dict(status='completed_source_only_objective_control_and_primal_scalar_audits',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)),summary=summary,rows=rows,independent_primal_solutions=audits,max_primal_dual_error=maxerror,
        legacy_count_MSE_replays=legacy_checks,both_primary_intervals_scalar_replayed=True,
        registration_sha256=sha(run/'registration.json'),CPU_seconds=time.monotonic()-started,
        new_target_fits=0,new_teacher_forwards=0,independent_confirmation=False,new_method_claim=False,goal_complete=False)
    create(run/'analysis.json',out)
    create(ROOT/'experiments/results/source_ce_kl_objective_control_20261024.json',{k:v for k,v in out.items() if k!='rows'})
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(status=out['status'],validation=summary['validation'],CPU_seconds=out['CPU_seconds']),ensure_ascii=False),flush=True)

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
