"""Fixed source controls through the unchanged imported joint adaptation program."""
import argparse
import contextlib
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np

from source_visual_relation_kd import ROOT, read, write, sha, timer, digest_array, new_model, encode
from resume_source_visual_relation_kd import PixelRows, clear_cpu, fit_one

CONFIG = ROOT / 'experiments/configs/source_identity_target_transfer.json'


def prepare():
    import torch
    import compare_adaptation as base
    from clip.model import build_model
    from coop_lora_trainer import CustomCLIP
    from loralib.utils import apply_lora
    from run_support_seed_diagnostic import parameter_hash
    from PIL import Image
    from data.datamgr import TransformLoader
    begin = time.monotonic(); cfg = read(CONFIG); timer(cfg['budget']['CPU_prepare_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(2)
    parent = ROOT / cfg['pixel_run']; prior = read(parent / 'registration.json')
    assert sha(ROOT / cfg['weights']) == cfg['weights_sha256']
    assert sha(parent / 'target_pixels.npy') == prior['pixel_file_hashes']['target_pixels.npy']
    for f in ['target_images.json', 'tasks.json']:
        assert sha(parent / f) == prior['manifest_hashes'][f]
    tasks = read(parent / 'tasks.json')
    tasks.sort(key=lambda t: (t['episode_id'], cfg['datasets'].index(t['dataset'])))
    assert len(tasks) == 80
    assert {(t['dataset'], t['episode_id']) for t in tasks} == {(d,e) for d in cfg['datasets'] for e in cfg['target']['episode_ids']}
    images = read(parent / 'target_images.json'); used = {k for t in tasks for k in t['image_keys']}
    assert used == set(images)
    inputs = {str(parent/f):sha(parent/f) for f in ['registration.json','tasks.json','target_images.json','target_pixels.npy']}
    inputs[str(ROOT/cfg['weights'])] = cfg['weights_sha256']
    for k, im in images.items():
        assert sha(im['path']) == im['sha256'], k
    store = PixelRows(parent / 'target_pixels.npy'); decoded = 0
    transform = TransformLoader(224).get_composed_transform(aug=False)
    for t in tasks:
        keys = t['image_keys']; assert len(keys) == len(set(keys)) == 100
        assert len(t['assignments']['support']) == len(t['assignments']['query']) == 5
        assert sum(t['assignments']['support'],[]) + sum(t['assignments']['query'],[]) == [images[k]['image_id'] for k in keys]
        ix = ROOT/'datasets'/t['disk']/'novel.json'; idx = read(ix); inputs[str(ix)] = sha(ix)
        for i,k in enumerate(keys):
            c = i//5 if i<25 else (i-25)//15
            assert idx['image_labels'][images[k]['image_id']] == t['assignments']['class_ids'][c]
        assert sha(t['cached']['output']) == t['cached']['output_sha256']
        inputs[t['cached']['output']] = t['cached']['output_sha256']
        pixels = store.rows([images[k]['row'] for k in keys])
        for k,x in zip(keys,pixels): assert digest_array(x) == images[k]['pixel_sha256']
        if t['episode_id'] == 0:
            for k,x in zip(keys,pixels):
                with Image.open(images[k]['path']) as im: a = transform(im.convert('RGB')).numpy()
                np.testing.assert_array_equal(x,a); decoded += 1
        del pixels
    store.close()
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_identity_target_transfer')
    run.mkdir(); (run/'source_code').mkdir(); (run/'outputs').mkdir(); (run/'adapters').mkdir()
    original = torch.jit.load(str(ROOT/cfg['weights']), map_location='cpu').state_dict()
    expected = {f'visual.transformer.resblocks.{i}.attn.in_proj_weight' for i in range(12)}
    source_checks = []
    for label,item in cfg['conditions'].items():
        sp = ROOT/item['run']; name = item['name']; record_path = sp/f'source_{name}_record.json'
        record = read(record_path); receipt = sp/'completed_research_unit_receipt.json'
        assert read(receipt)['status'] == 'completed_and_curated'
        assert record['steps'] == 1024 and record['successful_optimizer_steps_range'] == [1024,1024]
        assert record['frozen_parameters_exact'] and record['merged_feature_bitexact'] and not record['target_images_passed']
        checkpoint = sp/f'source_{name}_canonical.pt'
        assert sha(checkpoint) == record['output_hashes'][checkpoint.name]
        for p in [record_path,receipt,checkpoint]: inputs[str(p)] = sha(p)
        state = torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert state.keys() == original.keys()
        changed = []
        for k,v in original.items():
            assert state[k].shape == v.shape and state[k].dtype == v.dtype
            assert bool(torch.isfinite(state[k]).all())
            if not torch.equal(state[k],v): changed.append(k)
        assert set(changed) == expected
        seeds = []
        for t in (q for q in tasks if q['episode_id']==0):
            base.set_seed(t['initialization_seed']); params=base.baseline_options(5)
            with (run/'cpu_build.log').open('a') as log,contextlib.redirect_stdout(log):
                backbone=build_model(copy.deepcopy(state)); apply_lora(params,backbone)
                model=CustomCLIP(params,t['class_names'],backbone,params).train()
            initial=base.snapshot(model); names=[n for n in initial if base.adaptation_group(n) is not None]
            h=parameter_hash(initial,names); assert h==t['cached']['initial_adapters_sha256'] and len(names)==145
            seeds.append(dict(task_id=t['task_id'],initial_adapters_sha256=h))
            del model,backbone,initial;clear_cpu()
        source_checks.append(dict(condition=label,checkpoint=str(checkpoint),sha256=sha(checkpoint),changed_only_visual_qkv=changed,original_target_seed_checks=seeds))
        del state;clear_cpu()
    del original;clear_cpu()
    files = [CONFIG,Path(__file__),ROOT/'scripts/source_identity_target_analysis.py',ROOT/'scripts/curate_source_identity_target.py',
             ROOT/'scripts/resume_source_visual_relation_kd.py',ROOT/'scripts/source_visual_relation_kd.py',ROOT/'scripts/compare_adaptation.py',
             ROOT/'scripts/run_support_seed_diagnostic.py',ROOT/'scripts/run_observer_readout_match.py',ROOT/'docs/EXPERIMENT_RULES.md']
    files += [ROOT/'clip_baseline'/f for f in ['coop_lora_trainer.py','clip/model.py','loralib/layers.py','loralib/utils.py','data/datamgr.py','options/options_coop_lora.py']]
    for i,p in enumerate(files): shutil.copy2(p,run/'source_code'/f'{i:02d}_{p.name}')
    for f,cmd in [('git_status.txt',['git','status','--short']),('tracked_dirty.diff',['git','diff','--binary'])]:
        (run/f).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'tasks.json',tasks)
    write(run/'preflight.json',dict(status='passed',raw_image_hashes_checked=len(images),pixel_occurrences_checked=8000,raw_decodes_bitexact=decoded,
        source_checkpoints=source_checks,target_outcomes_opened=False,GPU_seconds=0))
    write(run/'registration.json',dict(status='registered_before_target_GPU',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
        source_hashes={str(p):sha(p) for p in files},input_hashes=inputs,manifest_hashes={f:sha(run/f) for f in ['tasks.json','preflight.json']},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),command=[sys.executable,*sys.argv],
        python=sys.version,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-begin,old_target_development=True,
        no_query_label_fitting=True,no_source_checkpoint_selection=True,independent_confirmation=False))
    write(run/'state.json',dict(status='registered',target_fits_completed=0,baseline_replays_completed=0,failures=[],GPU_seconds=0,no_active_GPU_job=True))
    signal.setitimer(signal.ITIMER_REAL,0); print(str(run.relative_to(ROOT)),flush=True)


def check(run,full=False):
    r=read(run/'registration.json')
    for p,h in r['source_hashes'].items(): assert sha(p)==h,p
    for p,h in r['manifest_hashes'].items(): assert sha(run/p)==h,p
    if full:
        for p,h in r['input_hashes'].items(): assert sha(p)==h,p
    return r


def gpu(run):
    import torch
    cfg=check(run,full=True)['config']; state=read(run/'state.json'); assert state['status']=='registered'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(cfg['budget']['GPU_physical_index'])
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(cfg['budget']['GPU_memory_GiB']*1024**3/torch.cuda.get_device_properties(0).total_memory)
    free,_=torch.cuda.mem_get_info();assert free>=cfg['budget']['minimum_free_GiB']*1024**3
    write(run/'environment.json',dict(command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,torch=torch.__version__,CUDA=torch.version.cuda,
        GPU=torch.cuda.get_device_name(),visible=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free,matmul_tf32=False,cudnn_tf32=True))
    (run/'pip_freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    (run/'nvidia_smi_start.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    start=time.monotonic();timer(cfg['budget']['GPU_total_seconds'])
    state.update(status='smoke_running',no_active_GPU_job=False);write(run/'state.json',state)
    original=torch.jit.load(str(ROOT/cfg['weights']),map_location='cpu').state_dict()
    weights={c:torch.load(ROOT/x['run']/f"source_{x['name']}_canonical.pt",map_location='cpu',weights_only=True) for c,x in cfg['conditions'].items()}
    parent=ROOT/cfg['pixel_run'];store=PixelRows(parent/'target_pixels.npy');images=read(parent/'target_images.json');tasks=read(run/'tasks.json')
    first=tasks[0];pix=store.rows([images[k]['row'] for k in first['image_keys'][:10]])
    forwards=[]
    for c,w in weights.items():
        model,params=new_model(w,first['initialization_seed'],first['class_names'],run/'gpu_forward_build.log')
        f=encode(model,params,pix);np.testing.assert_array_equal(f,encode(model,params,pix));assert np.isfinite(f).all()
        forwards.append(dict(condition=c,repeated_forward_bitexact=True,finite=True))
        del model,params,f;clear_cpu();torch.cuda.empty_cache()
    del pix
    replays=[]
    for task in (t for t in tasks if t['episode_id']==0):
        pixels=store.rows([images[k]['row'] for k in task['image_keys']])
        record=fit_one(run,task,'baseline_replay',original,pixels,cfg)
        with np.load(run/record['output']) as z,np.load(task['cached']['output']) as old:
            for a,b in [('frozen_features','frozen_F'),('initial_logits','initial_logits'),('joint_logits','native_logits'),('joint_features','adapted_F')]:
                np.testing.assert_array_equal(z[a],old[b])
        record.update(technical_resume=False,source_delta_baked_into_base=False,baseline_all_four_outputs_bitexact=True)
        replays.append(record);write(run/'baseline_records.json',replays)
        state.update(baseline_replays_completed=len(replays),GPU_seconds=time.monotonic()-start);write(run/'state.json',state)
        del pixels;clear_cpu()
    write(run/'gpu_smoke.json',dict(status='passed',source_checkpoint_forwards=forwards,baseline_replays=4,all_four_baseline_arrays_bitexact=True,seconds=time.monotonic()-start))
    del original;clear_cpu()
    records=[];state.update(status='target_running');write(run/'state.json',state)
    for task in tasks:
        pixels=store.rows([images[k]['row'] for k in task['image_keys']])
        for k,x in zip(task['image_keys'],pixels): assert digest_array(x)==images[k]['pixel_sha256']
        for c in cfg['conditions']:
            rec=fit_one(run,task,c,weights[c],pixels,cfg)
            rec.update(technical_resume=False,implementation='Unchanged existing fit_one, reused for a fresh registered run',source_checkpoint=cfg['conditions'][c],source_final_step=1024)
            records.append(rec);write(run/'target_records.json',records)
            state.update(target_fits_completed=len(records),GPU_seconds=time.monotonic()-start);write(run/'state.json',state)
        del pixels;clear_cpu()
    store.close();check(run);assert len(records)==240
    state.update(status='gpu_complete',GPU_seconds=time.monotonic()-start,no_active_GPU_job=True);write(run/'state.json',state)
    signal.setitimer(signal.ITIMER_REAL,0);print(dict(status='gpu_complete',fits=240,seconds=state['GPU_seconds']),flush=True)


def supervise(run):
    cfg=check(run)['config'];assert read(run/'state.json')['status']=='registered'
    start=time.monotonic();cmd=[sys.executable,str(Path(__file__).resolve()),'gpu','--run',str(run.relative_to(ROOT))]
    with (run/'gpu_stdout.log').open('x') as log:
        child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        rec=dict(status='running',supervisor_pid=os.getpid(),child_pid=child.pid,command=cmd,started_unix=time.time(),peak_child_RSS_bytes=0,peak_observed_GPU_MiB=0)
        write(run/'process.json',rec);print(dict(worker_started=child.pid,cap_seconds=cfg['budget']['GPU_total_seconds']),flush=True)
        tick=0
        while child.poll() is None:
            try:
                txt=Path(f'/proc/{child.pid}/status').read_text();rss=int(next(x.split()[1] for x in txt.splitlines() if x.startswith('VmRSS:')))*1024
                rec['peak_child_RSS_bytes']=max(rec['peak_child_RSS_bytes'],rss)
                if rss>cfg['budget']['host_RSS_GiB']*1024**3:rec['resource_violation']='host_RSS'
                if time.monotonic()-start>=cfg['budget']['GPU_total_seconds']:rec['resource_violation']='wall_time'
                if tick%5==0:
                    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
                    for line in raw.splitlines():
                        p,m=[a.strip() for a in line.split(',')]
                        if int(p)==child.pid:
                            rec['peak_observed_GPU_MiB']=max(rec['peak_observed_GPU_MiB'],int(m))
                            if int(m)>cfg['budget']['user_GPU_upper_bound_GiB']*1024:rec['resource_violation']='GPU_memory'
                    write(run/'process.json',rec)
                if 'resource_violation' in rec:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=5)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            except FileNotFoundError:pass
            tick+=1;time.sleep(2)
        rec.update(status='completed' if child.returncode==0 else 'failed',exit_code=child.returncode,wall_seconds=time.monotonic()-start)
        write(run/'process.json',rec)
        s=read(run/'state.json');s['GPU_seconds']=rec['wall_seconds'];s['no_active_GPU_job']=True
        if child.returncode:
            s['status']='gpu_failed';s['failures'].append(dict(type='terminal',exit_code=child.returncode,resource_violation=rec.get('resource_violation')))
        write(run/'state.json',s);print(rec,flush=True);sys.exit(0 if child.returncode==0 else 1)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','gpu','supervise']);ap.add_argument('--run');args=ap.parse_args()
    if args.stage=='prepare':prepare();return
    run=ROOT/args.run
    if args.stage=='supervise':supervise(run);return
    try:gpu(run)
    except BaseException as e:
        s=read(run/'state.json');s.update(status='gpu_failed',no_active_GPU_job=True)
        s['failures'].append(dict(type=type(e).__name__,message=str(e),UTC=datetime.now(timezone.utc).isoformat()));write(run/'state.json',s);raise


if __name__=='__main__':main()
