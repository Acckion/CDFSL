"""Fixed-state input intervention; no training, no outcome-based probe selection."""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import torch
from torchvision.transforms import functional as VF

from response_target_qualification import ROOT, read, write, sha, npdata, probability, unit
from teacher_contrast_replication import mask_view
from multiimage_support import geometry
from resolution_information import MEAN, STD
from run_kd_readout_replication import timer

CONFIG = ROOT/'experiments/configs/response_crossed_probe.json'


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def clip_tensor(images):
    x = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).contiguous().float().div(255)
    return VF.normalize(x, MEAN, STD)


def reconstruct(image, record):
    return np.stack([mask_view(image, record[k], a, np.asarray(record['mean'], np.float32))
                     for k, a in zip(['high', 'low'], record['alphas'])])


def order(tid, split, rows, seed):
    return sorted(rows, key=lambda i: hashlib.sha256(f'{seed}:{tid}:{split}:{i}'.encode()).digest())


def relative(values):
    return float((max(values)-min(values))/max(max(values), 1e-30))


def crossed_images(images, records, p, cfg):
    """Return recipient x own/cross template x high/low, with fixed raw energy."""
    full = np.stack([[np.stack([mask_view(image, r[k], 1., image.astype(float).mean((0, 1)).astype(np.float32))
                               for k in ['high', 'low']]) for r in records] for image in images])
    energy = ((full.astype(float)-images[:, None, None])**2).sum((-1, -2, -3))
    own = [reconstruct(image, r) for image, r in zip(images, records)]
    archived_energy = np.array([((v.astype(float)-im)**2).sum((1, 2, 3)) for v, im in zip(own, images)])
    common = cfg['common_fraction']*min(float(energy.min()), float(archived_energy.min()))
    audit = dict(common_raw_energy=common, full_raw_energy=energy.tolist(), archived_raw_energy=archived_energy.tolist())
    if common <= 0 or common/archived_energy.max() < cfg['minimum_fraction_of_archived_own_energy']:
        return None, dict(**audit, eligible=False, reason='zero_or_excessively_reduced_energy')
    views = np.empty_like(full)
    alphas = np.sqrt(common/energy)
    for i, image in enumerate(images):
        mean = image.astype(float).mean((0, 1)).astype(np.float32)
        for j, r in enumerate(records):
            for k, key in enumerate(['high', 'low']):
                views[i, j, k] = mask_view(image, r[key], alphas[i, j, k], mean)
                mask = np.zeros((224, 224), bool)
                for pos in r[key]:
                    row, col = divmod(pos, 7); mask[row*32:(row+1)*32, col*32:(col+1)*32] = True
                assert mask.sum() == 4096 and np.array_equal(views[i, j, k][~mask], image[~mask])
    actual = ((views.astype(float)-images[:, None, None])**2).sum((-1, -2, -3))
    assert relative(actual.ravel()) <= cfg['raw_relative_tolerance'] and alphas.max() <= 1
    ce, qe, processed_hashes = [], [], []
    for i, image in enumerate(images):
        group = np.concatenate([image[None].astype(np.float32), views[i].reshape(4, 224, 224, 3)])
        tensor = clip_tensor(group)
        ce.append(((tensor[1:].double()-tensor[0].double())**2).sum((1, 2, 3)).numpy())
        pixels = p.image_processor(images=list(group), return_tensors='pt')['pixel_values'].reshape(5, 196, 1536)
        cast = pixels.bfloat16().float()
        qe.append(((cast[1:].double()-cast[0].double())**2).sum((1, 2)).numpy())
        processed_hashes.append(dict(CLIP=[digest(a.numpy()) for a in tensor], Qwen_FP32=[digest(a.numpy()) for a in pixels], Qwen_BF16=[digest(a.numpy()) for a in cast]))
    cr, qr = [relative(v) for v in ce], [relative(v) for v in qe]
    ok = max(cr) <= cfg['within_recipient_CLIP_relative_tolerance'] and max(qr) <= cfg['within_recipient_Qwen_BF16_relative_tolerance']
    audit.update(alphas=alphas.tolist(), actual_raw_energy=actual.tolist(), CLIP_energy=np.array(ce).tolist(), Qwen_BF16_energy=np.array(qe).tolist(),
                 within_recipient_CLIP_relative_error=cr, within_recipient_Qwen_BF16_relative_error=qr,
                 cross_recipient_CLIP_relative_error=relative(np.array(ce).ravel()), cross_recipient_Qwen_BF16_relative_error=relative(np.array(qe).ravel()),
                 eligible=ok, reason='passed' if ok else 'processed_energy_mismatch', hashes=processed_hashes)
    return views if ok else None, audit


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    cfg = read(CONFIG); timer(cfg['budget']['CPU_prepare_seconds']); begin = time.monotonic(); torch.set_num_threads(2)
    parent, tp = [ROOT/cfg[k] for k in ['parent', 'teacher_parent']]
    pm, tm = [read(p/'metadata.json') for p in [parent, tp]]
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_response_crossed_probe'); run.mkdir()
    tasks, registry, splits = [read(parent/f) for f in ['tasks.json', 'images.json', 'splits.json']]
    assert len(tasks) == 16 and {t['dataset'] for t in tasks} == set(cfg['datasets'])
    inputs = {x['task_id']: x for x in read(parent/'inputs.json')}
    rows = {(r['task_id'], r['condition']): r for r in map(json.loads, (parent/'full_conditions.jsonl').read_text().splitlines())}
    tins = {x['task_id']: x for x in read(tp/'inputs.json')}
    pins = {str(parent/f): sha(parent/f) for f in ['metadata.json','tasks.json','images.json','splits.json','inputs.json','full_conditions.jsonl']}
    pins.update({str(tp/f): sha(tp/f) for f in ['metadata.json','inputs.json','outputs.json']})
    def pin(path, expected=None):
        path = Path(path); value = sha(path)
        if expected is not None: assert value == expected, str(path)
        pins[str(path)] = value
    pin(ROOT/pm['weights'], pm['weights_sha256'])
    folder = Path(tm['model_folder']); pin(folder/'download_manifest.json', tm['model_manifest_sha256'])
    for f in tm['model_files']: pin(folder/f['name'], f['sha256'])
    from run_multiimage_support import processor
    from run_atha_specificity import state_hash
    from student_evidence_response import image_tensors
    p = processor(folder); registered = []; exclusions = []; (run/'views').mkdir()
    checkpoint_count = 0
    for task in tasks:
        tid = task['task_id']; item = inputs[tid]; records = read(item['probe_input_path'])['interventions']
        pin(item['probe_input_path'], item['probe_input_sha256'])
        pin(parent/item['teacher_path'], item['teacher_sha256']); pin(item['native']['path'], item['native']['sha256'])
        hi = tins[tid]; pin(tp/hi['head_path'], hi['head_sha256'])
        reference = tp/'outputs'/(tid+'.npz'); pin(reference)
        controls = dict(item['controls'])
        for name in ['anchor_only', 'real_response_anchor']:
            r = rows[tid, name]
            controls[name] = dict(path=str(parent/r['output']),sha256=r['output_sha256'], checkpoint=str(parent/r['adapters']),
                                  checkpoint_sha256=r['adapters_sha256'],initial_hash=r['initial_adapters_sha256'],trained_hash=r['trained_adapters_sha256'])
        selected_controls = {}
        for name in cfg['conditions']:
            c = controls[name]; pin(c['path'], c['sha256']); pin(c['checkpoint'], c['checkpoint_sha256'])
            ck = torch.load(c['checkpoint'], map_location='cpu', weights_only=True)
            assert len(ck['trained']) == 145 and state_hash(ck['initial'], list(ck['trained'])) == c['initial_hash']
            assert state_hash(ck['trained'], list(ck['trained'])) == c['trained_hash']; del ck
            selected_controls[name] = {**c, 'initialization_seed': task['initialization_seed']}; checkpoint_count += 1
        # This checks the archived pixel construction for all 300 views, independent of outcomes.
        tensors, hashes = image_tensors(task, registry, records); assert hashes == item['input_hashes']; del tensors
        images = []
        for key in task['image_keys']:
            r = registry[key]; pin(r['path'], r['sha256']); image = np.asarray(geometry(r['path']))
            assert digest(image) == r['crop224_sha256']; images.append(image)
        images = np.stack(images)
        u, e = [order(tid, label, splits[tid][key], cfg['seed']) for label, key in [('U','U40'),('E','E')]]
        seen = {tuple(sorted(records[i][key])) for i in list(range(25))+splits[tid]['U40'] for key in ['high','low']}
        pairs, output = [], []
        for ui, ei in zip(u, e):
            novel = all(tuple(sorted(records[ei][key])) not in seen for key in ['high','low'])
            distinct = all(set(records[ui][key]) != set(records[ei][key]) for key in ['high','low'])
            if not novel or not distinct:
                exclusions.append(dict(task_id=tid,U=ui,E=ei,reason='non_novel_or_identical_template')); continue
            v, audit = crossed_images(images[[ui, ei]], [records[ui], records[ei]], p, cfg['energy'])
            record = dict(U=ui, E=ei, template_U={k: records[ui][k] for k in ['high','low']},template_E={k: records[ei][k] for k in ['high','low']},audit=audit)
            if v is None:
                exclusions.append(dict(task_id=tid, **record)); continue
            pairs.append(record); output.append(v)
            if len(pairs) == cfg['maximum_pairs_per_task']: break
        if pairs:
            out = run/'views'/(tid+'.npz'); np.savez_compressed(out, crossed=np.stack(output), row_indices=np.array([[r['U'],r['E']] for r in pairs]))
        else: out = None
        registered.append(dict(task_id=tid,dataset=task['dataset'],pairs=pairs,controls=selected_controls,
                               teacher_head_path=str(tp/hi['head_path']),teacher_head_sha256=hi['head_sha256'],teacher_reference=str(reference),
                               teacher_scores=str(parent/item['teacher_path']),native=item['native'],probe_input_path=item['probe_input_path'],
                               views=str(out.relative_to(run)) if out else None,views_sha256=sha(out) if out else None))
        print(json.dumps(dict(preflight_task=tid,eligible_pairs=len(pairs),elapsed_seconds=time.monotonic()-begin)), flush=True)
    eligible = all(len(r['pairs']) >= cfg['minimum_pairs_per_task'] for r in registered)
    write(run/'tasks.json',tasks); write(run/'images.json',registry); write(run/'inputs.json',registered); write(run/'exclusions.json',exclusions)
    sources = ['scripts/response_crossed_probe.py','scripts/student_evidence_response.py','scripts/teacher_contrast_replication.py',
               'scripts/teacher_contrast_probe.py','scripts/run_atha_specificity.py','scripts/run_multiimage_support.py','scripts/multiimage_support.py',
               'scripts/compare_adaptation.py','scripts/resolution_information.py','scripts/response_target_qualification.py',
               'scripts/response_analytic_replay.py','scripts/response_split_acquisition.py','scripts/run_kd_readout_replication.py',
               'scripts/analyze_response_crossed_probe.py',
               str(CONFIG.relative_to(ROOT)),cfg['proposal'],'docs/EXPERIMENT_RULES.md','docs/literature/response_extension_shortcut_scope_20261022.json']
    for f in sources:
        dest=run/'source'/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dest)
    for name, cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--binary']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    smoke = dict(status='passed' if eligible else 'insufficient_input_eligibility',all_original_views_bitexact=True,checkpoints_verified=checkpoint_count,
                 query_labels_used=False,pair_counts={r['task_id']:len(r['pairs']) for r in registered},exclusion_count=len(exclusions))
    write(run/'CPU_smoke.json',smoke)
    m = dict(status='registered_before_GPU' if eligible else 'CPU_ineligible_no_GPU',config=cfg,source_hashes={f:sha(ROOT/f) for f in sources},parent_hashes=pins,
             artifacts={f:sha(run/f) for f in ['tasks.json','images.json','inputs.json','exclusions.json','CPU_smoke.json','git-status.txt','git.diff','pip-freeze.txt']},
             weights=pm['weights'],weights_sha256=pm['weights_sha256'],teacher={k:tm[k] for k in ['model_folder','model_manifest_sha256','model_files','expected_parameter_hash','model_seed']},
             git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),imported_source_sha256=pm['imported_source_sha256'],source_provenance=pm['source_provenance'],
             command=[sys.executable,*sys.argv],python=sys.version,torch=torch.__version__,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-begin,
             peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,stages={},failures=[],formal_outcomes_opened=False)
    assert m['peak_host_RSS_bytes'] <= cfg['budget']['host_memory_GiB']*2**30
    write(run/'metadata.json',m);write(run/'registered_metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(run=str(run.relative_to(ROOT)),status=m['status'],CPU_prepare_seconds=m['CPU_prepare_seconds'],smoke=smoke)),flush=True)


def verify(run, m):
    for f,h in m['source_hashes'].items(): assert sha(ROOT/f) == sha(run/'source'/f) == h, f
    for f,h in m['parent_hashes'].items(): assert sha(f) == h, f
    for f,h in m['artifacts'].items(): assert sha(run/f) == h, f
    for r in read(run/'inputs.json'): assert sha(run/r['views']) == r['views_sha256']


def execute(run, stage):
    m=read(run/'metadata.json');cfg=m['config'];b=cfg['budget'];assert m['status'] in ['registered_before_GPU','teacher_completed']
    assert stage not in m['stages'] and os.environ.get('CUDA_VISIBLE_DEVICES')==str(b['physical_GPU'])
    if stage=='clip':assert m['stages']['teacher']['status']=='completed'
    used=sum(s['elapsed_seconds'] for s in m['stages'].values());timer(b['GPU_seconds_including_load_smoke_all_attempts']-used);begin=time.monotonic()
    state=dict(status='running',command=[sys.executable,*sys.argv],completed_tasks=0,images_forwarded=0,visible_devices=os.environ['CUDA_VISIBLE_DEVICES'])
    m['stages'][stage]=state
    def save():
        state.update(elapsed_seconds=time.monotonic()-begin,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        if torch.cuda.is_initialized():state.update(peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        assert state['peak_host_RSS_bytes']<=b['host_memory_GiB']*2**30
        write(run/'metadata.json',m)
    save()
    try:
        verify(run,m);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(b['allocator_GiB']*2**30/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=3.1*2**30
        state.update(initial_free_bytes=free,GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda)
        # Physical memory includes CUDA/bitsandbytes allocations outside Torch's allocator.
        import threading
        stop_watchdog=threading.Event()
        state['physical_GPU_process_peak_bytes']=0
        def watchdog():
            while not stop_watchdog.wait(2):
                try:
                    output=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
                    own=[int(line.split(',')[1])*2**20 for line in output.splitlines() if int(line.split(',')[0])==os.getpid()]
                    peak=max(own,default=0);state['physical_GPU_process_peak_bytes']=max(peak,state['physical_GPU_process_peak_bytes'])
                    if peak>b['physical_process_GiB_ceiling']*2**30:
                        state['watchdog_reason']='physical_process_memory_ceiling';os.kill(os.getpid(),signal.SIGTERM);return
                except (ValueError,subprocess.CalledProcessError):
                    state['watchdog_reason']='physical_memory_monitor_failed';os.kill(os.getpid(),signal.SIGTERM);return
        def terminated(*_):raise RuntimeError(state.get('watchdog_reason','terminated'))
        signal.signal(signal.SIGTERM,terminated)
        threading.Thread(target=watchdog,daemon=True).start()
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        tasks={t['task_id']:t for t in read(run/'tasks.json')};registry=read(run/'images.json');outdir=run/(stage+'_outputs');outdir.mkdir();outputs=[]
        if stage=='teacher':
            import bitsandbytes as bnb
            from transformers import Qwen3VLForConditionalGeneration,BitsAndBytesConfig
            from run_multiimage_support import processor,parameter_hash
            tm=m['teacher'];torch.manual_seed(tm['model_seed']);torch.cuda.manual_seed_all(tm['model_seed'])
            quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['visual','lm_head'])
            model=Qwen3VLForConditionalGeneration.from_pretrained(tm['model_folder'],local_files_only=True,trust_remote_code=False,quantization_config=quant,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
            model.eval().requires_grad_(False);assert not any(isinstance(x,bnb.nn.Linear4bit) for x in model.model.visual.modules())
            before=parameter_hash(model);assert before==tm['expected_parameter_hash'];state['parameter_hash_before']=before;p=processor(Path(tm['model_folder']))
            def infer(images):
                result=[]
                for j in range(0,len(images),5):
                    group=list(images[j:j+5]);n=len(group);group+=group[-1:]*(5-n)
                    q=p.image_processor(images=group,return_tensors='pt');assert q['image_grid_thw'].tolist()==[[1,14,14]]*5
                    with torch.inference_mode():
                        x=q['pixel_values'].to('cuda',dtype=model.model.visual.dtype)
                        raw=model.model.visual(x,grid_thw=q['image_grid_thw'].cuda())[0].reshape(5,49,2048).float().mean(1).cpu().numpy()
                    result.append(raw[:n]);state['images_forwarded']+=5
                return np.concatenate(result)
        else:
            from student_evidence_response import load_model,predict,image_tensors
            clip_state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        for item in read(run/'inputs.json'):
            tid=item['task_id'];task=tasks[tid];records=read(item['probe_input_path'])['interventions'];new=npdata(run/item['views']);ids=new['row_indices'].ravel()
            if stage=='teacher':
                images=np.stack([np.asarray(geometry(registry[k]['path'])) for k in task['image_keys']])
                originals=infer(images);ref=npdata(item['teacher_reference']);np.testing.assert_array_equal(originals,ref['V'])
                own=np.stack([reconstruct(im,r) for im,r in zip(images,records)]).reshape(200,224,224,3)
                changed=infer(own).reshape(100,2,2048);np.testing.assert_array_equal(changed,ref['changed'])
                smoke_path=run/(stage+'_GPU_smoke.json')
                if not smoke_path.exists():write(smoke_path,dict(status='passed',task_id=tid,all300source_features_bitexact=True,parameter_hash=before,query_labels_received=False))
                # Preserve template order U,E for both recipient images.
                features=infer(new['crossed'].reshape(-1,224,224,3)).reshape(len(new['row_indices']),2,2,2,2048)
                path=outdir/(tid+'.npz');np.savez_compressed(path,original=originals[ids].reshape(-1,2,2048),own=changed[ids].reshape(-1,2,2,2048),crossed=features,row_indices=new['row_indices'])
                outputs.append(dict(task_id=tid,path=str(path.relative_to(run)),sha256=sha(path),all300own_features_bitexact=True))
                del images,originals,ref,own,changed,features
            else:
                old,_=image_tensors(task,registry,records);packed=torch.cat([old[:,0],old[:,1:].reshape(200,3,224,224)])
                fresh=clip_tensor(new['crossed'].reshape(-1,224,224,3))
                for name,c in item['controls'].items():
                    model,params=load_model(task,c,clip_state);model.requires_grad_(False)
                    got=predict(model,params,packed);state['images_forwarded']+=300
                    ref=npdata(c['path']);np.testing.assert_array_equal(got[:100],ref['original']);np.testing.assert_array_equal(got[100:].reshape(100,2,5),ref['changed'])
                    smoke_path=run/(stage+'_GPU_smoke.json')
                    if not smoke_path.exists():write(smoke_path,dict(status='passed',task_id=tid,condition=name,all300source_logits_bitexact=True,query_labels_received=False))
                    # Match batch size of the archived evaluator, including the last partial group.
                    padded=torch.cat([fresh,fresh[-1:].repeat((-len(fresh))%10,1,1,1)])
                    scores=predict(model,params,padded)[:len(fresh)];state['images_forwarded']+=len(padded)
                    path=outdir/(tid+'_'+name+'.npz');np.savez_compressed(path,original=got[:100][ids].reshape(-1,2,5),own=got[100:].reshape(100,2,5)[ids].reshape(-1,2,2,5),crossed=scores.reshape(len(new['row_indices']),2,2,2,5),row_indices=new['row_indices'])
                    outputs.append(dict(task_id=tid,condition=name,path=str(path.relative_to(run)),sha256=sha(path),all300own_logits_bitexact=True))
                    del model,params,got,ref,padded,scores;gc.collect();torch.cuda.empty_cache()
                del old,packed,fresh
            state['completed_tasks']+=1;write(run/(stage+'_outputs.json'),outputs);save()
            print(json.dumps(dict(stage=stage,task_id=tid,completed_tasks=state['completed_tasks'],elapsed_seconds=state['elapsed_seconds'])),flush=True)
        if stage=='teacher':
            after=parameter_hash(model);assert after==before;state['parameter_hash_after']=after
        state['status']='completed';m['status']=stage+'_completed';m[stage+'_outputs_sha256']=sha(run/(stage+'_outputs.json'));save()
        assert state['peak_GPU_reserved_bytes']<=b['allocator_GiB']*2**30 and state['completed_tasks']==16
        signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(dict(status=m['status'],seconds=state['elapsed_seconds'])),flush=True)
    except BaseException as e:
        state['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:
        if 'stop_watchdog' in locals():stop_watchdog.set()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','teacher','clip']);parser.add_argument('--run',type=Path);args=parser.parse_args()
    if args.stage=='prepare':prepare()
    else:execute(args.run.resolve(),args.stage)


if __name__=='__main__':main()
