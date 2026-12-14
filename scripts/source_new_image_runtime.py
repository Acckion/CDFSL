"""Pinned, bounded extraction for the registered fixed-model source evaluation."""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
QWEN_PYTHON = ROOT/'.conda/envs/20261018T225415_553106Z_multiimage_probe/bin/python'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def put(path, value):
    path = Path(path); tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n'); tmp.replace(path)


def create(path, value):
    assert not Path(path).exists(), path
    put(path, value)


def check(run, execution=True, full=False):
    reg = read(run/'registration.json')
    for p, expected in reg['source_hashes'].items():
        assert sha(p) == expected, p
    for p, expected in reg['manifest_hashes'].items():
        assert sha(run/p) == expected, p
    if full:
        for p, expected in reg['input_hashes'].items():
            assert sha(p) == expected, p
    if execution:
        ex = read(run/'execution_registration.json')
        for p, expected in ex['code_hashes'].items():
            assert sha(p) == expected, p
        for p, expected in ex['extra_input_hashes'].items():
            assert sha(p) == expected, p
    return reg


def pin(run):
    start = time.monotonic(); assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    initial=read(run/'registration.json')
    remaining=initial['config']['budget']['CPU_prepare_seconds']-initial['CPU_seconds']
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('remaining CPU preparation cap')))
    signal.setitimer(signal.ITIMER_REAL,remaining)
    reg = check(run, execution=False, full=True); cfg = reg['config']
    assert read(run/'state.json')['status'] == 'protocol_registered_execution_implementation_pending'
    assert not (run/'process.json').exists()
    parent = read(ROOT/cfg['self_run']/'registration.json')
    specs = read(ROOT/cfg['self_run']/'source_images.json')
    models = read(run/'frozen_models.json'); q = models['Qwen']; folder = Path(q['folder'])
    assert sha(folder/'download_manifest.json') == q['manifest_sha256']
    for item in q['model_files']:
        assert sha(folder/item['name']) == item['sha256'], item['name']
    code = [Path(__file__).resolve(), ROOT/'scripts/source_new_image_analysis.py',
        ROOT/'scripts/source_visual_relation_kd.py', ROOT/'scripts/source_task_direction_kd.py',
        ROOT/'scripts/audit_source_task_direction_kd.py', ROOT/'scripts/compare_adaptation.py',
        ROOT/'scripts/run_multiimage_support.py', ROOT/'scripts/multiimage_support.py']
    code += [ROOT/'clip_baseline'/p for p in ['coop_lora_trainer.py','clip/model.py','loralib/layers.py','loralib/utils.py','data/datamgr.py']]
    for i, path in enumerate(code):
        shutil.copy2(path, run/'source_code'/f'execution_{i:02d}_{path.name}')
    extra = [ROOT/cfg['self_run']/'source_images.json', Path(specs['train']['array_path']),
        Path(specs['train']['index']), Path(parent['baseline_features'])]
    for path in extra:
        assert path.exists(), path
    assert sha(specs['train']['array_path']) == specs['train']['array_sha256']
    (run/'execution_git_status.txt').write_bytes(subprocess.check_output(['git','status','--short'], cwd=ROOT))
    (run/'execution_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'], cwd=ROOT))
    env = dict(os.environ); env['CUDA_VISIBLE_DEVICES'] = ''
    versions = {}
    for name, executable in [('CLIP', Path(sys.executable)), ('Qwen', QWEN_PYTHON)]:
        assert executable.is_file()
        command = [str(executable), '-m', 'pip', '--disable-pip-version-check', 'freeze']
        path = run/f'{name}_execution_pip_freeze.txt'
        path.write_bytes(subprocess.check_output(command, env=env, timeout=30))
        versions[name] = dict(executable=str(executable), pip_freeze_sha256=sha(path))
    seconds = time.monotonic()-start
    assert reg['CPU_seconds']+seconds <= cfg['budget']['CPU_prepare_seconds']
    create(run/'execution_registration.json', dict(UTC=datetime.now(timezone.utc).isoformat(),
        code_hashes={str(p):sha(p) for p in code}, extra_input_hashes={str(p):sha(p) for p in extra},
        scientific_registration_sha256=sha(run/'registration.json'), environments=versions,
        old_reference_split='train', old_reference_rows=list(range(10)), old_Qwen_batch_size=5,
        old_CLIP_batch_size=10, all_six_smokes_before_any_new_image_features=True,
        execution_prepare_seconds=seconds, cumulative_CPU_prepare_seconds=reg['CPU_seconds']+seconds,
        command=[sys.executable,*sys.argv], new_model_outputs=0, target_inputs_opened=False,
        new_neural_fits=0, new_target_fits=0))
    state = read(run/'state.json'); state['status']='execution_pinned_ready_for_smokes'
    state['execution_implementation_not_yet_pinned']=False; put(run/'state.json',state)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(status=state['status'], CPU_prepare_seconds=reg['CPU_seconds']+seconds),flush=True)


def setup_gpu(run, stage):
    import torch
    cfg = check(run)['config']; budget=cfg['budget']
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(budget['GPU_physical_index'])
    torch.set_num_threads(2); torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=stage.startswith('clip')
    torch.cuda.set_per_process_memory_fraction(budget['GPU_allocator_GiB']*1024**3/torch.cuda.get_device_properties(0).total_memory)
    free,_=torch.cuda.mem_get_info(); assert free>=budget['minimum_free_GiB']*1024**3
    create(run/f'{stage}_environment.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        command=[sys.executable,*sys.argv], python=sys.version,torch=torch.__version__,CUDA=torch.version.cuda,
        GPU=torch.cuda.get_device_name(),visible=os.environ['CUDA_VISIBLE_DEVICES'],initial_free_bytes=free,
        matmul_TF32=False,cudnn_TF32=torch.backends.cudnn.allow_tf32,network_updates=0))
    (run/f'{stage}_nvidia_smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    return cfg


class Pixels:
    def __init__(self, run):
        self.run=run; self.images=read(run/'candidate_images.json')
        self.raw=np.load(self.images['array_path'],mmap_mode='r')
        cfg=read(run/'registration.json')['config']; self.old=read(ROOT/cfg['self_run']/'source_images.json')['train']
        self.old_raw=np.load(self.old['array_path'],mmap_mode='r')

    def rgb(self, aid, old=False):
        from PIL import Image
        from torchvision.transforms import functional as vf,InterpolationMode
        array=self.old_raw if old else self.raw
        return vf.center_crop(vf.resize(Image.fromarray(array[aid]).convert('RGB'),[257,257],InterpolationMode.BILINEAR),[224,224])


def clip(run, stage):
    import torch
    import compare_adaptation
    from source_visual_relation_kd import new_model,encode
    from resume_source_visual_relation_kd import clear_cpu
    cfg=setup_gpu(run,stage); models=read(run/'frozen_models.json'); pixels=Pixels(run)
    from data.datamgr import TransformLoader
    transform=TransformLoader(224).get_composed_transform(aug=False)
    from PIL import Image
    old_pixels=np.stack([transform(Image.fromarray(pixels.old_raw[i]).convert('RGB')).numpy() for i in pixels.old['array_ids'][:10]])
    parent=read(ROOT/cfg['self_run']/'registration.json'); rows=[]; begun=time.monotonic()
    if stage=='clip-extract':
        assert read(run/'all_model_smokes.json')['status']=='passed'
    for name in [m for m in cfg['banks'] if m!='Qwen']:
        item=models[name]; assert sha(item['path'])==item['sha256']
        weights=(torch.jit.load(item['path'],map_location='cpu').state_dict() if name=='baseline'
                 else torch.load(item['path'],map_location='cpu',weights_only=True))
        model,params=new_model(weights,20261023,['object']*5,run/f'{stage}_model_build.log')
        model.requires_grad_(False)
        if stage=='clip-smoke':
            actual=encode(model,params,old_pixels)
            path=parent['baseline_features'] if name=='baseline' else item['reference_features']
            with np.load(path) as z:expected=z['train_X' if name=='baseline' else 'train'][:10]
            np.testing.assert_array_equal(actual,expected)
            rows.append(dict(bank=name,old10_features_bitexact=True,reference_features_sha256=sha(path)))
        else:
            destination=run/f'features_{name}.npy'; assert not destination.exists()
            out=np.lib.format.open_memmap(destination,mode='w+',dtype=np.float32,shape=(4096,512))
            for lo in range(0,4096,10):
                ids=pixels.images['array_ids'][lo:lo+10]
                value=np.stack([transform(Image.fromarray(pixels.raw[i]).convert('RGB')).numpy() for i in ids])
                feature=encode(model,params,value)
                assert np.isfinite(feature).all(); out[lo:lo+len(ids)]=feature
            out.flush();del out
            rows.append(dict(bank=name,path=destination.name,sha256=sha(destination),images=4096))
            state=read(run/'state.json');state['feature_banks_completed'].append(name);put(run/'state.json',state)
        del model,params,weights;clear_cpu();torch.cuda.empty_cache()
    create(run/f'{stage}_receipt.json',dict(status='passed' if stage=='clip-smoke' else 'completed',
        rows=rows,seconds=time.monotonic()-begun,peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        new_neural_fits=0,target_inputs_opened=False))
    print(dict(stage=stage,status='completed',banks=len(rows)),flush=True)


def qwen(run, stage):
    import torch
    import bitsandbytes as bnb
    from transformers import Qwen3VLForConditionalGeneration,BitsAndBytesConfig
    from run_multiimage_support import processor,parameter_hash
    cfg=setup_gpu(run,stage);item=read(run/'frozen_models.json')['Qwen'];pixels=Pixels(run)
    assert importlib.metadata.version('transformers')=='4.57.1'
    torch.manual_seed(2122);torch.cuda.manual_seed_all(2122)
    folder=Path(item['folder'])
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['visual','lm_head'])
    begun=time.monotonic()
    model=Qwen3VLForConditionalGeneration.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False,
        quantization_config=quant,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval().requires_grad_(False)
    assert not any(isinstance(layer,bnb.nn.Linear4bit) for layer in model.model.visual.modules())
    before=parameter_hash(model);assert before==item['parameter_hash']
    p=processor(folder);batches=[]
    def encode(ids,old=False):
        inputs=p.image_processor(images=[pixels.rgb(i,old=old) for i in ids],return_tensors='pt')
        assert inputs['image_grid_thw'].tolist()==[[1,14,14]]*len(ids)
        with torch.inference_mode():
            value=model.model.visual(inputs['pixel_values'].to('cuda',dtype=model.model.visual.dtype),grid_thw=inputs['image_grid_thw'].to('cuda'))
            result=value[0].reshape(len(ids),49,2048).float().mean(1).cpu().numpy().copy()
        assert result.shape==(len(ids),2048) and np.isfinite(result).all()
        batches.append(dict(array_ids=ids,old=old,pixel_values_sha256=hashlib.sha256(inputs['pixel_values'].float().numpy().tobytes()).hexdigest()))
        return result
    if stage=='qwen-smoke':
        actual=np.concatenate([encode(pixels.old['array_ids'][lo:lo+5],True) for lo in [0,5]])
        with np.load(item['reference_features']) as z:expected=z['train_V'][:10]
        np.testing.assert_array_equal(actual,expected);rows=dict(old10_features_bitexact=True,two_five_image_batches=True)
    else:
        assert read(run/'all_model_smokes.json')['status']=='passed'
        path=run/'features_Qwen.npy';assert not path.exists()
        output=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(4096,2048))
        for lo in range(0,4096,5):
            ids=pixels.images['array_ids'][lo:lo+5];output[lo:lo+len(ids)]=encode(ids)
        output.flush();del output
        rows=dict(path=path.name,sha256=sha(path),images=4096)
        state=read(run/'state.json');state['feature_banks_completed'].append('Qwen');put(run/'state.json',state)
    after=parameter_hash(model);assert before==after
    create(run/f'{stage}_batches.json',batches)
    create(run/f'{stage}_receipt.json',dict(status='passed' if stage=='qwen-smoke' else 'completed',rows=rows,
        before_parameter_hash=before,after_parameter_hash=after,seconds=time.monotonic()-begun,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),new_neural_fits=0,target_inputs_opened=False))
    print(dict(stage=stage,status='completed'),flush=True)


def supervise(run):
    begun=time.monotonic()
    cfg=check(run,full=True)['config'];assert not (run/'process.json').exists()
    assert read(run/'state.json')['status']=='execution_pinned_ready_for_smokes'
    budget=cfg['budget'];cap=budget['GPU_total_seconds']
    receipt=dict(status='running',supervisor_pid=os.getpid(),started_unix=time.time(),cap_seconds=cap,
        stages=[],peak_child_RSS_bytes=0,peak_observed_GPU_MiB=0,GPU_monitor_failures=0)
    create(run/'process.json',receipt)
    for stage in ['clip-smoke','qwen-smoke','clip-extract','qwen-extract']:
        if time.monotonic()-begun>=cap-1:
            receipt.update(status='failed',resource_violation='GPU_process_wall_time',GPU_process_seconds=time.monotonic()-begun)
            put(run/'process.json',receipt)
            state=read(run/'state.json');state.update(status='technical_failure',no_live_workers=True);put(run/'state.json',state)
            sys.exit(1)
        executable=str(QWEN_PYTHON) if stage.startswith('qwen') else sys.executable
        command=[executable,str(Path(__file__).resolve()),stage,'--run',str(run)]
        state=read(run/'state.json');state.update(status=stage,no_live_workers=False);put(run/'state.json',state)
        with (run/f'{stage}_stdout.log').open('x') as log:
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            receipt.update(active_stage=stage,child_pid=child.pid);put(run/'process.json',receipt)
            print(dict(stage=stage,child_pid=child.pid,total_cap_seconds=cap),flush=True)
            last=0.;stage_begin=time.monotonic()
            while child.poll() is None:
                try:
                    status=Path(f'/proc/{child.pid}/status').read_text()
                    rss=int(next(x.split()[1] for x in status.splitlines() if x.startswith('VmRSS:')))*1024
                    receipt['peak_child_RSS_bytes']=max(receipt['peak_child_RSS_bytes'],rss)
                    if rss>budget['host_RSS_GiB']*1024**3:receipt['resource_violation']='host_RSS'
                    if time.monotonic()-last>5:
                        try:
                            lines=subprocess.check_output(['nvidia-smi','-i',str(budget['GPU_physical_index']),
                                '--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=3)
                            for line in lines.splitlines():
                                pid,mb=[v.strip() for v in line.split(',')]
                                if pid==str(child.pid):
                                    receipt['peak_observed_GPU_MiB']=max(receipt['peak_observed_GPU_MiB'],int(mb))
                                    if int(mb)>budget['GPU_process_cap_GiB']*1024:receipt['resource_violation']='GPU_process_memory'
                        except (subprocess.SubprocessError,ValueError):receipt['GPU_monitor_failures']+=1
                        last=time.monotonic()
                    if time.monotonic()-begun>=cap-1:receipt['resource_violation']='GPU_process_wall_time'
                    if 'resource_violation' in receipt:
                        os.killpg(child.pid,signal.SIGTERM)
                        try:child.wait(timeout=.5)
                        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                except (FileNotFoundError,ProcessLookupError,StopIteration):pass
                time.sleep(.25)
            receipt['stages'].append(dict(stage=stage,pid=child.pid,exit_code=child.returncode,seconds=time.monotonic()-stage_begin,command=command))
            receipt['GPU_process_seconds']=time.monotonic()-begun;put(run/'process.json',receipt)
            if child.returncode:
                receipt['status']='failed';put(run/'process.json',receipt)
                state=read(run/'state.json');state.update(status='technical_failure',no_live_workers=True);put(run/'state.json',state)
                print(receipt,flush=True);sys.exit(1)
        if stage=='qwen-smoke':
            assert read(run/'clip-smoke_receipt.json')['status']==read(run/'qwen-smoke_receipt.json')['status']=='passed'
            create(run/'all_model_smokes.json',dict(status='passed',all_six_banks=True,
                new_image_features_computed=False,clip_sha256=sha(run/'clip-smoke_receipt.json'),qwen_sha256=sha(run/'qwen-smoke_receipt.json')))
    receipt.update(status='completed',child_pid=None,GPU_process_seconds=time.monotonic()-begun)
    put(run/'process.json',receipt)
    files={name:dict(path=f'features_{name}.npy',sha256=sha(run/f'features_{name}.npy')) for name in cfg['banks']}
    create(run/'features_frozen_before_correctness.json',dict(UTC=datetime.now(timezone.utc).isoformat(),banks=files,
        new_query_outcomes_opened=False,target_inputs_opened=False))
    state=read(run/'state.json');state.update(status='features_complete',no_live_workers=True);put(run/'state.json',state)
    print(dict(status='features_complete',GPU_process_seconds=receipt['GPU_process_seconds']),flush=True)
    env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']=''
    result=subprocess.run([sys.executable,str(ROOT/'scripts/source_new_image_analysis.py'),'--run',str(run)],env=env,timeout=budget['CPU_analysis_seconds']+10)
    receipt['CPU_analysis_exit_code']=result.returncode;put(run/'process.json',receipt)
    if result.returncode:sys.exit(result.returncode)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['pin','supervise','clip-smoke','qwen-smoke','clip-extract','qwen-extract']);parser.add_argument('--run',required=True)
    args=parser.parse_args();run=(ROOT/args.run).resolve()
    if args.stage=='pin':pin(run)
    elif args.stage=='supervise':supervise(run)
    else:
        check(run)
        if args.stage.startswith('clip'):clip(run,args.stage)
        else:qwen(run,args.stage)


if __name__=='__main__':main()
