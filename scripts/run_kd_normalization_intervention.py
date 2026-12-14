"""One finite normalization intervention; historical controls remain immutable."""
import argparse
import contextlib
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
import compare_adaptation as base
from run_atha_specificity import new_model, state_hash
from resolution_information import capture
from support_negative_class_distillation import targets, smoke, train
from run_kd_readout_replication import ROOT, read, write, sha, timer

CONFIG = ROOT / 'experiments/configs/kd_normalization_intervention.json'
GPU_STAGES = ['smoke', 'replay', 'full']


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]


def check(run, meta):
    for path, digest in meta['source_hashes'].items():
        assert sha(ROOT / path) == sha(run / 'source' / path) == digest
    for path, digest in meta['parent_hashes'].items():
        assert sha(path) == digest
    for path, digest in meta['artifact_hashes'].items():
        assert sha(run / path) == digest
    for path, digest in meta['imported_source_sha256'].items():
        assert sha(ROOT / 'clip_baseline' / path) == digest
    assert sha(ROOT / meta['weights']) == meta['weights_sha256']


def prepare():
    start = time.monotonic()
    cfg = read(CONFIG)
    timer(cfg['budget']['CPU_prepare_max_seconds'])
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    synthetic = smoke()
    source, confidence = ROOT / cfg['source_run'], ROOT / cfg['confidence_run']
    old, cm = read(source / 'metadata.json'), read(confidence / 'metadata.json')
    for path, meta in [(source, old), (confidence, cm)]:
        assert meta['status'] == 'completed_audited'
        assert read(path / 'audit.json')['status'] == 'passed'
        assert sha(path / 'audit.json') == meta['audit_sha256']
    tasks, images = read(source / 'tasks.json'), read(source / 'images.json')
    assert tasks == read(confidence / 'tasks.json')
    assert len(tasks) == 72
    assert all(sum(t['dataset'] == d for t in tasks) == 18 for d in cfg['datasets'])
    for t in tasks:
        assert t['episode_id'] in cfg['episode_ids'] and len(set(t['image_keys'])) == 100
    for image in images.values():
        assert sha(image['path']) == image['sha256']
        with Image.open(image['path']) as im:
            im.verify()
        with Image.open(image['path']) as im:
            im.convert('RGB').load()
    cr = {r['task_id']: r for r in read(confidence / 'records.json')}
    oldrows = {(r['task_id'], r['condition']): r for r in rows(source / 'full_conditions.jsonl')}
    oldtargets = np.load(source / 'teacher_targets.npz')
    values, archive = {}, {}
    parents = [p / name for p, names in [(source, ['metadata.json','audit.json','tasks.json','images.json','teacher_targets.npz','full_conditions.jsonl']),
                                         (confidence, ['metadata.json','audit.json','tasks.json','records.json'])] for name in names]
    for t in tasks:
        tid = t['task_id']
        feature = ROOT / old['config']['qwen_feature_run'] / 'features' / (tid + '.npz')
        assert sha(feature) == old['parent_hashes'][str(feature)]
        parents.append(feature)
        path = confidence / cr[tid]['path']
        assert sha(path) == cr[tid]['sha256']
        parents.append(path)
        with np.load(path) as z:
            raw = z['Qwen__RAW4'].copy()
            np.testing.assert_allclose(z['Qwen__NORM4'], oldtargets[tid + '__Qwen'], atol=3e-13, rtol=0)
        values[tid + '__RAW_full'] = raw
        values[tid + '__RAW_flat'] = targets(raw, tid)[0]
        for new, oldname in cfg['archived_conditions'].items():
            r = oldrows[tid, oldname]
            for key in ['output', 'adapters']:
                p = source / r[key]
                assert sha(p) == r[key + '_sha256']
                parents.append(p)
            archive[tid + '__' + new] = r
            values[tid + '__' + new] = oldtargets[tid + '__' + oldname].copy()
        for name in ['output','adapters']:
            p = Path(t['cached'][name])
            assert sha(p) == t['cached'][name + '_sha256']
            parents.append(p)
    paths = ['scripts/run_kd_normalization_intervention.py','scripts/audit_kd_normalization_intervention.py',
             'scripts/run_kd_readout_replication.py','scripts/support_negative_class_distillation.py',
             'scripts/run_atha_specificity.py','scripts/compare_adaptation.py','scripts/resolution_information.py',
             'scripts/layer_information.py',str(CONFIG.relative_to(ROOT)),
             'docs/literature/kd_normalization_intervention_20261020.json','docs/EXPERIMENT_RULES.md']
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_kd_normalization_intervention')
    run.mkdir()
    for path in paths:
        dest = run / 'source' / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / path, dest)
    for name, obj in [('tasks.json',tasks),('images.json',images),('archived_conditions.json',archive),('smoke.json',synthetic)]:
        write(run / name, obj)
    np.savez_compressed(run / 'teacher_targets.npz', **values)
    for name, cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),
                      ('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run / name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    meta = dict(status='registered',config=cfg, source_hashes={p:sha(ROOT/p) for p in paths},
                parent_hashes={str(p):sha(p) for p in parents},
                artifact_hashes={p:sha(run/p) for p in ['tasks.json','images.json','archived_conditions.json','smoke.json','teacher_targets.npz']},
                weights=old['weights'],weights_sha256=old['weights_sha256'],
                source_provenance=old['source_provenance'],imported_source_sha256=old['imported_source_sha256'],
                teacher_model_revision=old['teacher_model_revision'],teacher_model_manifest_sha256=old['teacher_model_manifest_sha256'],
                teacher_parameter_hash=old['teacher_parameter_hash'],
                git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                python=sys.version,torch=torch.__version__,CUDA_build=torch.version.cuda,numpy=np.__version__,
                prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-start,stages={},failures=[])
    write(run / 'metadata.json',meta)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(run=str(run),tasks=72,formal_fits=144,CPU_prepare_seconds=meta['CPU_prepare_seconds'])),flush=True)


def execute(run, stage):
    m = read(run / 'metadata.json')
    cfg = m['config']
    assert stage not in m['stages']
    assert read(run / 'teacher_audit.json')['status'] == 'passed'
    if stage != 'smoke':
        assert m['stages']['smoke']['status'] == 'completed'
    if stage == 'full':
        assert m['stages']['replay']['status'] == 'completed'
    used = sum(v['elapsed_seconds'] for k,v in m['stages'].items() if k in GPU_STAGES)
    left = cfg['budget']['GPU_total_seconds_including_smoke'] - used
    assert left > 0 and os.environ['CUDA_VISIBLE_DEVICES'] == str(cfg['budget']['physical_GPU'])
    timer(left)
    started = time.monotonic()
    record = dict(status='running',completed_fits=0,command=[sys.executable,*sys.argv])
    m['stages'][stage] = record
    def save():
        record['elapsed_seconds'] = time.monotonic()-started
        write(run / 'metadata.json',m)
    save()
    try:
        check(run,m)
        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(cfg['budget']['GPU_memory_GiB']*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_ = torch.cuda.mem_get_info()
        assert free >= cfg['budget']['minimum_free_GiB']*1024**3
        record.update(GPU_name=torch.cuda.get_device_name(),CUDA_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],initial_free_bytes=free)
        (run / (stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        state = torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform = TransformLoader(224).get_composed_transform(aug=False)
        record['preprocessing'] = repr(transform)
        ts,images = read(run/'tasks.json'),read(run/'images.json')
        if stage in ['smoke','replay']:
            ts = [next(t for t in ts if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        target = np.load(run/'teacher_targets.npz')
        archive = read(run/'archived_conditions.json')
        out = run/(stage+'_outputs')
        out.mkdir()
        with (run/(stage+'_conditions.jsonl')).open('x') as stream:
            for t in ts:
                keys = t['image_keys'][:25] if stage=='smoke' else t['image_keys']
                xx = []
                for key in keys:
                    row = images[key]
                    assert sha(row['path']) == row['sha256']
                    with Image.open(row['path']) as im:
                        xx.append(transform(im.convert('RGB')))
                x = torch.stack(xx).cuda()
                y = torch.arange(5,device='cuda').repeat_interleave(5)
                archived = torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True)
                arms = ['NORM_full'] if stage=='replay' else cfg['conditions']
                for c in arms:
                    begin = time.monotonic()
                    torch.cuda.reset_peak_memory_stats()
                    with (run/f'{stage}_{t["task_id"]}_{c}.log').open('x') as log, contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                        model,params,initial,names = new_model(t,state)
                    assert state_hash(initial,names) == t['cached']['initial_adapters_sha256']
                    for name in names:
                        torch.testing.assert_close(initial[name],archived['initial'][name],atol=0,rtol=0)
                    steps = cfg['budget']['smoke_steps'] if stage=='smoke' else 100
                    trace = train(model,params,x[:25],y,target[t['task_id']+'__'+c],steps,t['optimizer_seed'])
                    trained = {n:v.detach().cpu().clone() for n,v in model.named_parameters() if n in names}
                    frozen = all(torch.equal(v.detach().cpu(),initial[n]) for n,v in model.named_parameters() if n not in names)
                    assert frozen
                    logits,F = capture(model,params,x,224,10)
                    if stage=='smoke':
                        again,ff = capture(model,params,x,224,10)
                        np.testing.assert_array_equal(logits,again)
                        np.testing.assert_array_equal(F,ff)
                    if stage=='replay':
                        r = archive[t['task_id']+'__NORM_full']
                        old = torch.load(ROOT/cfg['source_run']/r['adapters'],map_location='cpu',weights_only=True)
                        for name in names:
                            torch.testing.assert_close(trained[name],old['trained'][name],atol=0,rtol=0)
                        with np.load(ROOT/cfg['source_run']/r['output']) as z:
                            np.testing.assert_array_equal(logits,z['logits'])
                            np.testing.assert_array_equal(F,z['F'])
                    path = out/f'{t["task_id"]}_{c}.npz'
                    np.savez_compressed(path,logits=logits,F=F)
                    ap = path.with_name(path.stem+'_adapters.pt')
                    torch.save(dict(initial={n:initial[n] for n in names},trained=trained),ap)
                    tp = path.with_suffix('.json')
                    write(tp,trace)
                    torch.cuda.synchronize()
                    row = dict(task_id=t['task_id'],dataset=t['dataset'],condition=c,
                               output=str(path.relative_to(run)),output_sha256=sha(path),adapters=str(ap.relative_to(run)),adapters_sha256=sha(ap),
                               trajectory=str(tp.relative_to(run)),trajectory_sha256=sha(tp),initial_adapters_sha256=state_hash(initial,names),
                               trained_adapters_sha256=state_hash(trained,names),frozen_parameters_exact=frozen,steps=steps,
                               initialization_seed=t['initialization_seed'],optimizer_seed=t['optimizer_seed'],training_support_indices=list(range(25)),
                               query_labels_passed_to_model=False,query_images_used_for_training=False,teacher_query_features_used=False,
                               teacher_model_at_query_inference=False,options=t['cached']['options'],seconds=time.monotonic()-begin,
                               peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                    assert row['peak_GPU_reserved_bytes'] <= cfg['budget']['GPU_memory_GiB']*1024**3
                    stream.write(json.dumps(row)+'\n')
                    stream.flush()
                    record['completed_fits'] += 1
                    save()
                    if stage!='full' or record['completed_fits']%12==0:
                        print(json.dumps(dict(stage=stage,completed_fits=record['completed_fits'],elapsed_seconds=record['elapsed_seconds'])),flush=True)
                    del model,params,initial,trained
                    gc.collect()
                    torch.cuda.empty_cache()
                del x,archived
        record['status'] = 'completed'
        m['status'] = stage+'_completed'
        save()
        print(json.dumps(dict(stage=stage,status='completed',completed_fits=record['completed_fits'],elapsed_seconds=record['elapsed_seconds'])),flush=True)
    except BaseException as error:
        record['status'] = 'failed'
        m['status'] = 'technical_failure'
        m['failures'].append(dict(stage=stage,type=type(error).__name__,message=str(error)))
        save()
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)


def summarize(run):
    started = time.monotonic()
    m = read(run/'metadata.json')
    cfg = m['config']
    assert m['status']=='full_completed' and m['stages']['full']['completed_fits']==144
    timer(cfg['budget']['CPU_summary_max_seconds'])
    check(run,m)
    rr = {(r['task_id'],r['condition']):r for r in rows(run/'full_conditions.jsonl')}
    archive = read(run/'archived_conditions.json')
    tasks = read(run/'tasks.json')
    names = ['joint','NORM_full','NORM_flat','RAW_full','RAW_flat']
    episodes = []
    truth = np.arange(75)//15
    for t in tasks:
        tid = t['task_id']
        pp = {'joint':Path(t['cached']['output'])}
        pp.update({c:ROOT/cfg['source_run']/archive[tid+'__'+c]['output'] for c in cfg['archived_conditions']})
        pp.update({c:run/rr[tid,c]['output'] for c in cfg['conditions']})
        correct = {}
        for c,p in pp.items():
            with np.load(p) as z:
                logits = z['native_logits' if c=='joint' else 'logits'][25:]
            correct[c] = logits.argmax(1)==truth
        episodes.append(dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],
                             correct={c:int(v.sum()) for c,v in correct.items()},
                             rescued_vs_joint={c:int(np.sum(~correct['joint']&v)) for c,v in correct.items()},
                             broken_vs_joint={c:int(np.sum(correct['joint']&~v)) for c,v in correct.items()}))
    a = {c:np.array([[e['correct'][c] for e in episodes if e['dataset']==d] for d in cfg['datasets']],float)*100/75 for c in names}
    draw = np.random.default_rng(cfg['statistics']['seed']).integers(18,size=(cfg['statistics']['bootstrap_samples'],4,18))
    def stat(v,group='macro',primary=False):
        boot = np.stack([v[j][draw[:,j]].mean(1) for j in range(4)])
        value = v.mean(1)
        def reduce(w):
            if group=='medical': return w[2:].mean(0)
            if group=='medical_minus_natural': return w[2:].mean(0)-w[:2].mean(0)
            return w.mean(0)
        level = .975 if primary else .95
        alpha = (1-level)/2
        return dict(mean_pp=float(reduce(value)),interval_level=level,CI_pp=np.quantile(reduce(boot),[alpha,1-alpha]).tolist(),
                    by_dataset_pp={d:float(value[j]) for j,d in enumerate(cfg['datasets'])},
                    descriptive_by_dataset95={d:np.quantile(boot[j],[.025,.975]).tolist() for j,d in enumerate(cfg['datasets'])})
    effect = a['RAW_full']-a['NORM_full']
    interaction = effect-(a['RAW_flat']-a['NORM_flat'])
    result = dict(status='completed_pending_audit',config=cfg,run=str(run.relative_to(ROOT)),episodes=episodes,
                  accuracy={c:stat(v) for c,v in a.items()},
                  primary={'medical_RAW_full_minus_NORM_full':stat(effect,'medical',True),
                           'medical_effect_minus_natural_effect':stat(effect,'medical_minus_natural',True)},
                  secondary={'RAW_full_minus_NORM_full':stat(effect),'RAW_flat_minus_NORM_flat':stat(a['RAW_flat']-a['NORM_flat']),
                             'RAW_full_minus_joint':stat(a['RAW_full']-a['joint']),'RAW_flat_minus_joint':stat(a['RAW_flat']-a['joint']),
                             'RAW_full_minus_RAW_flat':stat(a['RAW_full']-a['RAW_flat']),
                             'NORM_full_minus_NORM_flat':stat(a['NORM_full']-a['NORM_flat']),
                             'full_flat_interaction_macro':stat(interaction),'full_flat_interaction_medical':stat(interaction,'medical')},
                  data_role=cfg['data_role'],no_automatic_scientific_keep_or_kill_gate=True)
    write(run/'summary.json',result)
    m.update(status='completed_pending_audit',CPU_summary_seconds=time.monotonic()-started,summary_command=[sys.executable,*sys.argv])
    write(run/'metadata.json',m)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({k:result[k] for k in ['status','accuracy','primary','secondary']}),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--run',type=Path)
    p.add_argument('--stage',choices=GPU_STAGES+['summary'])
    args = p.parse_args()
    if args.prepare: prepare()
    elif args.stage=='summary': summarize(args.run.resolve())
    else: execute(args.run.resolve(),args.stage)
