"""Compare two frozen states under the same actual finite training operator."""
import argparse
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
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn.functional as F
import compare_adaptation as base
from evidence_response_intervention import functional_evaluation
from response_target_intervention import auxiliary_loss
from run_evidence_response_intervention import quiet_model, verify
from run_kd_image_binding import pack_attention_tensor, unpack_attention_tensor
from run_kd_readout_replication import ROOT, read, write, sha, timer
from run_atha_specificity import state_hash
from student_evidence_response import full_state_hash, image_tensors, npdata

CONFIG = ROOT / 'experiments/configs/reachable_stochastic_objective_completion.json'


def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines()]


def prepare():
    started = time.monotonic()
    cfg = read(CONFIG)
    timer(cfg['budget']['CPU_prepare_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    prior_attempts=[]
    for prior in cfg.get('prior_attempts',[]):
        pp=ROOT/prior; previous=read(pp/'metadata.json')
        assert previous['status']=='technical_failure'
        prior_attempts.append(dict(run=prior,metadata_sha256=sha(pp/'metadata.json'),
                                   GPU_stage_wall_seconds=previous['GPU_stage_wall_seconds'],
                                   reason=previous.get('failures',[])))
    parent = ROOT / cfg['parent_run']
    pm = read(parent / 'metadata.json')
    assert pm['status'] == 'completed_audited' and read(parent / 'audit.json')['status'] == 'passed'
    verify(parent, pm)
    tasks = read(parent / 'tasks.json')
    original_inputs = {x['task_id']: x for x in read(parent / 'inputs.json')}
    learned = {x['task_id']: x for x in rows(parent / 'full_conditions.jsonl')}
    assert len(tasks) == 4 and {t['dataset'] for t in tasks} == set(cfg['datasets'])
    pinned = [parent / f for f in ['metadata.json', 'audit.json', 'summary.json', 'targets.npz']]
    inputs = []
    for task in tasks:
        tid = task['task_id']; item = original_inputs[tid]; row = learned[tid]
        assert task['episode_id'] == cfg['episode_id']
        path = parent / row['trajectory']
        assert sha(path) == row['trajectory_sha256']
        trace = read(path)['trajectory']; assert len(trace) == 100
        rng = np.random.RandomState(task['optimizer_seed'])
        for r in trace:
            assert rng.permutation(25).tolist() == r['support_permutation']
            assert r['auxiliary_RNG_unchanged']
        states = {'known_RAW_full_witness': dict(path=item['reference']['checkpoint'], sha256=item['reference']['checkpoint_sha256'], trained_hash=item['reference']['trained_hash']),
                  'learned_RAW_self_reference': dict(path=str(parent / row['adapters']), sha256=row['adapters_sha256'], trained_hash=row['trained_hash'])}
        for st in states.values():
            assert sha(st['path']) == st['sha256']
            ck = torch.load(st['path'], map_location='cpu', weights_only=True)
            assert state_hash(ck['trained'], list(ck['trained'])) == st['trained_hash']
            assert state_hash(ck['initial'], list(ck['initial'])) == row['initial_hash']
            del ck
            pinned.append(Path(st['path']))
        assert sha(item['probe_input_path']) == item['probe_input_sha256']
        inputs.append(dict(task_id=tid, states=states, initial_hash=row['initial_hash'],
                           trajectory=str(path), trajectory_sha256=row['trajectory_sha256'],
                           probe_input_path=item['probe_input_path'], probe_input_sha256=item['probe_input_sha256'],
                           input_hashes=item['input_hashes']))
        pinned.extend([path, Path(item['probe_input_path'])])
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_reachable_stochastic_objective')
    run.mkdir()
    sources = dict(pm['source_hashes'])
    for name in ['scripts/run_reachable_stochastic_objective.py', 'scripts/complete_reachable_stochastic_objective.py', str(CONFIG.relative_to(ROOT)), 'docs/literature/reachable_stochastic_objective_20261022.json']:
        sources[name] = sha(ROOT / name)
    for name, h in sources.items():
        assert sha(ROOT / name) == h
        dest = run / 'source' / name; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / name, dest)
    for name in ['tasks.json', 'images.json', 'splits.json', 'targets.npz']:
        shutil.copy2(parent / name, run / name)
    write(run / 'inputs.json', inputs)
    reuse=ROOT/cfg['reuse_completed_run'];reuse_meta=read(reuse/'metadata.json')
    assert reuse_meta['status']=='technical_failure' and reuse_meta['stages']['execute']['fixed_states']==7
    reused=rows(reuse/'conditions.jsonl');assert len(reused)==7
    expected={(t['task_id'],c) for t in tasks for c in cfg['states']}
    missing=expected-{(r['task_id'],r['condition']) for r in reused}
    assert missing=={('ChestX_ep04','learned_RAW_self_reference')}
    extra_pins={str(ROOT/p['run']/'metadata.json'):p['metadata_sha256'] for p in prior_attempts}
    for r in reused:
        for key in ['records','outputs']:
            original=reuse/r[key];assert sha(original)==r[key+'_sha256']
            dest=run/r[key];dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(original,dest)
            extra_pins[str(original)]=sha(original)
        r['reused_from_run']=str(reuse.relative_to(ROOT))
    old_smokes=read(reuse/'smoke.json');assert old_smokes['status']=='passed' and len(old_smokes['tasks'])==4
    write(run/'reused_smoke.json',old_smokes);extra_pins[str(reuse/'smoke.json')]=sha(reuse/'smoke.json')
    for name, command in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff']),
                          ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    m = dict(status='registered_before_GPU', registered_UTC=datetime.now(timezone.utc).isoformat(), config=cfg,
             source_hashes=sources, parent_hashes={str(p): sha(p) for p in pinned},
             artifacts={n: sha(run / n) for n in ['tasks.json', 'images.json', 'splits.json', 'targets.npz', 'inputs.json']},
             imported_source_sha256=pm['imported_source_sha256'], weights=pm['weights'], weights_sha256=pm['weights_sha256'],
             source_provenance=pm['source_provenance'], git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
             python=sys.version, numpy=np.__version__, torch=torch.__version__, command=[sys.executable, *sys.argv],
             CPU_prepare_seconds=time.monotonic()-started, CPU_permutation_replays=400,
             new_fits=0, optimizer_updates=0, failures=[], stages={},prior_attempts=prior_attempts,
             reuse_rows=reused,missing_states=[list(v) for v in sorted(missing)],
             prior_GPU_seconds=sum(p['GPU_stage_wall_seconds'] for p in prior_attempts))
    m['parent_hashes'].update(extra_pins)
    m['artifacts']['reused_smoke.json']=sha(run/'reused_smoke.json')
    for r in reused:
        for key in ['records','outputs']:m['artifacts'][r[key]]=r[key+'_sha256']
    write(run / 'metadata.json', m); write(run / 'registered_metadata.json', m)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(dict(status=m['status'], run=str(run.relative_to(ROOT)), CPU_seconds=m['CPU_prepare_seconds'])), flush=True)


def rng_hash():
    return dict(cpu=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                cuda=hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest())


def make_trainable(model):
    for n, p in model.named_parameters():
        p.requires_grad_(bool(base.adaptation_group(n)))
    assert sum(p.requires_grad for p in model.parameters()) == 145


def point_pass(model, params, support, labels, q, order):
    index = torch.as_tensor(order, device='cuda')
    params.aux_container = {'label': labels[index]}
    z = model(support[index, 0], label=labels[index], params=params)
    hard = F.cross_entropy(z, labels[index])
    soft = -(q[index] * F.log_softmax(z.float(), dim=1)).sum(1).mean()
    loss = .5*hard + .5*soft
    assert torch.isfinite(loss)
    values = dict(point_loss=float(loss.detach()), hardCE=float(hard.detach()), softCE=float(soft.detach()))
    output = z.detach().float().cpu().numpy()
    params.aux_container = {}
    return values, output


def execute(run):
    m = read(run / 'metadata.json'); cfg = m['config']; b = cfg['budget']
    assert m['status'] == 'registered_before_GPU' and not m['stages']
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(b['physical_GPU'])
    assert os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == 'expandable_segments:True'
    timer(b['total_GPU_seconds_including_failures']-m['prior_GPU_seconds']-b['termination_margin_seconds']); started = time.monotonic()
    progress = dict(status='running', smoke_tasks=3, fixed_states=7, evaluated_rows=700,
                    reused_fixed_states=7,new_fixed_states=0,reused_initial_smokes=3,new_initial_smokes=0,
                    command=[sys.executable, *sys.argv], environment={k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'PYTORCH_CUDA_ALLOC_CONF', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']})
    m['stages']['execute'] = progress; m['status'] = 'running'
    def save():
        progress['elapsed_seconds'] = time.monotonic()-started
        progress['peak_host_RSS_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        assert progress['peak_host_RSS_bytes'] <= b['host_memory_GiB']*2**30
        if torch.cuda.is_initialized():
            progress['peak_GPU_reserved_bytes'] = torch.cuda.max_memory_reserved()
        write(run / 'metadata.json', m)
    save()
    try:
        verify(run, m); torch.set_num_threads(b['CPU_threads'])
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(b['allocator_GiB']*2**30/torch.cuda.get_device_properties(0).total_memory)
        free, _ = torch.cuda.mem_get_info(); assert free > 3.1*2**30
        progress.update(GPU_name=torch.cuda.get_device_name(), CUDA_build=torch.version.cuda, initial_free_bytes=free)
        (run / 'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        clip_state = torch.jit.load(str(ROOT / m['weights']), map_location='cpu').state_dict()
        tasks = read(run / 'tasks.json'); images = read(run / 'images.json'); splits = read(run / 'splits.json')
        inputs = {x['task_id']: x for x in read(run / 'inputs.json')}; targets = npdata(run / 'targets.npz')
        out = run / 'outputs'; out.mkdir(exist_ok=True)
        reused={(r['task_id'],r['condition']) for r in m['reuse_rows']}
        active_ids={tid for tid,c in m['missing_states']}
        with torch.autograd.graph.saved_tensors_hooks(pack_attention_tensor, unpack_attention_tensor):
            # All four initial stochastic forward checks precede formal comparisons.
            smokes=[r for r in read(run/'reused_smoke.json')['tasks'] if r['task_id'] not in active_ids]
            assert len(smokes)==3
            for task in [t for t in tasks if t['task_id'] in active_ids]:
                tid = task['task_id']; item = inputs[tid]
                views, hashes = image_tensors(task, images, read(item['probe_input_path'])['interventions'])
                assert hashes == item['input_hashes']
                model, params, initial, names = quiet_model(task, clip_state); make_trainable(model)
                before = full_state_hash(model); support = views[:25].cuda()
                labels = torch.arange(5, device='cuda').repeat_interleave(5)
                q = torch.as_tensor(targets[tid+'__point_q'], dtype=torch.float32, device='cuda')
                original = read(item['trajectory'])['trajectory'][0]
                base.set_seed(task['optimizer_seed'])
                _, z = point_pass(model, params, support, labels, q, original['support_permutation'])
                np.testing.assert_array_equal(z, np.asarray(original['training_logits']))
                before_rng = rng_hash(); block = views[original['auxiliary_indices'][:5]].cuda()
                with functional_evaluation(model, params) as forward:
                    a = forward(block[:,0]); v = forward(block[:,1])
                    assert a.shape == v.shape == (5,5) and torch.isfinite(a).all() and torch.isfinite(v).all()
                    del a, v
                del forward
                assert rng_hash() == before_rng and full_state_hash(model) == before
                assert all(p.grad is None for p in model.parameters())
                smokes.append(dict(task_id=tid, initial_point_logits_byte_exact=True, unchanged_full_state=True, auxiliary_RNG_unchanged=True))
                progress['smoke_tasks'] += 1;progress['new_initial_smokes']+=1;save()
                del model, params, initial, support, labels, q, z, block, views
                gc.collect(); torch.cuda.empty_cache()
                assert torch.cuda.memory_allocated()<128*2**20
            write(run / 'smoke.json', dict(status='passed', tasks=smokes))
            with (run / 'conditions.jsonl').open('x') as stream:
                for rr in m['reuse_rows']:stream.write(json.dumps(rr)+'\n')
                stream.flush()
                for task in tasks:
                    if task['task_id'] not in active_ids:continue
                    tid = task['task_id']; item = inputs[tid]; split = splits[tid]
                    trace = read(item['trajectory'])['trajectory']
                    views, hashes = image_tensors(task, images, read(item['probe_input_path'])['interventions'])
                    assert hashes == item['input_hashes']
                    for condition in cfg['states']:
                        if (tid,condition) in reused:continue
                        tick = time.monotonic(); st = item['states'][condition]
                        model, params, initial, names = quiet_model(task, clip_state); make_trainable(model)
                        assert state_hash(initial, names) == item['initial_hash']
                        ck = torch.load(st['path'], map_location='cpu', weights_only=True)
                        with torch.no_grad():
                            for n, p in model.named_parameters():
                                if n in names:
                                    assert torch.equal(initial[n], ck['initial'][n])
                                    p.copy_(ck['trained'][n].to(device=p.device, dtype=p.dtype))
                        assert state_hash({n:p.detach().cpu() for n,p in model.named_parameters() if n in names}, names) == st['trained_hash']
                        del ck
                        before = full_state_hash(model); support = views[:25].cuda()
                        labels = torch.arange(5, device='cuda').repeat_interleave(5)
                        q = torch.as_tensor(targets[tid+'__point_q'], dtype=torch.float32, device='cuda')
                        rt = torch.as_tensor(targets[tid+'__real'], dtype=torch.float32, device='cuda')
                        anchor_q = torch.as_tensor(targets[tid+'__native_anchor'], dtype=torch.float32, device='cuda')
                        allowed = set(range(25)) | set(split['U40']); excluded = set(split['E'])
                        base.set_seed(task['optimizer_seed']); records=[]; point_logits=[]; aux_logits=[]
                        for step, old in enumerate(trace):
                            before_rng = rng_hash()
                            point, z = point_pass(model, params, support, labels, q, old['support_permutation'])
                            point_rng = rng_hash(); ids = old['auxiliary_indices']; view = old['view']
                            assert ids == split['schedules']['U40'][step] and view == step%2
                            assert set(ids) <= allowed and not set(ids) & excluded
                            response = 0.; anchor = 0.; az = []
                            for start in range(0,25,5):
                                use = ids[start:start+5]; block = views[use].cuda()
                                index = torch.as_tensor(use, device='cuda')
                                with functional_evaluation(model, params) as forward:
                                    a = forward(block[:,0]); v = forward(block[:,view+1])
                                    response_loss, _ = auxiliary_loss(a,v,rt[index,view],rt[index,view],split['denominator'],split['denominator'],'pure_common')
                                    response += float(response_loss.detach())*(5/25)
                                    if start >= 10:
                                        assert set(use) <= set(split['U40'])
                                        kl = F.kl_div(F.log_softmax(a.float(),dim=1),anchor_q[index],reduction='batchmean')
                                        anchor += float(kl.detach())*(5/15); del kl
                                    az.extend(torch.stack([a.detach(),v.detach()],dim=1).float().cpu().numpy())
                                    del a,v,response_loss
                                del forward
                                del block,index
                            assert rng_hash() == point_rng
                            point_logits.append(z); aux_logits.append(np.asarray(az))
                            total = point['point_loss']+.05*response+anchor
                            assert np.isfinite(total)
                            records.append(dict(step=step, **point, response_loss=response, anchor_loss=anchor,
                                                J_actual=total, support_permutation=old['support_permutation'],
                                                auxiliary_indices=ids, view=view, RNG_before_point=before_rng,
                                                RNG_after_point=point_rng, auxiliary_RNG_unchanged=True))
                            progress['evaluated_rows'] += 1
                            if step%20 == 0: save()
                        assert full_state_hash(model) == before and all(p.grad is None for p in model.parameters())
                        assert model.training and all(not x.merged for x in model.modules() if hasattr(x,'w_lora_A'))
                        rp = out / (tid+'_'+condition+'.json'); write(rp,records)
                        zp = out / (tid+'_'+condition+'.npz'); np.savez_compressed(zp,training=np.asarray(point_logits),auxiliary=np.asarray(aux_logits))
                        torch.cuda.synchronize()
                        row = dict(task_id=tid,dataset=task['dataset'],condition=condition,
                                   records=str(rp.relative_to(run)),records_sha256=sha(rp),
                                   outputs=str(zp.relative_to(run)),outputs_sha256=sha(zp),
                                   trained_hash=st['trained_hash'],full_state_unchanged=True,all_gradients_None=True,
                                   point_image_forwards=2500,auxiliary_image_forwards=5000,E_image_forwards=0,
                                   seconds=time.monotonic()-tick)
                        stream.write(json.dumps(row)+'\n'); stream.flush()
                        progress['fixed_states'] += 1;progress['new_fixed_states']+=1;save()
                        print(json.dumps(dict(fixed_states=progress['fixed_states'],task_id=tid,condition=condition,elapsed_seconds=progress['elapsed_seconds'])),flush=True)
                        del model,params,initial,support,labels,q,rt,anchor_q,z,point_logits,aux_logits
                        gc.collect(); torch.cuda.empty_cache()
                    del views
        progress['status']='completed';m['status']='completed_pending_CPU_audit';save()
    except BaseException as exc:
        progress['status']='failed';m['status']='technical_failure'
        m['failures'].append(dict(type=type(exc).__name__,message=str(exc)));save();raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)


def logp(x):
    x=x-x.max(-1,keepdims=True)
    return x-np.log(np.exp(x).sum(-1,keepdims=True))


def analyze(run):
    started=time.monotonic();m=read(run/'metadata.json');assert m['status']=='completed_pending_CPU_audit'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';verify(run,m)
    rr=rows(run/'conditions.jsonl');assert len(rr)==8 and read(run/'smoke.json')['status']=='passed'
    bank=npdata(run/'targets.npz');splits=read(run/'splits.json');by={};maxerrs=dict(softCE=0.,hardCE=0.,response=0.,anchor=0.);count=0
    for item in rr:
        assert sha(run/item['records'])==item['records_sha256'] and sha(run/item['outputs'])==item['outputs_sha256']
        records=read(run/item['records']);z=npdata(run/item['outputs']);tid=item['task_id'];split=splits[tid]
        assert len(records)==100 and z['training'].shape==(100,25,5) and z['auxiliary'].shape==(100,25,2,5)
        assert item['E_image_forwards']==0 and item['full_state_unchanged'] and item['all_gradients_None']
        q=bank[tid+'__point_q'].astype(np.float32);rt=bank[tid+'__real'].astype(np.float32);aq=bank[tid+'__native_anchor'].astype(np.float32)
        for i,r in enumerate(records):
            order=r['support_permutation'];ids=r['auxiliary_indices'];assert sorted(order)==list(range(25))
            assert ids==split['schedules']['U40'][i] and not set(ids)&set(split['E']) and r['step']==i
            lp=logp(z['training'][i].astype(float));soft=float(-(q[order]*lp).sum(1).mean());hard=float(-lp[np.arange(25),np.asarray(order)//5].mean())
            d=z['auxiliary'][i,:,1].astype(float)-z['auxiliary'][i,:,0].astype(float)
            response=float(np.square(np.exp(logp(d))-.2-rt[ids,i%2]).mean()/split['denominator'])
            qq=aq[np.asarray(ids[10:])];anchor=float((qq*(np.log(qq.astype(float))-logp(z['auxiliary'][i,10:,0].astype(float)))).sum(1).mean())
            for k,v,key,tol in [('softCE',soft,'softCE',2e-6),('hardCE',hard,'hardCE',.006),('response',response,'response_loss',3e-5+1e-3*abs(response)),('anchor',anchor,'anchor_loss',3e-6+1e-5*abs(anchor))]:
                err=abs(v-r[key]);maxerrs[k]=max(maxerrs[k],err);assert err<tol
            assert abs(r['point_loss']-(.5*r['hardCE']+.5*r['softCE']))<1e-6
            assert abs(r['J_actual']-(r['point_loss']+.05*r['response_loss']+r['anchor_loss']))<1e-10
            assert r['auxiliary_RNG_unchanged'];count+=1
        by[(tid,item['condition'])]=records
    results=[]
    for task in read(run/'tasks.json'):
        tid=task['task_id'];w=by[(tid,'known_RAW_full_witness')];l=by[(tid,'learned_RAW_self_reference')]
        for a,b in zip(w,l):
            for k in ['RNG_before_point','RNG_after_point','support_permutation','auxiliary_indices','view']:
                assert a[k]==b[k]
        means=lambda rs:{k:float(np.mean([r[k] for r in rs])) for k in ['point_loss','response_loss','anchor_loss','J_actual']}
        wm,lm=means(w),means(l);delta={k:wm[k]-lm[k] for k in wm};tol=m['config']['operator']['numerical_comparison_tolerance']
        results.append(dict(task_id=tid,dataset=task['dataset'],witness=wm,learned=lm,witness_minus_learned=delta,
                            witness_lower_actual_objective=delta['J_actual'] < -tol,
                            learned_lower_actual_objective=delta['J_actual'] > tol,
                            matched_RNG_and_sampling_exact=True))
    assert count==800
    out=dict(status='completed_audited_pending_interpretation',results=results,
             audit=dict(status='passed',fixed_states=8,records=800,initial_stochastic_byte_exact_smokes=4,
                        matched_RNG_and_sampling_exact=True,max_reconstruction_errors=maxerrs,no_parameter_updates=True,E_image_forwards=0),
             resources=dict(GPU_stage_wall_seconds=m['GPU_stage_wall_seconds'],prior_failed_GPU_seconds=m['prior_GPU_seconds'],
                            prior_GPU_scope='Bothpriorattemptsinfull,includingsevenvalidreusedstates;noGPUtimeomitted.',
                            total_GPU_seconds=m['GPU_stage_wall_seconds']+m['prior_GPU_seconds'],GPU_cap_seconds=m['config']['budget']['total_GPU_seconds_including_failures'],
                            CPU_audit_seconds=time.monotonic()-started,peak_GPU_reserved_bytes=m['stages']['execute']['peak_GPU_reserved_bytes'],
                            peak_host_RSS_bytes=m['stages']['execute']['peak_host_RSS_bytes'],new_fits=0),
             scope=m['config']['operator']['statistics'],new_method_claim=False,goal_complete=False)
    assert out['resources']['total_GPU_seconds']<=m['config']['budget']['total_GPU_seconds_including_failures']
    out['audit'].update(reused_fixed_states=7,new_fixed_states=1,reused_initial_smokes=3,new_initial_smokes=1)
    write(run/'summary.json',out);m.update(status='completed_audited',summary_sha256=sha(run/'summary.json'));write(run/'metadata.json',m)
    write(ROOT/'experiments/results/reachable_stochastic_objective_20261022.json',dict(run=str(run.relative_to(ROOT)),**out))
    print(json.dumps(out,ensure_ascii=False),flush=True)


def pipeline(run):
    m=read(run/'metadata.json');assert m['status']=='registered_before_GPU'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(m['config']['budget']['physical_GPU']),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    started=time.monotonic()
    with (run/'GPU_evaluation.log').open('w') as output:
        try:
            subprocess.run([sys.executable,__file__,'execute','--run',str(run)],cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT,
                           timeout=m['config']['budget']['total_GPU_seconds_including_failures']-m['prior_GPU_seconds'],check=True)
        except BaseException as exc:
            m=read(run/'metadata.json');m['GPU_stage_wall_seconds']=time.monotonic()-started
            m['status']='technical_failure'
            m['pipeline_error']=dict(type=type(exc).__name__,message=str(exc));write(run/'metadata.json',m);raise
    m=read(run/'metadata.json');m['GPU_stage_wall_seconds']=time.monotonic()-started;write(run/'metadata.json',m)
    analyze(run)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','execute','analyze','pipeline']);parser.add_argument('--run',type=Path)
    args=parser.parse_args()
    if args.stage=='prepare':prepare()
    else:
        assert args.run is not None
        {'execute':execute,'analyze':analyze,'pipeline':pipeline}[args.stage](args.run.resolve())
