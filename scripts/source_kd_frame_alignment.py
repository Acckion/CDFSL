"""Source-only frame control; CPU text forward, no target fitting or image forward."""
import argparse
from datetime import datetime, timezone
import os
import platform
import subprocess
import time

import numpy as np

from source_visual_relation_kd import ROOT, read, write, sha, timer, normalized, relation_np


CONFIG = ROOT / 'experiments/configs/source_kd_frame_alignment.json'


def frame_metrics(original, changed, rotation):
    before = float(np.square(changed-original).sum(1).mean())
    after = float(np.square(changed@rotation-original).sum(1).mean())
    return dict(mean_squared_distance_before=before, mean_squared_distance_after=after,
                removed_fraction=1-after/before,
                mean_cosine_before=1-before/2, mean_cosine_after=1-after/2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['register', 'analyze'])
    args = parser.parse_args()
    cfg = read(CONFIG)
    run = ROOT / cfg['parent_run']
    parent = read(run / 'registration.json')['config']
    timer(cfg['CPU_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert read(run / 'aggregate_audit.json')['status'] == 'passed'
    registration_path = run / 'frame_alignment_registration.json'
    paths = [ROOT / parent['source_run'] / 'source_features.npz',
             run / 'source_real_features.npz', run / 'source_shuffle_features.npz',
             run / 'tasks.json', run / 'target_records.json', ROOT / parent['weights'],
             ROOT / 'clip_baseline/clip/model.py', ROOT / 'clip_baseline/clip/clip.py',
             ROOT / 'clip_baseline/coop_lora_trainer.py',
             ROOT / parent['qwen_run'] / 'source_qwen_features.npz']
    if args.stage == 'register':
        assert not registration_path.exists()
        write(registration_path, dict(
            status='registered_before_frame_outputs', UTC=datetime.now(timezone.utc).isoformat(), config=cfg,
            source_hashes={str(p): sha(p) for p in [CONFIG, __file__]},
            input_hashes={str(p): sha(p) for p in paths},
            parent_environment=str(run / 'environment.json'),
            git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            command='env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 .conda/envs/cdfsl/bin/python scripts/source_kd_frame_alignment.py analyze',
            original_KD_outcomes_already_read=True, frame_outputs_not_yet_computed=True,
        ))
        print('Source-only frame diagnostic registered.')
        return
    start = time.monotonic()
    reg = read(registration_path)
    amendment_path = run / 'frame_alignment_technical_amendment.json'
    source_hashes = dict(reg['source_hashes'])
    if amendment_path.exists():
        amendment = read(amendment_path)
        assert sha(run / 'frame_alignment_attempt01_source.py') == source_hashes[str(ROOT / 'scripts/source_kd_frame_alignment.py')]
        assert amendment['registration_sha256'] == sha(registration_path)
        assert amendment['new_source_sha256'] == sha(__file__)
        source_hashes[str(ROOT / 'scripts/source_kd_frame_alignment.py')] = amendment['new_source_sha256']
    for path, digest in {**source_hashes, **reg['input_hashes']}.items():
        assert sha(path) == digest, path
    with np.load(paths[0]) as z:
        original = {s: normalized(z[s+'_X']) for s in ['train', 'validation']}
    with np.load(paths[-1]) as z:
        teacher = {s: normalized(z[s+'_V']) for s in ['train', 'validation']}
    features, rotations, source_metrics = {}, {}, {}
    for arm in ['real', 'shuffle']:
        with np.load(run / f'source_{arm}_features.npz') as z:
            features[arm] = {s: normalized(z[s]) for s in ['train', 'validation']}
        u, singular, vt = np.linalg.svd(features[arm]['train'].T@original['train'], full_matrices=False)
        rotation = u@vt
        rotations[arm] = rotation
        orthogonality = float(np.max(np.abs(rotation.T@rotation-np.eye(512))))
        assert orthogonality < 1e-10
        source_metrics[arm] = dict(orthogonality_max_abs=orthogonality,
                                  source_cross_cov_min_singular=float(singular[-1]),
                                  splits={s: frame_metrics(original[s], features[arm][s], rotation) for s in original})
        # Existing fixed16image batches; compare exact relation objectives before/after.
        batches = np.random.default_rng(20261026).permutation(256).reshape(-1, 16)
        before, after = [], []
        for batch in batches:
            target = relation_np(teacher['validation'][batch])
            before.append(float(np.square(relation_np(features[arm]['validation'][batch])-target).mean()))
            after.append(float(np.square(relation_np(features[arm]['validation'][batch]@rotation)-target).mean()))
        source_metrics[arm]['validation_relation_loss_before'] = float(np.mean(before))
        source_metrics[arm]['validation_relation_loss_after'] = float(np.mean(after))
        assert max(abs(a-b) for a,b in zip(before, after)) < 1e-12
    np.savez_compressed(run / 'source_frame_rotations.npz', **rotations)

    # Source maps are fixed and saved before any target score or target label accounting.
    import torch
    import compare_adaptation as baseline
    import clip
    from clip.model import build_model
    from loralib.utils import apply_lora
    torch.set_num_threads(cfg['CPU_threads'])
    state = torch.jit.load(str(ROOT / parent['weights']), map_location='cpu').state_dict()
    # The imported CustomCLIP.forward overrides the pretrained CLIP temperature.
    # Its unchanged 5-shot readout multiplies cosine scores by4,not exp(logit_scale).
    scale = 4.0
    params = baseline.baseline_options(5)
    model = build_model(state)
    apply_lora(params, model)
    assert all(torch.count_nonzero(value).item() == 0 for name,value in model.named_parameters() if name.endswith('w_lora_B'))
    model = model.float().eval()
    tasks = read(run / 'tasks.json')
    names = list(dict.fromkeys(name for task in tasks for name in task['class_names']))
    prompts = ['a photo of a ' + name.replace('_', ' ') + '.' for name in names]
    tokens = clip.tokenize(prompts)
    with torch.inference_mode():
        encoded = []
        for lo in range(0, len(tokens), 10):
            tok = tokens[lo:lo+10]
            params.aux_container = {}
            x = model.token_embedding(tok).half().float()+model.positional_embedding.float()
            x = model.transformer(x.permute(1,0,2), params=params).permute(1,0,2)
            x = model.ln_final(x)
            x = x[torch.arange(len(tok)), tok.argmax(-1)]@model.text_projection
            encoded.append(x.double().numpy())
        text = normalized(np.concatenate(encoded))
    name_rows = {name:i for i,name in enumerate(names)}
    record_by = {(r['task_id'],r['condition']):r for r in read(run / 'target_records.json')}
    rows, smoke, max_gram_error = [], [], 0.0
    truth = np.repeat(np.arange(5), 15)
    for task in tasks:
        options = task['cached']['options']
        assert options['ctx_init'] == 'a photo of a' and options['n_ctx'] == 4 and options['ctp'] == 'end' and options['n_shot'] == 5
        assert sha(task['cached']['output']) == task['cached']['output_sha256']
        text_task = text[[name_rows[name] for name in task['class_names']]]
        with np.load(task['cached']['output']) as z:
            original_features = normalized(z['frozen_F'])
            original_logits = z['initial_logits'].astype(np.float64)/scale
        original_scores = original_features@text_task.T
        reconstruction = {'baseline': dict(max_abs_cosine_score_error=float(np.max(np.abs(original_scores-original_logits))),
                                          changed_argmax_count=int(np.sum(original_scores.argmax(1)!=original_logits.argmax(1))))}
        scores = {'baseline_CPU':original_scores}
        geometries = {}
        for arm in ['real','shuffle']:
            record = record_by[task['task_id'],arm]
            output = run / record['output']
            assert sha(output) == record['output_sha256']
            with np.load(output) as z:
                changed = normalized(z['frozen_features'])
                logits = z['initial_logits'].astype(np.float64)/scale
            scores[arm+'_CPU'] = changed@text_task.T
            scores[arm+'_rotated_CPU'] = changed@rotations[arm]@text_task.T
            reconstruction[arm] = dict(max_abs_cosine_score_error=float(np.max(np.abs(scores[arm+'_CPU']-logits))),
                                       changed_argmax_count=int(np.sum(scores[arm+'_CPU'].argmax(1)!=logits.argmax(1))))
            transformed = changed@rotations[arm]
            gram_error = float(np.max(np.abs(changed@changed.T-transformed@transformed.T)))
            assert gram_error < 1e-10
            max_gram_error = max(max_gram_error,gram_error)
            geometries[arm] = frame_metrics(original_features,changed,rotations[arm])
        if task['episode_id'] == 0:
            smoke.append(dict(task_id=task['task_id'],reconstruction=reconstruction))
            write(run / 'frame_alignment_cpu_smoke.json',dict(status='in_progress',tasks=smoke))
            if any(v['max_abs_cosine_score_error']>0.002 for v in reconstruction.values()):
                write(run / 'frame_alignment_cpu_smoke.json',dict(status='interface_mismatch_stopped',tasks=smoke))
                raise RuntimeError('Registered CPU text reconstruction tolerance exceeded.')
        # Parent task order puts the four ep00smokes before any other task.
        elif len(smoke) != 4:
            raise AssertionError('All four smoke tasks must precede remaining output accounting.')
        counts = {key:int(np.sum(value[25:].argmax(1)==truth)) for key,value in scores.items()}
        rows.append(dict(task_id=task['task_id'],dataset=task['dataset'],geometry=geometries,
                         CPU_reconstruction=reconstruction,query_correct=counts))
    write(run / 'frame_alignment_cpu_smoke.json',dict(status='passed_approximate_not_bitexact',tasks=smoke))
    domains = parent['datasets']
    accuracy = {key:dict(mean_pp=sum(row['query_correct'][key] for row in rows)/60,
                         by_dataset_pp={d:sum(r['query_correct'][key] for r in rows if r['dataset']==d)/15 for d in domains})
                for key in rows[0]['query_correct']}
    target_geometry = {arm:{d:{key:float(np.mean([row['geometry'][arm][key] for row in rows if d=='all' or row['dataset']==d]))
                               for key in rows[0]['geometry'][arm]} for d in ['all']+domains} for arm in ['real','shuffle']}
    result = dict(status='completed_source_only_frame_diagnostic',date='2026-10-23',config=cfg,
                  source_metrics=source_metrics,target_geometry=target_geometry,approximate_CPU_text_accuracy=accuracy,
                  CPU_reconstruction={arm:dict(max_abs_cosine_score_error=max(r['CPU_reconstruction'][arm]['max_abs_cosine_score_error'] for r in rows),
                                               changed_argmax_count=sum(r['CPU_reconstruction'][arm]['changed_argmax_count'] for r in rows))
                                      for arm in ['baseline','real','shuffle']},
                  target_Gram_invariance_max_abs=max_gram_error,per_task_rows=rows,
                  registration_sha256=sha(registration_path),CPU_seconds=time.monotonic()-start,GPU_seconds=0,
                  technical_amendment_sha256=sha(amendment_path) if amendment_path.exists() else None,
                  environment=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,CUDA_visible=os.environ['CUDA_VISIBLE_DEVICES']),
                  new_neural_fits=0,new_classifier_fits=0,new_orthogonal_source_fits=2,
                  independent_confirmation=False,new_method_claim=False,goal_complete=False,
                  scope='Source-only geometric control and approximate initial text readout;no postrotation joint adaptation,no finalaccuracy remedy or causal explanation of the completed trajectory.')
    write(run / 'frame_alignment.json',result)
    write(ROOT / 'experiments/results/source_kd_frame_alignment_20261023.json',result)
    print({key:result[key] for key in ['source_metrics','target_geometry','approximate_CPU_text_accuracy','CPU_reconstruction','target_Gram_invariance_max_abs','CPU_seconds']})


if __name__ == '__main__':
    main()
