"""Report the completed fixed replication; no fitting, model loading or GPU calls."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'experiments/runs/20261020T235315_646862Z_evidence_response_replication'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arrays(path):
    with np.load(path) as a:
        return {k: a[k] for k in a.files}


def probability(a):
    z = a.astype(np.float64)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def main():
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    meta, summary, audit = [read(RUN / name) for name in ['metadata.json', 'summary.json', 'audit.json']]
    assert meta['status'] == 'completed_audited' and audit['status'] == 'passed'
    assert sha(RUN / 'summary.json') == meta['summary_sha256']
    assert sha(RUN / 'audit.json') == meta['audit_sha256']
    cfg = meta['config']
    datasets = cfg['datasets']
    episodes = summary['episodes']
    draws = np.random.default_rng(cfg['statistics']['seed']).integers(16, size=(8000, 4, 16))

    def matrix(get):
        return np.array([[get(e) for e in episodes if e['dataset'] == d] for d in datasets])

    def boot(v):
        return np.stack([v[i, draws[:, i]].mean(axis=1) for i in range(4)]).mean(axis=0)

    def paired(v):
        b = boot(v)
        return dict(mean=float(v.mean()), descriptive_CI95=np.quantile(b, [.025, .975]).tolist(),
                    by_dataset={d: float(v[i].mean()) for i, d in enumerate(datasets)})

    def normal(v):
        mean = float(v.mean())
        half = 1.96 * float(v.std(ddof=1)) / math.sqrt(len(v))
        # Independent standard-library arithmetic guards the report calculation.
        alt = sum(float(x) for x in v) / len(v)
        alt_half = 1.96 * math.sqrt(sum((float(x) - alt)**2 for x in v) / (len(v)-1) / len(v))
        assert abs(mean-alt) < 1e-10 and abs(half-alt_half) < 1e-10
        return dict(mean=mean, CI95=[mean-half, mean+half], half_width=half, episodes=len(v))

    accuracy = {c: matrix(lambda e: e['metrics'][c]['query_accuracy_pp']) for c in ['native', 'RAW_full', 'response']}
    fusion = {c: matrix(lambda e: e['fusion_accuracy_pp'][c]) for c in ['RAW_full', 'response']}
    domain_table = {d: {c: normal(v[i]) for c, v in accuracy.items()} for i, d in enumerate(datasets)}
    fusion_contrasts = {
        'native_plus_response_minus_native': paired(fusion['response']-accuracy['native']),
        'native_plus_RAW_minus_native': paired(fusion['RAW_full']-accuracy['native']),
        'native_plus_response_minus_native_plus_RAW': paired(fusion['response']-fusion['RAW_full'])}
    mse_relative = {}
    for k in ['support_response_MSE', 'query_response_MSE']:
        raw = matrix(lambda e: e['metrics']['RAW_full'][k])
        response = matrix(lambda e: e['metrics']['response'][k])
        ratio = 1-response.mean()/raw.mean()
        ci = np.quantile(1-boot(response)/boot(raw), [.025, .975])
        mse_relative[k] = dict(relative_reduction=float(ratio), descriptive_CI95=ci.tolist(),
                               definition='One minus ratio of equal-domain mean errors; reporting definition fixed after outcomes, not a new gate.')
    # Independently check secondary paired-bootstrap quantiles by scalar accumulation.
    for key, v in [('native_plus_response_minus_native', fusion['response']-accuracy['native']),
                   ('native_plus_RAW_minus_native', fusion['RAW_full']-accuracy['native']),
                   ('native_plus_response_minus_native_plus_RAW', fusion['response']-fusion['RAW_full'])]:
        scalar = np.zeros(8000)
        for i in range(4):
            for j in range(16):
                scalar += v[i, draws[:, i, j]] / 64
        np.testing.assert_allclose(np.quantile(scalar, [.025, .975]), fusion_contrasts[key]['descriptive_CI95'], atol=1e-10, rtol=0)

    inputs = {x['task_id']: x for x in read(RUN/'inputs.json')}
    targets = read(RUN/'targets.json')
    output_rows = [json.loads(x) for x in (RUN/'full_conditions.jsonl').read_text().splitlines()] + read(RUN/'baseline_outputs.json')
    outputs = {(x['task_id'], x['condition']): x for x in output_rows}
    decomposition = []
    max_identity_error = 0.
    for e in episodes:
        tid = e['task_id']
        item = inputs[tid]
        assert sha(RUN/item['teacher_path']) == item['teacher_sha256']
        teacher = arrays(RUN/item['teacher_path'])
        r = .5*(probability(teacher['changed'])-probability(teacher['original'])[:, :, None])
        rq = r[:, 25:]
        center = rq.mean(axis=0)
        den = targets[tid]['denominator']
        floor = float(np.mean((rq-center[None])**2)/den)
        # Pairwise variance identity uses an independent sum over teacher pairs.
        alt_floor = sum(float(np.mean((rq[f]-rq[g])**2)) for f in range(5) for g in range(5))/(50*den)
        assert abs(alt_floor-floor) < 1e-12
        td = teacher['changed'][:, 25:]-teacher['original'][:, 25:, None]
        td -= td.mean(axis=-1, keepdims=True)
        td = td.reshape(5, 75, -1)
        norm = np.linalg.norm(td, axis=-1, keepdims=True)
        units = np.divide(td, norm, out=np.zeros_like(td), where=norm > 1e-12)
        ceiling = float(np.linalg.norm(units.mean(axis=0), axis=-1).mean())
        row = dict(task_id=tid, dataset=e['dataset'], query_teacher_variance_floor=floor,
                   query_logit_mean_cosine_output_space_ceiling=ceiling, excess_MSE={})
        for c in accuracy:
            out = outputs[tid, c]
            assert sha(RUN/out['output']) == out['output_sha256']
            z = arrays(RUN/out['output'])
            s = probability(z['changed'][25:])-probability(z['original'][25:])[:, None]
            excess = float(np.mean((s-center)**2)/den)
            err = abs(excess+floor-e['metrics'][c]['query_response_MSE'])
            max_identity_error = max(max_identity_error, err)
            assert err < 1e-10
            assert e['metrics'][c]['query_logit_response_cosine'] <= ceiling+1e-10
            row['excess_MSE'][c] = excess
        decomposition.append(row)
    def dec_matrix(get):
        return np.array([[get(e) for e in decomposition if e['dataset'] == d] for d in datasets])
    floor_stats = paired(dec_matrix(lambda e: e['query_teacher_variance_floor']))
    excess_stats = {c: paired(dec_matrix(lambda e: e['excess_MSE'][c])) for c in accuracy}
    ceiling_stats = paired(dec_matrix(lambda e: e['query_logit_mean_cosine_output_space_ceiling']))
    strata = {name: dict(n=sum(e['strata'][name]['n'] for e in episodes),
                        correct={c: sum(e['strata'][name]['correct'][c] for e in episodes) for c in accuracy})
              for name in episodes[0]['strata']}
    changes = {c: {k: sum(e['native_changes'][c][k] for e in episodes) for k in ['breaks', 'rescues']} for c in accuracy}
    actual = dict(GPU_stage_seconds=audit['GPU_total_seconds'], GPU_stage_minutes=audit['GPU_total_seconds']/60,
                  peak_recorded_GPU_reserved_GiB=max(s['peak_GPU_reserved_bytes'] for s in meta['stages'].values())/1024**3,
                  peak_host_RSS_GiB=max(s['peak_host_RSS_bytes'] for s in meta['stages'].values())/1024**3,
                  CPU_prepare_seconds=meta['CPU_prepare_seconds'], CPU_analysis_seconds=meta['CPU_analysis_seconds'], CPU_audit_seconds=audit['CPU_seconds'])
    report = dict(per_dataset_accuracy=domain_table, per_dataset_CI_method='Descriptive mean +/-1.96*sample episode SD/sqrt(16), workspace reporting convention; one paired initialization/optimizer seed per episode, no independent seed replication.',
                  secondary_fixed_fusion_contrasts=fusion_contrasts, relative_MSE_reduction=mse_relative,
                  teacher_response_decomposition=dict(teacher_variance_floor=floor_stats, excess_MSE=excess_stats,
                      logit_mean_cosine_output_space_ceiling=ceiling_stats, per_episode=decomposition,
                      max_identity_error=max_identity_error,
                      scope='Exact output-space identity derived in the memo before outcomes; evaluated after outcomes. Floor/ceiling are not neural attainability bounds or classification guarantees. Not a new primary endpoint.'),
                  strata=strata, native_changes=changes, resources_actual=actual,
                  command=[sys.executable, *sys.argv], source_sha256=sha(Path(__file__)),
                  status='reporting_arithmetic_verified', no_fitting=True, no_GPU_forwards=True,
                  CPU_seconds=time.monotonic()-started)
    shutil.copyfile(__file__, RUN/'reporting_source.py')
    (RUN/'reporting.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='teacher_response_decomposition'}, ensure_ascii=False))
    print(json.dumps({k:v for k,v in report['teacher_response_decomposition'].items() if k!='per_episode'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
