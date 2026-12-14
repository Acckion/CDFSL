"""Independent arithmetic replay of saved observer proposals and measurements."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()


def expansion(m, radius, dilate):
    h, w = m.shape
    pad = np.pad(m, radius, mode='edge')
    answer = np.zeros_like(m) if dilate else np.ones_like(m)
    for y in range(2 * radius + 1):
        for x in range(2 * radius + 1):
            if dilate: answer |= pad[y:y+h, x:x+w]
            else: answer &= pad[y:y+h, x:x+w]
    return answer


def measurements(rgb, m, radius):
    image = rgb.astype(float)
    luminance = (image[..., 0] * .299 + image[..., 1] * .587 + image[..., 2] * .114) / 255
    dy = np.empty_like(luminance); dx = np.empty_like(luminance)
    dy[1:-1] = (luminance[2:] - luminance[:-2]) / 2
    dy[0] = luminance[1] - luminance[0]; dy[-1] = luminance[-1] - luminance[-2]
    dx[:, 1:-1] = (luminance[:, 2:] - luminance[:, :-2]) / 2
    dx[:, 0] = luminance[:, 1] - luminance[:, 0]; dx[:, -1] = luminance[:, -1] - luminance[:, -2]
    edges = np.sqrt(dx * dx + dy * dy)
    outside = expansion(m, radius, True) & ~m
    if np.count_nonzero(m) < 8 or np.count_nonzero(outside) < 8:
        return np.array([np.nan, np.nan, m.mean()])
    return np.array([luminance[m].mean() - luminance[outside].mean(),
                     edges[m].mean() - edges[outside].mean(), m.mean()])


def close(a, b):
    np.testing.assert_allclose(np.array(a, dtype=float), np.array(b, dtype=float), rtol=1e-6, atol=1e-8, equal_nan=True)


def overlap(a, b):
    return float((a & b).sum() / (a | b).sum())


def main():
    run = Path(sys.argv[1]).resolve()
    meta = json.loads((run / 'metadata.json').read_text())
    assert meta['status'] == 'completed'
    cfg = meta['config']
    panel = json.loads((run / 'panel.json').read_text())
    for file, expected in [(run / 'run_observer_reference_pilot.py', meta['runner_sha256']),
                           (run / 'observer_reference_pilot.json', meta['config_sha256']),
                           (run / 'OBSERVER_REFERENCE_PILOT.md', meta['protocol_sha256'])]:
        assert digest(file) == expected
    for item in meta['weights'].values(): assert digest(item['path']) == item['sha256']
    cache = {}
    for k, row in enumerate(panel):
        assert digest(row['path']) == row['file_sha256']
        disk = row['disk']
        root = Path(__file__).resolve().parents[1]
        index_path = root / 'datasets' / disk / 'novel.json'
        manifest_path = index_path.with_name(cfg['manifest'])
        assert digest(index_path) == meta['data_sources'][row['dataset']]['index_sha256']
        assert digest(manifest_path) == meta['data_sources'][row['dataset']]['manifest_sha256']
        manifest = json.loads(manifest_path.read_text()); ep = manifest['episodes'][cfg['episode']]
        assert row['image_id'] == ep['support'][row['class_slot']][row['support_position']]
        assert row['image_id'] not in [v for q in ep['query'] for v in q]
        for view in ['original', 'flip', 'repeat']:
            fp = run / f'{k:03d}_{view}.npz'
            if not fp.exists(): continue
            rec = json.loads(fp.with_suffix('.json').read_text())
            assert digest(fp) == rec['cache_sha256']
            d = np.load(fp)
            assert len(d['masks']) == len(d['descriptors']) == rec['candidate_count']
            if 'proposal_metadata' in rec:
                assert len(rec['proposal_metadata']) == rec['sam_returned_count']
                eligible = sum(cfg['min_area_fraction'] <= p['area_fraction'] <= cfg['max_area_fraction'] for p in rec['proposal_metadata'])
                assert eligible == rec['area_accepted_count']
                assert rec['candidate_count'] <= min(cfg['max_candidates'], eligible)
            assert np.isfinite(d['patch_features']).all() and np.isfinite(d['descriptors']).all()
            cache[k, view] = {name: d[name] for name in d.files}
    byrow = {r['row']: r for r in json.loads((run / 'per_image.json').read_text())}
    checked = 0
    for disk, canonical in cfg['datasets'].items():
        reference_file = json.loads((run / (disk + '_reference.json')).read_text())
        ids = [k for k, row in enumerate(panel) if row['disk'] == disk]
        available = [k for k in ids if len(cache[k, 'original']['descriptors'])]
        choices = []
        if len(available) > 1:
            for k in available:
                for j, desc in enumerate(cache[k, 'original']['descriptors']):
                    score = sum(float(np.max(cache[q, 'original']['descriptors'] @ desc)) for q in available if q != k) / (len(available)-1)
                    choices.append({'row': k, 'candidate': j, 'score': score})
            best = max(choices, key=lambda v: v['score'])
            ref = cache[best['row'], 'original']['descriptors'][best['candidate']]
        elif meta['smoke'] and len(available) == 1:
            best = {'row': available[0], 'candidate': 0, 'score': 1.}
            ref = cache[available[0], 'original']['descriptors'][0]
        else: best = None; ref = None
        stored = reference_file['reference']
        assert (stored is None) == (best is None)
        if best:
            assert (stored['row'], stored['candidate']) == (best['row'], best['candidate'])
            close(stored['score'], best['score'])
        assert len(choices) == len(reference_file['candidate_medoid_scores'])
        for original, recorded in zip(choices, reference_file['candidate_medoid_scores']):
            assert original['row'] == recorded['row'] and original['candidate'] == recorded['candidate']
            close(original['score'], recorded['score'])
        for k in ids:
            record = byrow[k]; selections = {}
            for view in ['original', 'flip', 'repeat']:
                if (k, view) not in cache: continue
                data = cache[k, view]; selected = record['selected'][view]
                if ref is None or not len(data['descriptors']):
                    assert selected is None
                    continue
                j = int(np.argmax(data['descriptors'] @ ref))
                assert selected['candidate'] == j
                close(selected['similarity'], data['descriptors'][j] @ ref)
                mask = data['masks'][j]; rgb = data['rgb']
                a = measurements(rgb, mask, cfg['ring_radius'])
                close(selected['attributes'], a)
                close(selected['eroded_attributes'], measurements(rgb, expansion(mask, 1, False), cfg['ring_radius']))
                close(selected['dilated_attributes'], measurements(rgb, expansion(mask, 1, True), cfg['ring_radius']))
                selections[view] = (mask, a)
                checked += 1
            if 'original' not in selections: continue
            m, a = selections['original']
            rgb = cache[k, 'original']['rgb']
            close(record['fixed_mask_flip_abs_drift'], np.abs(measurements(rgb[:, ::-1], m[:, ::-1], cfg['ring_radius']) - a))
            if 'flip' in selections:
                fm, fa = selections['flip']
                close(record['flip_iou'], overlap(m, fm[:, ::-1]))
                close(record['flip_abs_drift'], np.abs(fa-a))
                close(record['best_proposal_flip_iou'], max(overlap(m, mm[:, ::-1]) for mm in cache[k, 'flip']['masks']))
            if 'repeat' in selections:
                rm, ra = selections['repeat']
                close(record['repeat_iou'], overlap(m, rm)); close(record['repeat_abs_drift'], np.abs(ra-a))
    assert meta['query_images_loaded'] == 0 and not meta['training']
    stored_summary = json.loads((run / 'summary.json').read_text())
    for canonical in cfg['datasets'].values():
        rows = [r for r in byrow.values() if r['dataset'] == canonical]
        attrs = np.array([r['selected']['original']['attributes'] for r in rows if r['selected'].get('original') is not None], dtype=float).reshape(-1, 3)
        diffs = np.array([r['flip_abs_drift'] for r in rows if r['flip_abs_drift'] is not None], dtype=float).reshape(-1, 3)
        stored = stored_summary[canonical]
        assert stored['images'] == len(rows) and stored['original_selected'] == len(attrs) and stored['flip_pairs'] == len(diffs)
        spread = np.nanstd(attrs, axis=0) if len(attrs) else np.full(3, np.nan)
        close(stored['cross_image_std'], spread)
        if len(diffs):
            close(stored['median_flip_iou'], np.median([r['flip_iou'] for r in rows if r['flip_iou'] is not None]))
            med = np.nanmedian(diffs, axis=0)
            close(stored['median_attribute_abs_drift'], med)
            relative = np.full(3, np.nan)
            np.divide(med, spread, out=relative, where=spread > 1e-12)
            close(stored['median_drift_over_cross_image_std'], relative)
    report = {'status': 'passed', 'observations_checked': checked, 'cached_observations': len(cache),
              'model_forward_recomputed': False, 'semantic_correctness_certified': False,
              'auditor_sha256': digest(Path(__file__)), 'query_images_loaded': 0}
    (run / 'independent_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__': main()
