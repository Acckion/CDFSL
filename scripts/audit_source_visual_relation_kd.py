"""Independent CPU checks for source KD acquisition and target classification."""
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def gram(x):
    x = np.asarray(x, dtype=np.float64)
    x /= np.sqrt(np.square(x).sum(1))[:, None]
    m = np.einsum('id,jd->ij', x, x)
    return m / np.sqrt(np.square(m).sum(1))[:, None]


def ridge(features):
    x = np.asarray(features, dtype=np.float64)
    x = x / np.sqrt(np.square(x).sum(1))[:, None]
    x -= x[:25].mean(0)
    x /= np.sqrt(np.square(x[:25]).sum(1).mean())
    target = np.eye(5)[np.repeat(np.arange(5), 5)] - .2
    # Primal SVD is independent from runner's dual ridge solve.
    u, s, vt = np.linalg.svd(x[:25], full_matrices=False)
    w = (vt.T * (s / (s*s + 1))) @ u.T @ target
    return x @ w + .2


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', required=True); args = p.parse_args(); run = ROOT / args.run
    reg = read(run / 'registration.json'); state = read(run / 'state.json')
    assert state['status'] == 'gpu_complete'
    assert state['target_fits_completed'] == 160 and state['source_conditions_completed'] == ['real', 'shuffle']
    for key in ['source_hashes', 'input_hashes']:
        for path, h in reg[key].items():
            assert sha(path) == h, path
    for key in ['manifest_hashes', 'pixel_file_hashes']:
        for path, h in reg[key].items():
            assert sha(run / path) == h, path
    records = read(run / 'target_records.json'); tasks = {t['task_id']: t for t in read(run / 'tasks.json')}
    assert len(records) == 160
    assert len({(r['task_id'], r['condition']) for r in records}) == 160
    truth = np.repeat(np.arange(5), 15)
    for row in records:
        assert row['steps'] == 100 and row['frozen_parameters_exact'] and row['target_adaptive_initialization_matched']
        assert not row['query_labels_passed'] and not row['teacher_at_query'] and row['options']['use_sdr'] is False
        assert sha(run / row['output']) == row['output_sha256']
        assert sha(run / row['adapters']) == row['adapters_sha256']
        with np.load(run / row['output']) as z:
            assert z['frozen_features'].shape == z['joint_features'].shape == (100, 512)
            assert z['joint_logits'].shape == (100, 5)
            for k in z.files:
                assert np.isfinite(z[k]).all()
            for key in ['frozen_features', 'joint_features']:
                scores = ridge(z[key])
                assert scores.shape == (100, 5) and np.isfinite(scores).all()
    assert read(run / 'gpu_smoke.json')['status'] == 'passed'
    for condition in ['real', 'shuffle']:
        record = read(run / f'source_{condition}_record.json')
        assert record['steps'] == 1024 and record['frozen_parameters_exact'] and record['merged_feature_bitexact']
        assert not record['source_labels_passed'] and not record['target_images_passed']
        assert len(record['losses']) == 1024 and np.isfinite(record['losses']).all()
        for path, h in record['output_hashes'].items():
            assert sha(run / path) == h
    report = dict(status='passed', target_fits=160, query_assignments=12000, source_fits=2,
                  input_and_output_hashes=True, metadata_protocol_checks=True, independent_SVD_readouts_finite=True,
                  scope='Integrity audit only; aggregate/classification replay requires completed analysis.')
    (run / 'integrity_audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
