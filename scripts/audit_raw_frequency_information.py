"""Independent Fourier-filter measurements and primal SVD ridge audit."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (83870, 83871, 83872)


def read(p): return json.loads(Path(p).read_text())
def write(p, v): Path(p).write_text(json.dumps(v, ensure_ascii=False, indent=2)+'\n')
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def measure_fft(x):
    """Closed-form box-filter transfer, independently of recursive roll code."""
    ft = np.fft.fft2(x, axes=(0, 1)); n = x.shape[0]
    out = []
    for s in [1, 2, 4, 8]:
        kernel = np.zeros(n); kernel[:s] = 1/s
        box = np.fft.fft(kernel)
        q = np.exp(-2j*np.pi*np.fft.fftfreq(n)*s)
        low = box[:, None]*box[None, :]
        for ay, ax in [(1, -1), (-1, 1), (-1, -1)]:
            transfer = low*(1+ay*q[:, None])*(1+ax*q[None, :])/4
            band = np.fft.ifft2(ft*transfer[:, :, None], axes=(0, 1)).real
            tiles = band.reshape(2, 112, 2, 112, 3)
            ma = np.log(1e-6+np.abs(tiles).mean((1, 3)))
            rms = np.log(1e-6+np.sqrt(np.square(tiles).mean((1, 3))))
            out.append(np.stack([ma, rms], axis=2).reshape(-1))
    return np.r_[np.concatenate(out), x.mean((0, 1)), x.std((0, 1))]


def normalize(z, unit=False):
    z = np.asarray(z, np.float64)
    if unit: z = z / np.sqrt(np.square(z).sum(1))[:, None]
    z = z-z[:25].mean(0)
    return z/np.sqrt(np.square(z[:25]).sum()/25)


def svd_ridge(x, lam=1):
    u, s, vt = np.linalg.svd(x[:25], full_matrices=False)
    y = np.zeros((25, 5))
    for i in range(25): y[i, i//5] = 1
    weights = (vt.T*(s/(s*s+lam))) @ u.T @ (y-.2)
    return x @ weights + .2


def ci(delta):
    a = np.asarray(delta).reshape(4, 2)
    values = []
    for choices in itertools.product([(0, 0), (0, 1), (1, 0), (1, 1)], repeat=4):
        values.append(sum(a[d, i] + a[d, j] for d, (i, j) in enumerate(choices))/8)
    return np.percentile(values, [2.5, 97.5], method='linear').tolist()


def audit(run):
    begin = time.monotonic(); m = read(run / 'metadata.json')
    assert m['status'] == 'computed_pending_audit' and not m['failures']
    used = m['CPU_prepare_seconds'] + sum(v['elapsed_seconds'] for v in m['stages'].values())
    def timeout(*_): raise TimeoutError('Registered cumulative CPU300s cap')
    signal.signal(signal.SIGALRM, timeout); signal.setitimer(signal.ITIMER_REAL, 300-used)
    for p, h in m['source_hashes'].items(): assert sha(ROOT/p) == sha(run/Path(p).name) == h
    for p, h in m['parent_hashes'].items(): assert sha(p) == h
    for p, h in m['artifact_hashes'].items(): assert sha(run/p) == h
    tasks, images, keys = read(run/'tasks.json'), read(run/'images.json'), read(run/'measurement_keys.json')
    cfg = m['config']; assert len(tasks) == 8 and len(images) == len(keys) == 792
    assert {d: [t['episode_id'] for t in tasks if t['dataset'] == d] for d in cfg['datasets']} == {d: [0, 1] for d in cfg['datasets']}
    with np.load(run/'measurements.npz') as z: features = {k: z[k] for k in z.files}
    lookup = {k: i for i, k in enumerate(keys)}
    assert set(features) == {'Haar', 'RGB', 'power', *['phase_'+str(s) for s in SEEDS]}
    selected = {t['image_keys'][i] for t in tasks[::2] for i in [0, 25]}
    error = 0.; selected_count = 0
    checks = {r['image_key']: r for r in read(run/'image_checks.json')}
    for key, info in images.items():
        assert sha(info['path']) == info['sha256']
        with Image.open(info['path']) as im:
            im.load(); im = im.convert('RGB').resize((257, 257), Image.Resampling.BILINEAR)
            pix = np.array(im.crop((16, 16, 240, 240)), dtype=np.uint8)
        assert hashlib.sha256(pix.tobytes()).hexdigest() == info['crop224_sha256'] == checks[key]['crop224_sha256']
        for name in ['relative_power_error', 'relative_cross_spectrum_error', 'RGB_mean_std_error']:
            assert checks[key][name] < 1e-12
        if key not in selected: continue
        x = pix.astype(np.float64)/255; i = lookup[key]
        expected = measure_fft(x); error = max(error, float(np.max(abs(expected-features['Haar'][i]))))
        np.testing.assert_allclose(expected, features['Haar'][i], atol=1e-8, rtol=0)
        for seed in SEEDS:
            h = hashlib.sha256(f'{seed}:{key}'.encode()).digest()
            noise = np.random.default_rng(int.from_bytes(h[:8], 'little')).normal(size=(224, 224))
            phase = np.exp(1j*np.angle(np.fft.fft2(noise))); phase[0, 0] = 1
            y = np.fft.ifft2(np.fft.fft2(x, axes=(0, 1))*phase[:, :, None], axes=(0, 1)).real
            expected = measure_fft(y); observed = features['phase_'+str(seed)][i]
            error = max(error, float(np.max(abs(expected-observed))))
            np.testing.assert_allclose(expected, observed, atol=1e-8, rtol=0)
        selected_count += 1
    assert selected_count == 8
    native = np.load(run/'native_inputs.npz'); saved = np.load(run/'scores.npz')
    per = read(run/'per_episode.json'); summary = read(run/'summary.json'); rows = []; maxscore = 0.
    labels = np.repeat(np.arange(5), 15)
    for t, r in zip(tasks, per):
        tid = t['task_id']; assert r['task_id'] == tid
        idx = [lookup[k] for k in t['image_keys']]
        with np.load(t['cached']['output']) as old:
            for name in ['native_logits', 'adapted_F', 'frozen_F']:
                np.testing.assert_array_equal(old[name], native[tid+'__'+name])
        aux = {k: normalize(v[idx]) for k, v in features.items()}
        pred = dict(native_joint=native[tid+'__native_logits'])
        for state, source in [('joint', 'adapted_F'), ('frozen', 'frozen_F')]:
            f = normalize(native[tid+'__'+source], unit=True)
            pred[state+'_F_ridge1'] = svd_ridge(f)
            for kind in ['Haar', *['phase_'+str(s) for s in SEEDS]]:
                pred[state+'_F_plus_'+kind] = svd_ridge(np.column_stack([f, aux[kind]])*np.sqrt(.5))
            if state == 'joint':
                pred['joint_F_ridge2'] = svd_ridge(f, 2)
                for kind in ['RGB', 'power']:
                    pred['joint_F_plus_'+kind] = svd_ridge(np.column_stack([f, aux[kind]])*np.sqrt(.5))
        pred['Haar_only'] = svd_ridge(aux['Haar'])
        acc = {}
        for name, value in pred.items():
            observed = saved[tid+'__'+name]
            maxscore = max(maxscore, float(np.max(abs(value-observed))))
            np.testing.assert_allclose(value, observed, atol=1e-9, rtol=0)
            np.testing.assert_array_equal(value.argmax(1), observed.argmax(1))
            acc[name] = float(100*np.mean(value[25:].argmax(1) == labels))
        for state in ['joint', 'frozen']:
            acc[state+'_F_plus_phase_mean'] = float(np.mean([acc[state+'_F_plus_phase_'+str(s)] for s in SEEDS]))
        assert all(abs(v-r['accuracy_percent'][k]) < 1e-10 for k, v in acc.items())
        rows.append(acc)
    for name, value in summary['accuracy_percent'].items(): assert abs(value-np.mean([r[name] for r in rows])) < 1e-10
    for d in cfg['datasets']:
        for name, value in summary['by_dataset'][d].items():
            assert abs(value-np.mean([r[name] for t, r in zip(tasks, rows) if t['dataset'] == d])) < 1e-10
    gates = {}; primary = cfg['primary']
    for control, value in summary['comparisons'].items():
        delta = [r[primary]-r[control] for r in rows]
        np.testing.assert_allclose(ci(delta), value['CI95_pp'], atol=1e-10)
        assert abs(np.mean(delta)-value['delta_pp']) < 1e-10
        minimum = .5 if control in ['joint_F_plus_RGB', 'joint_F_plus_power'] else 1.
        gates[control+'_point'] = bool(np.mean(delta) >= minimum-1e-12)
        gates[control+'_CI'] = bool(ci(delta)[0] > 1e-12)
    ds = [summary['by_dataset'][d][primary]-summary['by_dataset'][d]['native_joint'] for d in cfg['datasets']]
    gates['three_positive_domains'] = sum(v > 1e-12 for v in ds) >= 3
    gates['no_domain_below_minus1pp'] = min(ds) >= -1-1e-12
    assert gates == summary['gates'] and all(gates.values()) == summary['structured_raw_evidence_prerequisite_passed']
    elapsed = time.monotonic()-begin; total = used+elapsed; assert total <= 300
    report = dict(status='passed', raw_images_checked=len(images), measurement_rows=len(keys),
                  independent_Fourier_descriptor_images=selected_count, phase_replicates_per_image=3,
                  maximum_descriptor_error=error, maximum_score_error=maxscore, paired_statistics_replayed=True,
                  CPU_audit_seconds=elapsed, CPU_total_seconds=total, GPU_seconds=0, new_neural_fits=0,
                  command=[sys.executable, *sys.argv])
    write(run/'audit.json', report); m['status'] = 'completed_audited'; m['audit_sha256'] = sha(run/'audit.json')
    m['CPU_total_seconds'] = total; write(run/'metadata.json', m)
    signal.setitimer(signal.ITIMER_REAL, 0); print(json.dumps(report), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--run', type=Path, required=True)
    audit(p.parse_args().run.resolve())
