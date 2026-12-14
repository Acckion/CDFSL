"""Fixed raw-pixel measurements; no label-dependent feature construction."""
import hashlib
import itertools
import numpy as np
from PIL import Image

PHASE_SEEDS = (83870, 83871, 83872)


def crop(path):
    with Image.open(path) as image:
        image.load()  # Strict decode; never replace an image.
        image = image.convert('RGB').resize((257, 257), Image.Resampling.BILINEAR)
        return np.array(image.crop((16, 16, 240, 240)), dtype=np.uint8)


def rgb(x):
    return np.r_[x.mean((0, 1)), x.std((0, 1))]


def bands(x):
    a = np.asarray(x, np.float64)
    for s in (1, 2, 4, 8):
        b, c = np.roll(a, s, 0), np.roll(a, s, 1)
        d = np.roll(b, s, 1)
        yield [(a+b-c-d)/4, (a-b+c-d)/4, (a-b-c+d)/4]
        a = (a+b+c+d)/4


def statistics(levels):
    out = []
    for level in levels:
        for b in level:
            for i, j in ((0, 0), (0, 112), (112, 0), (112, 112)):
                tile = b[i:i+112, j:j+112]
                out.extend([np.log(1e-6 + np.abs(tile).mean((0, 1))),
                            np.log(1e-6 + np.sqrt(np.square(tile).mean((0, 1))))])
    return np.concatenate(out)


def haar(x):
    return np.r_[statistics(bands(x)), rgb(x)]


def phase(x, seed, key):
    digest = hashlib.sha256(f'{seed}:{key}'.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], 'little'))
    nf = np.fft.fft2(rng.standard_normal(x.shape[:2]))
    assert np.all(np.abs(nf) > 0)
    mask = nf / np.abs(nf)
    mask[0, 0] = 1
    f = np.fft.fft2(x, axes=(0, 1))
    z = np.fft.ifft2(f * mask[:, :, None], axes=(0, 1))
    assert np.max(np.abs(z.imag)) < 1e-12
    y = z.real  # No clipping: preserve exact second-order statistics.
    g = np.fft.fft2(y, axes=(0, 1))
    power_error = np.max(np.abs(np.abs(g)**2 - np.abs(f)**2)) / max(1., np.max(np.abs(f)**2))
    cross_error = max(np.max(np.abs(g[:, :, a]*g[:, :, b].conj()-f[:, :, a]*f[:, :, b].conj()))
                      / max(1., np.max(np.abs(f[:, :, a]*f[:, :, b].conj())))
                      for a, b in ((0, 1), (0, 2), (1, 2)))
    rgb_error = np.max(np.abs(rgb(x) - rgb(y)))
    assert power_error < 1e-12 and cross_error < 1e-12 and rgb_error < 1e-12
    return y, dict(relative_power_error=float(power_error), relative_cross_spectrum_error=float(cross_error),
                   RGB_mean_std_error=float(rgb_error))


def power(x):
    f = np.fft.fft2(x, axes=(0, 1))
    fx = np.fft.fftfreq(x.shape[0])
    r = np.sqrt(fx[:, None]**2 + fx[None, :]**2)
    edges = np.linspace(0, np.sqrt(.5), 9)
    entries = []
    for channel in range(3):
        for j in range(8):
            mask = (r >= edges[j]) & ((r < edges[j+1]) if j < 7 else (r <= edges[j+1]))
            entries.append(np.log(1e-6 + np.sqrt(np.square(np.abs(f[:, :, channel][mask])).sum() / r.size**2)))
    return np.r_[entries, rgb(x)]


def standardize(z):
    z = np.asarray(z, np.float64)
    center = z[:25].mean(0)
    z = z - center
    rms = np.sqrt(np.square(z[:25]).sum() / 25)
    if rms <= 1e-12:
        raise ValueError('Degenerate support measurement, no substitution')
    return z / rms


def ridge(z, regularizer=1.):
    z = np.asarray(z, np.float64)
    s = z[:25]
    y = np.eye(5)[np.repeat(np.arange(5), 5)] - .2
    return z @ s.T @ np.linalg.solve(s @ s.T + regularizer*np.eye(25), y) + .2


def readouts(native, adapted, frozen, measurements):
    out = dict(native_joint=np.asarray(native, np.float64))
    h = standardize(measurements['Haar'])
    extras = {k: standardize(v) for k, v in measurements.items()}
    for name, v in [('joint', adapted), ('frozen', frozen)]:
        v = np.asarray(v, np.float64)
        f = standardize(v / np.linalg.norm(v, axis=1, keepdims=True))
        out[name+'_F_ridge1'] = ridge(f)
        out[name+'_F_plus_Haar'] = ridge(np.c_[f, h] / np.sqrt(2))
        for seed in PHASE_SEEDS:
            out[name+'_F_plus_phase_'+str(seed)] = ridge(np.c_[f, extras['phase_'+str(seed)]] / np.sqrt(2))
        if name == 'joint':
            out['joint_F_ridge2'] = ridge(f, 2.)
            for k in ['RGB', 'power']:
                out['joint_F_plus_'+k] = ridge(np.c_[f, extras[k]] / np.sqrt(2))
    out['Haar_only'] = ridge(h)
    return out


def bootstrap_ci(deltas):
    """Two episodes/domain; enumerate all 2**8 ordered bootstrap draws."""
    a = np.asarray(deltas, np.float64).reshape(4, 2)
    indices = np.array(list(itertools.product([0, 1], repeat=8))).reshape(256, 4, 2)
    draws = a[np.arange(4)[None, :, None], indices].mean((1, 2))
    return np.quantile(draws, [.025, .975], method='linear').tolist()


def summarize(tasks, accuracies, cfg):
    names = list(accuracies[0])
    means = {k: float(np.mean([r[k] for r in accuracies])) for k in names}
    by = {d: {k: float(np.mean([r[k] for t, r in zip(tasks, accuracies) if t['dataset'] == d])) for k in names}
          for d in cfg['datasets']}
    primary = cfg['primary']
    comparisons = {}
    for k in cfg['controls']:
        delta = [r[primary] - r[k] for r in accuracies]
        comparisons[k] = dict(delta_pp=float(np.mean(delta)), CI95_pp=bootstrap_ci(delta))
    gates = {}
    for k, v in comparisons.items():
        threshold = .5 if k in ['joint_F_plus_RGB', 'joint_F_plus_power'] else 1.
        gates[k+'_point'] = bool(v['delta_pp'] >= threshold - 1e-12)
        gates[k+'_CI'] = bool(v['CI95_pp'][0] > 1e-12)
    delta = {d: by[d][primary] - by[d]['native_joint'] for d in cfg['datasets']}
    gates['three_positive_domains'] = sum(v > 1e-12 for v in delta.values()) >= 3
    gates['no_domain_below_minus1pp'] = min(delta.values()) >= -1 - 1e-12
    return dict(accuracy_percent=means, by_dataset=by, comparisons=comparisons, gates=gates,
                structured_raw_evidence_prerequisite_passed=all(gates.values()),
                sample='8 reused development episodes, image-level benchmark, not independent confirmation',
                phase_mean_definition='mean of individual seed accuracies; never average predictions')
