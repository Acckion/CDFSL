"""Pixel-only bilateral backoff after a quantized-energy matching failure."""
import numpy as np


def relative_gap(values):
    return abs(values[0] - values[1]) / max(max(values), 1.)


def balance_quantized(alphas, values, energy):
    """Keep successful legacy results; on failure back off both, never enlarge either."""
    alphas = list(alphas); values = list(values); steps = []
    for _ in range(16):
        if relative_gap(values) <= .02:
            break
        k = int(np.argmax(values)); target = values[1-k]; start = alphas[k]
        candidates = [(0., energy(k, 0.)), (start, values[k])]
        assert candidates[0][1] == 0.
        lo = 0.; hi = start
        if target > 0:
            for _ in range(24):
                alpha = (lo + hi) / 2
                value = energy(k, alpha); candidates.append((alpha, value))
                if value > target:
                    hi = alpha
                else:
                    lo = alpha
        feasible = [v for v in candidates if v[1] <= target]
        alpha, value = min(feasible, key=lambda v: (-v[1], v[0]))
        steps.append(dict(adjusted_view=k, alphas_before=list(alphas), energies_before=list(values),
                          target_energy=target, candidates=[list(v) for v in candidates],
                          selected_alpha=alpha, selected_energy=value))
        assert alpha <= start and value <= target
        alphas[k] = alpha; values[k] = value
    zero_fallback = relative_gap(values) > .02
    if zero_fallback:
        alphas = [0., 0.]; values = [energy(0, 0.), energy(1, 0.)]
    assert relative_gap(values) <= .02
    return alphas, values, dict(steps=steps, zero_fallback=zero_fallback)


def recover_calibration(image, views, record, original_pixels, processor):
    mean = np.asarray(record['mean'], np.float32)
    positions = [record['high'], record['low']]
    def view_at(k, alpha):
        result = image.astype(np.float32).copy()
        for j in positions[k]:
            row, col = divmod(int(j), 7)
            region = result[row*32:(row+1)*32, col*32:(col+1)*32]
            region[:] = (1-alpha)*region + alpha*mean
        return result
    original = original_pixels.bfloat16().float()
    def energy(k, alpha):
        pixels = processor.image_processor(images=[view_at(k, alpha)], return_tensors='pt')['pixel_values']
        return float(((pixels.bfloat16().float()-original).double()**2).sum())
    prior_alphas = list(record['alphas'])
    prior_values = list(record['calibration']['final_BF16_energy'])
    assert relative_gap(prior_values) > .02
    assert [energy(k, prior_alphas[k]) for k in range(2)] == prior_values
    alphas, values, report = balance_quantized(prior_alphas, prior_values, energy)
    views = [view_at(k, alphas[k]) for k in range(2)]
    assert [energy(k, alphas[k]) for k in range(2)] == values
    report.update(version='bilateral_BF16_energy_v2', legacy_final_alphas=prior_alphas,
                  legacy_final_energies=prior_values, legacy_relative_gap=relative_gap(prior_values),
                  final_alphas=alphas, final_energies=values, final_relative_gap=relative_gap(values),
                  null_incoming_pair=max(values)==0.)
    record['bilateral_repair'] = report
    record['alphas'] = alphas
    record['actual_RGB_energy'] = [float(np.sum((v.astype(float)-image)**2)) for v in views]
    return views, record
