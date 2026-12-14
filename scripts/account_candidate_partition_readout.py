"""Post-outcome functional decomposition; no model fitting or new inference."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import shutil
import sys
import time
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assemble(pair_source, rest_source, mask):
    pair_mass = np.where(mask, pair_source, 0).sum(1, keepdims=True)
    rest_mass = np.where(mask, rest_source, 0).sum(1, keepdims=True)
    return np.where(mask, rest_mass * pair_source / pair_mass, rest_source)


def unit(p):
    z = np.log(p); z -= z.mean(1, keepdims=True)
    n = np.linalg.norm(z, axis=1, keepdims=True)
    assert (n > 1e-12).all()
    return z / n


def counts(pred, truth, native):
    correct = pred == truth; nr = native == truth
    return dict(correct=int(correct.sum()), n=len(truth), rescues=int((correct & ~nr).sum()), breaks=int((~correct & nr).sum()))


def main(run):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    start = time.monotonic()
    metadata = read(run / 'metadata.json')
    assert metadata['status'] == 'completed_audited' and metadata['formal_outcomes_opened']
    for f in ['independent_execution_audit.json', 'independent_classification_audit.json']:
        assert read(run / f)['status'] == 'passed'
    out = run / 'functional_readout_accounting'; out.mkdir()
    source = Path(__file__).resolve(); shutil.copy2(source, out / 'source.py')
    registration = dict(status='registered_before_derived_functional_outcomes', UTC=datetime.now(timezone.utc).isoformat(),
                        parent_classification_outcomes_already_opened=True,
                        motivation='Observed TN-minus-TT fused gain is entirely EuroSAT RGB,while additional helpful teacher-pair orders occur in ChestX. Separate candidate-conditional output from remaining output before attributing improved classification to comparison acquisition.',
                        contrasts=[['TT', 'TN'], ['NN', 'TN']],
                        fixed_functions='For each contrast old/new,form all four functions from candidate conditional of old/new and complement conditional plus group mass of old/new. Native top2 stays fixed. No mass/complement split or other interface search.',
                        fixed_readouts=['standalone', 'native unit-logit equal fusion', 'native top2 restricted'],
                        interpretation='Algebraic interventions on frozen probability functions,not neuron/parameter mediation or deployable single-model gains. Both contrasts and all domains/splits reported;no hybrid selected as a method.',
                        CPU_cap_seconds=30, GPU_seconds=0, new_forwards=0, new_fits=0,
                        source_sha256=sha(source), input_sha256={f:sha(run / f) for f in ['metadata.json', 'summary.json', 'scores.npz', 'predictions_frozen_before_accuracy.json', 'tasks.json', 'splits.json', 'independent_execution_audit.json', 'independent_classification_audit.json']},
                        command=[sys.executable, *sys.argv])
    write(out / 'registration.json', registration)
    shutil.copy2(run / 'metadata.json', out / 'parent_metadata_at_registration.json')
    shutil.copy2(run / 'summary.json', out / 'parent_summary_at_registration.json')
    scores = dict(np.load(run / 'scores.npz', allow_pickle=False))
    assert sha(run / 'scores.npz') == read(run / 'predictions_frozen_before_accuracy.json')['scores_sha256']
    tasks = read(run / 'tasks.json'); splits = read(run / 'splits.json')
    derived = {}; checks = 0
    for task in tasks:
        tid = task['task_id']; native = scores[tid + '__native']
        pair = np.argsort(-native, axis=1, kind='stable')[:, :2]
        mask = np.zeros_like(native, dtype=bool); mask[np.arange(len(pair))[:, None], pair] = True
        for old, new in registration['contrasts']:
            bank = {'old': scores[tid + '__' + old], 'new': scores[tid + '__' + new]}
            for p in ['old', 'new']:
                for r in ['old', 'new']:
                    value = assemble(bank[p], bank[r], mask)
                    assert np.isfinite(value).all() and (value > 0).all()
                    np.testing.assert_allclose(value.sum(1), 1, atol=1e-14, rtol=0)
                    if p == r:
                        np.testing.assert_allclose(value, bank[p], atol=1e-14, rtol=0); value = bank[p].copy()
                    left = np.where(mask, value, 0); right = np.where(mask, bank[p], 0)
                    np.testing.assert_allclose(left / left.sum(1, keepdims=True), right / right.sum(1, keepdims=True), atol=1e-14, rtol=0)
                    np.testing.assert_allclose(np.where(mask, 0, value), np.where(mask, 0, bank[r]), atol=1e-14, rtol=0)
                    derived['__'.join([tid, old + '_to_' + new, p, r])] = value; checks += 1
        derived[tid + '__pair'] = pair
    np.savez_compressed(out / 'functions.npz', **derived)
    write(out / 'functions_frozen_before_derived_accuracy.json', dict(UTC=datetime.now(timezone.utc).isoformat(), sha256=sha(out / 'functions.npz'), parent_outcomes_opened=True, no_method_selection=True))
    rows = []
    for task in tasks:
        tid = task['task_id']; native = scores[tid + '__native']; nn = native.argmax(1); teacher = scores[tid + '__teacher']
        pair = derived[tid + '__pair']; gn = unit(native)
        ty = pair[np.arange(len(pair)), (np.log(teacher[np.arange(len(pair)), pair[:, 1]]) - np.log(teacher[np.arange(len(pair)), pair[:, 0]]) > 1e-12).astype(int)]
        for split in ['U40', 'E']:
            ids = np.array(splits[tid][split]); truth = (ids - 25) // 15
            helpful = (ty[ids] == truth) & (nn[ids] != truth); harmful = (ty[ids] != truth) & (nn[ids] == truth)
            for old, new in registration['contrasts']:
                row = dict(task_id=tid, dataset=task['dataset'], split=split, contrast=old + '_to_' + new, states={})
                for p in ['old', 'new']:
                    for r in ['old', 'new']:
                        value = derived['__'.join([tid, old + '_to_' + new, p, r])]
                        pred = value.argmax(1)[ids]; ff = (gn + unit(value)).argmax(1)[ids]
                        pr = pair[ids]; pp = value[ids]
                        sy = pr[np.arange(len(ids)), (np.log(pp[np.arange(len(ids)), pr[:, 1]]) - np.log(pp[np.arange(len(ids)), pr[:, 0]]) > 1e-12).astype(int)]
                        row['states'][p + '_pair__' + r + '_rest'] = dict(standalone=counts(pred, truth, nn[ids]), fused=counts(ff, truth, nn[ids]), restricted=counts(sy, truth, nn[ids]),
                                                                        helpful_retained=int((helpful & (sy == ty[ids])).sum()), harmful_retained=int((harmful & (sy == ty[ids])).sum()))
                for p in ['old', 'new']:
                    a = row['states'][p + '_pair__old_rest']; b = row['states'][p + '_pair__new_rest']
                    for key in ['restricted', 'helpful_retained', 'harmful_retained']: assert a[key] == b[key]
                rows.append(row)
                assert time.monotonic() - start < 30
    aggregates = {}
    for split in ['U40', 'E']:
        aggregates[split] = {}
        for old, new in registration['contrasts']:
            contrast = old + '_to_' + new; rr = [r for r in rows if r['split'] == split and r['contrast'] == contrast]
            aggregates[split][contrast] = {}
            for state in rr[0]['states']:
                aggregates[split][contrast][state] = {kind:{k:sum(r['states'][state][kind][k] for r in rr) for k in ['correct', 'n', 'rescues', 'breaks']} for kind in ['standalone', 'fused', 'restricted']}
                for key in ['helpful_retained', 'harmful_retained']:
                    aggregates[split][contrast][state][key] = sum(r['states'][state][key] for r in rr)
    result = dict(status='completed_post_outcome_functional_accounting', episodes=rows, aggregates=aggregates,
                  CPU_seconds=time.monotonic() - start, GPU_seconds=0, coherent_function_controls=checks,
                  functions_sha256=sha(out / 'functions.npz'), registration_sha256=sha(out / 'registration.json'),
                  parent_outcomes_already_opened=True, new_method_claim=False, single_model_gain_claim=False)
    write(out / 'result.json', result)
    print(json.dumps(dict(status=result['status'], E=aggregates['E'], CPU_seconds=result['CPU_seconds'])), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
