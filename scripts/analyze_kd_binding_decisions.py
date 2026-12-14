"""Post-hoc count decomposition of audited binding results; no new fitted model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import numpy as np


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def counts(items):
    n = np.concatenate([x['native'] for x in items])
    student = {c: np.concatenate([x[c] for x in items]) for c in ['RAW_full', 'RAW_flat', 'RAW_rowshuffle']}
    fusion = {c: np.concatenate([x['J_plus_'+c] for x in items]) for c in student}
    result = {'assignments': len(n), 'native_correct': int(n.sum()), 'conditions': {}}
    for c in student:
        s, f = student[c], fusion[c]
        assert np.all(f[n & s])
        rescued, broken = (~n & f), (n & ~f)
        result['conditions'][c] = dict(student_correct=int(s.sum()), fusion_correct=int(f.sum()),
            rescued=int(rescued.sum()), broken=int(broken.sum()),
            rescued_student_correct=int((rescued & s).sum()),
            rescued_both_models_wrong=int((rescued & ~s).sum()),
            student_correct_native_wrong=int((s & ~n).sum()),
            student_wrong_native_correct=int((~s & n).sum()))
        assert not np.any(broken & s)
    a, b = fusion['RAW_full'], fusion['RAW_rowshuffle']
    af, bf = set(np.flatnonzero(a)), set(np.flatnonzero(b))
    native = set(np.flatnonzero(n))
    resc_a, resc_b = af-native, bf-native
    broken_a, broken_b = native-af, native-bf
    compare = dict(original_only_correct=len(af-bf), shuffled_only_correct=len(bf-af),
                   rescue_overlap=len(resc_a & resc_b), original_only_rescues=len(resc_a-resc_b),
                   shuffled_only_rescues=len(resc_b-resc_a), break_overlap=len(broken_a & broken_b),
                   original_only_breaks=len(broken_a-broken_b), shuffled_only_breaks=len(broken_b-broken_a))
    net = compare['original_only_correct']-compare['shuffled_only_correct']
    rescue_net = compare['original_only_rescues']-compare['shuffled_only_rescues']
    avoided_break_net = compare['shuffled_only_breaks']-compare['original_only_breaks']
    assert net == int(a.sum()-b.sum()) == rescue_net+avoided_break_net
    compare.update(net_correct=net, net_extra_rescues=rescue_net, net_avoided_breaks=avoided_break_net,
                   accuracy_difference_pp=100*net/len(n))
    result['original_vs_shuffled_fusion'] = compare
    return result


def main(run, output):
    start = time.monotonic()
    def stop(*_):
        raise TimeoutError('30second post-hoc count cap')
    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, 30)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ[k] == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    assert not output.exists()
    m = read(run/'metadata.json')
    assert m['status'] == 'completed_audited' and read(run/'audit.json')['status'] == 'passed'
    assert sha(run/'audit.json') == m['audit_sha256']
    tasks, records = read(run/'tasks.json'), read(run/'score_records.json')
    refs = {x['task_id']: x for x in records}
    episodes = {e['task_id']: e for e in read(run/'episodes.json')}
    truth = np.repeat(np.arange(5), 15)
    items = []
    for t in tasks:
        r = refs[t['task_id']]
        assert sha(run/r['path']) == r['sha256']
        with np.load(run/r['path']) as stored:
            predictions = {k: stored[k].argmax(1) for k in stored.files}
        cc = {k: p == truth for k, p in predictions.items()}
        for k, values in cc.items():
            assert int(values.sum()) == episodes[t['task_id']]['correct'][k]
        for c in ['RAW_full', 'RAW_flat', 'RAW_rowshuffle']:
            agree = predictions[c] == predictions['native']
            assert np.array_equal(predictions['J_plus_'+c][agree], predictions['native'][agree])
        items.append(dict(dataset=t['dataset'], **cc))
    result = dict(status='completed_posthoc_count_check', run=str(run), data_role=m['config']['data_role'],
        scope='Descriptive bookkeeping after primaryresults,not additionalconfirmatorytests,selectiongates orunique causal mechanisms.',
        macro=counts(items), by_dataset={d: counts([x for x in items if x['dataset'] == d]) for d in m['config']['datasets']},
        input_hashes={f: sha(run/f) for f in ['metadata.json', 'summary.json', 'audit.json', 'tasks.json', 'score_records.json', 'episodes.json']},
        script_sha256=sha(__file__), command=[sys.executable, *sys.argv], numpy=np.__version__,
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(), GPU_seconds=0,
        CPU_seconds=time.monotonic()-start)
    assert result['CPU_seconds'] <= 30
    assert read(run/'audit.json')['CPU_total_upper_bound_seconds'] + result['CPU_seconds'] <= m['config']['budget']['CPU_total_seconds']
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps({'macro': result['macro'], 'CPU_seconds': result['CPU_seconds'], 'GPU_seconds': 0}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    main(args.run.resolve(), args.output.resolve())
