"""Exploratory complete four-corner accounting from curated predictions only."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'experiments/runs/20261026T040057_660885Z_source_identity_adapter_crossing_continuation'
RESULT = ROOT / 'experiments/results/source_identity_adapter_crossing_20261026.json'


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, value):
    with Path(p).open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2); f.write('\n')


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and 'torch' not in sys.modules
    result = read(RESULT)
    assert result['status'] == 'completed_and_numerically_curated'
    assert sha(RESULT) == 'b7a2006c39f1e14dfe2e8af863fced638de571dea3a0a3d098e5094aaf11d8f8'
    assert sha(PARENT / 'analysis_predictions.npz') == result['predictions_sha256']
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_identity_corner_pattern_accounting')
    run.mkdir(); shutil.copy2(__file__, run / 'source.py')
    inputs = [RESULT] + [PARENT / n for n in ['analysis_predictions.npz', 'tasks.json', 'curation.json', 'analysis.json']]
    write(run / 'registration.json', dict(UTC=datetime.now(timezone.utc).isoformat(),
        command=[sys.executable, *sys.argv], script_sha256=sha(__file__),
        input_hashes={str(p): sha(p) for p in inputs},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        scope='All16correctness patterns of all4fixed-weight corners,for X/P/N,both readouts,every dataset and overall. No new model output or training.',
        bit_order=['S0_A0','SM_A0','S0_AM','SM_AM'],
        derived_groups='Every native-correct/native-wrong by final-correct/final-wrong group,split by both single-change states;complete accounting,not selected cohorts.',
        replay='Independent scalar Counter,all marginal accuracies,all B/T paired counts,and accuracy interaction identities.',
        budget=dict(CPU_wall_seconds=60,CPU_threads=2,host_RSS_MiB=128,GPU_seconds=0),
        posthoc=True,old_tasks_development=True,prior_outcomes_exposed=True,
        no_new_hypothesis_tests=True,no_CI_or_threshold_search=True,no_method_selection=True,
        independent_confirmation=False,causal_mechanism_identified=False,goal_complete=False))
    (run / 'git_status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=ROOT))
    (run / 'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    print(str(run.relative_to(ROOT)),flush=True)


def account(run):
    start=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU cap')))
    signal.setitimer(signal.ITIMER_REAL,60)
    reg=read(run/'registration.json');assert sha(__file__)==reg['script_sha256']==sha(run/'source.py')
    for p,h in reg['input_hashes'].items():assert sha(p)==h,p
    result=read(RESULT);specs=read(PARENT/'tasks.json')
    with np.load(PARENT/'analysis_predictions.npz') as z:pred=z['predictions'].copy()
    assert pred.shape==(80,10,2,75) and ((pred>=0)&(pred<5)).all()
    truth=np.arange(75)//15;correct=pred==truth
    ds=np.array([s['task']['dataset'] for s in specs]);datasets=result['datasets']
    selections={'all':np.ones(80,dtype=bool),**{d:ds==d for d in datasets}}
    heads=result['heads'];corners=result['corners'];all_tables={};table_rows=[];episode_rows=[]
    for j,c in enumerate(corners):
        for k,h in enumerate(heads):
            for d,ix in selections.items():
                expected=result['metrics'][c][h]['mean_pct'] if d=='all' else result['metrics'][c][h]['by_dataset'][d]
                assert abs(correct[ix,j,k].mean()*100-expected)<1e-10
    for m in ['X','P','N']:
        columns=[corners.index(c) for c in ['S0_A0',f'S{m}_A0',f'S0_A{m}',f'S{m}_A{m}']]
        for k,h in enumerate(heads):
            bits=correct[:,columns,k].transpose(0,2,1).astype(np.int64)
            code=bits@np.array([8,4,2,1])
            counts=np.stack([np.bincount(row,minlength=16) for row in code])
            scalar=[]
            for i in range(80):
                counter=Counter(''.join('1' if int(pred[i,j,k,q])==q//15 else '0' for j in columns) for q in range(75))
                scalar.append([counter[format(c,'04b')] for c in range(16)])
            np.testing.assert_array_equal(counts,scalar);assert np.all(counts.sum(1)==75)
            groups={}
            for d,ix in selections.items():
                n=counts[ix].sum(0);sub={}
                for b in [0,1]:
                    for f in [0,1]:
                        v={format(c,'02b'):int(n[8*b+4*(c//2)+2*(c%2)+f]) for c in range(4)}
                        sub[f'baseline{b}_final{f}']=dict(single_source_single_adapter_bits=v,total=sum(v.values()))
                interaction=sum(int(n[c])*(int(bool(c&1))-int(bool(c&4))-int(bool(c&2))+int(bool(c&8))) for c in range(16))
                b0,src,adapt,full=(bits[ix,:,j].astype(bool) for j in range(4))
                for name,ca,cb in [('B',src,b0),('T',full,src)]:
                    expected=result['contrasts'][h+':'+name+'_'+m]
                    expected=expected if d=='all' else expected['by_dataset'][d]
                    assert int(np.sum(ca&~cb))==expected['corrected']
                    assert int(np.sum(~ca&cb))==expected['harmed']
                expected=result['contrasts'][h+':I_'+m]
                expected=expected['mean_pp'] if d=='all' else expected['by_dataset'][d]['mean_pp']
                assert abs(interaction/np.sum(ix)/75*100-expected)<1e-10
                groups[d]=dict(pattern_counts=n.tolist(),endpoint_groups=sub,interaction_correct_count_units=interaction)
                for c in range(16):table_rows.append([m,h,d,format(c,'04b'),int(n[c])])
            all_tables[m+':'+h]=groups
            for i,spec in enumerate(specs):
                for c in range(16):episode_rows.append([spec['task']['task_id'],spec['task']['dataset'],m,h,format(c,'04b'),int(counts[i,c])])
    artifacts={}
    for name,header,rows in [('patterns.tsv',['method','head','dataset','bits','query_count'],table_rows),
                            ('per_episode.tsv',['task_id','dataset','method','head','bits','query_count'],episode_rows)]:
        with (run/name).open('x',newline='') as f:
            w=csv.writer(f,delimiter='\t');w.writerow(header);w.writerows(rows)
        artifacts[name]=dict(rows=len(rows),sha256=sha(run/name))
    peak=int(next(x for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmHWM:')).split()[1])/1024
    elapsed=time.monotonic()-start;assert elapsed<=60 and peak<=128 and 'torch' not in sys.modules
    output=dict(status='completed_scalar_replayed_four_corner_accounting',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)),bit_order=reg['bit_order'],tables=all_tables,artifacts=artifacts,
        input_hashes=reg['input_hashes'],script_sha256=sha(__file__),
        environment=dict(Python=sys.version,numpy=np.__version__,CUDA_VISIBLE_DEVICES='',torch_imported=False),
        command=[sys.executable,*sys.argv],CPU_wall_seconds=elapsed,peak_host_RSS_MiB=peak,
        new_training_fits=0,new_model_forwards=0,GPU_seconds=0,posthoc=True,
        old_tasks_development=True,independent_confirmation=False,causal_mechanism_identified=False,
        new_method_selected=False,goal_complete=False)
    write(run/'accounting.json',output)
    write(ROOT/'experiments/results/source_identity_corner_patterns_20261026.json',output)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({key:val['all']['endpoint_groups'] for key,val in all_tables.items()},ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','account']);p.add_argument('--run');a=p.parse_args()
    if a.stage=='prepare':prepare()
    else:account(ROOT/a.run)
