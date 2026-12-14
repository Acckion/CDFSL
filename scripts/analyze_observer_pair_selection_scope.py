"""Posthoc descriptive bounds; query oracles are never deployable rules."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import signal
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
PAIRS=[(a,b) for a in range(5) for b in range(a+1,5)]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(z):
    x=np.asarray(z,float);x=x-x.mean(1,keepdims=True);return x/np.linalg.norm(x,axis=1,keepdims=True)
def analyze(run):
    start=time.monotonic();meta=read(run/'metadata.json');assert meta['status']=='completed_audited' and read(run/'audit.json')['status']=='passed'
    def timeout(*_):raise TimeoutError('Posthoc CPU30second cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,30)
    try:
        cfg=meta['config'];summary=read(run/'summary.json');records=read(run/'records.json');rows=[];truth=np.repeat(np.arange(5),15)
        for record,row in zip(records,summary['episodes']):
            assert record['task_id']==row['task_id'] and sha(run/record['path'])==record['sha256']
            with np.load(run/record['path']) as z:
                d,v=norm(z['D_scores'][25:]),norm(z['V_scores'][25:]);pair_counts=[];support_gap=np.diff(z['audit_counts'][::-1],axis=0)[0];weights=z['pair_weights'];permuted=z['permutation_weights']
                for a,b in PAIRS:
                    ids=np.flatnonzero((truth==a)|(truth==b));md=d[ids,a]-d[ids,b];mv=v[ids,a]-v[ids,b]
                    pair_counts.append([int(np.sum(np.where(m>=0,a,b)==truth[ids])) for m in [md,mv,(md+mv)/2]])
                counts=np.array(pair_counts,int);selected=np.where(weights==1,counts[:,0],np.where(weights==0,counts[:,1],counts[:,2])).sum()
                assert int(selected)==row['binary_counts']['selected'];assert counts[:,2].sum()==row['binary_counts']['equal']
                perm_count=np.where(permuted==1,counts[:,0],np.where(permuted==0,counts[:,1],counts[:,2])).sum(1)
                qgap=counts[:,0]-counts[:,1];mask=(support_gap!=0)&(qgap!=0);agreement=int(np.sum(np.sign(support_gap[mask])==np.sign(qgap[mask])))
                rows.append(dict(task_id=row['task_id'],dataset=row['dataset'],episode_id=row['episode_id'],pair_counts_D_V_equal=counts.tolist(),support_pair_gap=support_gap.tolist(),
                                 selected=int(selected),equal=int(counts[:,2].sum()),oracle_two=int(np.max(counts[:,:2],axis=1).sum()),oracle_three=int(np.max(counts,axis=1).sum()),
                                 permutation_binary_count_sum=int(perm_count.sum()),direction_agreements=agreement,direction_non_ties=int(mask.sum())))
        selected=[r for r in rows if r['episode_id'] in cfg['analysis_episode_ids']];assert len(selected)==72
        draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,18,(4000,4,18))
        def stat(fn,den=300):
            a=np.array([[fn(r) for r in selected if r['dataset']==d] for d in cfg['datasets']],np.int64);b=np.stack([a[i][draws[:,i]].sum(1) for i in range(4)],1).sum(1)*100/(72*den)
            return dict(mean_pp=float(a.sum()*100/(72*den)),CI95_pp=np.quantile(b,[.025,.975]).tolist())
        result=dict(scope='Posthoc descriptive scope only. Query-labelled class-pair oracle is a candidate-family upper bound for the binary probe, NOT a deployable classifier or a 5-way accuracy upper bound. No selection, training, gate changes, or new intervention.',
                    source_run=str(run.relative_to(ROOT)),source_summary_sha256=sha(run/'summary.json'),source_audit_sha256=sha(run/'audit.json'),script_sha256=sha(__file__),command=[sys.executable,*sys.argv],
                    binary_accuracy={k:stat(lambda r:r[k]) for k in ['selected','equal','oracle_two','oracle_three']},
                    oracle_three_minus_equal=stat(lambda r:r['oracle_three']-r['equal']),
                    selected_minus_permuted_binary=stat(lambda r:1000*r['selected']-r['permutation_binary_count_sum'],300000),
                    direction_agreements=sum(r['direction_agreements'] for r in selected),direction_non_ties=sum(r['direction_non_ties'] for r in selected),
                    original_continue_gate_met=summary['continue_gate_met'],episodes=rows,GPU_seconds=0,CPU_seconds=time.monotonic()-start)
        assert meta['CPU_prepare_seconds']+meta['stages']['diagnosis']['elapsed_seconds']+meta['audit']['CPU_seconds']+result['CPU_seconds']<=300
        shutil.copy2(__file__,run/'analyze_observer_pair_selection_scope.py')
        (run/'selection_scope.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='episodes'},ensure_ascii=False),flush=True)
    finally:signal.setitimer(signal.ITIMER_REAL,0)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);analyze(parser.parse_args().run.resolve())
