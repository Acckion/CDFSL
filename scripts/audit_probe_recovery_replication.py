"""Independent SVD/scalar replay of cache-only readout recovery; no driver import."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for a in iter(lambda: f.read(1 << 20), b''):
            h.update(a)
    return h.hexdigest()


def standard(x, train):
    values = np.array([v/max(np.sqrt(np.dot(v, v)), 1e-12) for v in x.astype(float)])
    mu = np.mean(values[train], axis=0)
    scale = max(float(np.sqrt(np.mean([np.dot(v-mu, v-mu) for v in values[train]]))), 1e-12)
    return (values-mu)/scale


def svd_fit_scores(x, test, train):
    joint = np.concatenate([x[train], test])
    local_train = np.arange(len(train))
    a = standard(joint, local_train)
    u, singular, vt = np.linalg.svd(a[:len(train)], full_matrices=False)
    targets = np.array([np.eye(5)[i//5]-.2 for i in train])
    w = vt.T @ ((singular/(singular**2+.8))[:, None] * (u.T@targets))
    return 4 * (a[len(train):]@w+.2)


def main(run):
    start = time.monotonic(); m = read(run/'metadata.json'); cfg = m['config']
    def timeout(*_):
        raise TimeoutError('Audit CPU cap')
    signal.signal(signal.SIGALRM, timeout); signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_audit_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert m['status'] == 'completed_pending_audit'
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/'source'/p)==h,p
    for p,h in m['parent_hashes'].items():assert sha(p)==h,p
    for p,h in m['artifacts'].items():assert sha(run/p)==h,p
    assert sha(run/'summary.json')==m['summary_sha256']
    assert sha(run/'outputs.json')==m['outputs_sha256']
    summary=read(run/'summary.json'); tasks=read(run/'tasks.json')
    inputs={r['task_id']:r for r in read(run/'inputs.json')};outputs={r['task_id']:r for r in read(run/'outputs.json')}
    eps={r['task_id']:r for r in summary['episodes']};maximum=0.;predictions=0;replayed=[];near_ties=[]
    for task in tasks:
        tid=task['task_id'];src=inputs[tid];out=outputs[tid]
        assert sha(run/out['path'])==out['sha256']
        with np.load(src['features']) as z:x=z['V'];changed=z['changed']
        records=read(src['interventions'])['interventions']
        metadata=[]
        for v in [0,1]:
            rows=[]
            for r in records:
                rows.append([int(j in r[['high','low'][v]]) for j in range(49)]+[r['alphas'][v]]+[c/255 for c in r['mean']])
            metadata.append(np.array(rows))
        with np.load(src['head']) as h:old={k:h[k] for k in ['mu','scale','w','z','pair']}
        with np.load(run/out['path']) as a:stored={k:a[k] for k in cfg['conditions']}
        reproduced={k:[] for k in cfg['conditions']}
        for fold in range(5):
            train=np.array([i for i in range(25) if i%5!=fold])
            assert np.array_equal(np.bincount(train//5,minlength=5),np.full(5,4))
            reproduced['original'].append(svd_fit_scores(x,x[25:],train))
            for v,view in enumerate(['high','low']):
                values=changed[25:,v].astype(float)
                values=np.array([r/np.sqrt(np.dot(r,r)) for r in values])
                fixed=4*((values-old['mu'][fold])/old['scale'][fold]@old['w'][fold]+.2)
                reproduced['fixed_'+view].append(fixed)
                reproduced['refit_'+view].append(svd_fit_scores(changed[:,v],changed[25:,v],train))
                reproduced['metadata_'+view].append(svd_fit_scores(metadata[v],metadata[v][25:],train))
        stats={}
        for name in cfg['conditions']:
            values=np.array(reproduced[name]);delta=float(np.max(abs(values-stored[name])));maximum=max(maximum,delta)
            assert delta<2e-10,(tid,name,delta)
            correct=0;nll=0.;margin=0.
            for f in range(5):
                for j in range(75):
                    z=values[f,j];actual=stored[name][f,j];y=j//15
                    pred=int(np.argmax(actual));p2=int(np.argmax(z))
                    if pred!=p2:
                        gap=np.sort(actual)[-1]-np.sort(actual)[-2]
                        assert gap<2e-10,(tid,name,j)
                        near_ties.append(dict(task_id=tid,condition=name,fold=f,query_index=j,stored_gap=float(gap)))
                    correct+=int(pred==y)
                    nll+=float(np.log(np.exp(actual-actual.max()).sum())+actual.max()-actual[y])
                    margin+=float(actual[y]-max(actual[c] for c in range(5) if c!=y));predictions+=1
            stats[name]=dict(accuracy_pp=100*correct/375,original_label_NLL=nll/375,original_label_margin=margin/375)
            for k,v in stats[name].items():assert abs(v-eps[tid]['metrics'][name][k])<1e-10,(tid,name,k)
        assert eps[tid]['native_pair_first_support_matches_labels']==int(sum(old['pair'][i,0]==i//5 for i in range(25)))
        replayed.append(dict(task_id=tid,dataset=task['dataset'],stats=stats))
    for key,entry in summary['accuracy'].items():
        results=[]
        for e in replayed:
            q={k:v['accuracy_pp'] for k,v in e['stats'].items()}
            q['fixed_low_minus_fixed_high']=q['fixed_low']-q['fixed_high']
            q['refit_low_minus_refit_high']=q['refit_low']-q['refit_high']
            q['fixed_gap_minus_refit_gap']=q['fixed_low_minus_fixed_high']-q['refit_low_minus_refit_high']
            q['refit_high_minus_fixed_high']=q['refit_high']-q['fixed_high']
            q['refit_low_minus_fixed_low']=q['refit_low']-q['fixed_low']
            results.append((e['dataset'],q[key]))
        rng=np.random.default_rng(cfg['statistics']['seed']);boot=np.zeros(cfg['statistics']['bootstrap_samples']);macro=0.
        for domain in cfg['datasets']:
            values=np.array([v for d,v in results if d==domain]);mean=float(values.mean());macro+=mean/4
            assert abs(mean-entry['by_dataset_pp'][domain])<1e-10
            indices=rng.integers(0,16,size=(len(boot),16))
            boot+=sum(values[indices[:,j]] for j in range(16))/64
        assert abs(macro-entry['mean_pp'])<1e-10
        np.testing.assert_allclose(np.quantile(boot,[.025,.975]),entry['descriptive_CI95_pp'],rtol=0,atol=1e-10)
    result=dict(status='passed',independent_SVD_refit=True,scalar_prediction_records=predictions,
                max_logit_error=maximum,all_metrics_and_bootstraps_verified=True,
                near_tie_argmax_disagreements=near_ties,
                no_query_rows_in_linear_fit=True,no_support_holdout_claim=True,
                new_neural_fits=0,GPU_seconds=0,CPU_seconds=time.monotonic()-start,
                command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__))
    (run/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'))
    (run/'metadata.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();main(a.run.resolve())
