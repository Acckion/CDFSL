"""Independent reconstruction of cached-logit compensation diagnostics."""
import hashlib
import json
import sys
from pathlib import Path
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fit(rr, domains, resamples, seed):
    features = ['cancellation','support_initial_ce','support_ce_improvement','support_displacement']
    x = np.empty((len(rr),len(domains)+4)); y = np.empty(len(rr))
    for j,d in enumerate(domains):
        inds = [i for i,r in enumerate(rr) if r['dataset']==d]
        x[inds,:len(domains)] = 0
        x[inds,j] = 1
        for k,f in enumerate(features):
            vals = np.asarray([rr[i][f] for i in inds])
            x[inds,len(domains)+k] = (vals-vals.mean())/max(vals.std(),1e-8)
        vals = np.asarray([rr[i]['query_margin_gain'] for i in inds])
        y[inds] = (vals-vals.mean())/max(vals.std(),1e-8)
    groups = {d: sorted(set(r['episode'] for r in rr if r['dataset']==d)) for d in domains}
    solve = lambda ii: float(np.linalg.pinv(x[ii],rcond=1e-15).dot(y[ii])[len(domains)])
    point = solve(list(range(len(rr))))
    rng = np.random.default_rng(seed); samples=[]; loo=[]
    for _ in range(resamples):
        ix=[]
        for d in domains:
            for e in rng.choice(groups[d],len(groups[d]),replace=True):
                ix += [i for i,r in enumerate(rr) if r['dataset']==d and r['episode']==int(e)]
        samples.append(solve(ix))
    for d in domains:
        for e in groups[d]:
            loo.append(solve([i for i,r in enumerate(rr) if not (r['dataset']==d and r['episode']==e)]))
    return point,np.quantile(samples,[.025,.975]),float(np.mean(np.array(loo)<0)),float(np.linalg.cond(x))


def main():
    start=time.monotonic(); run=Path(sys.argv[1]); cfg=json.loads((run/'config.json').read_text())
    summary=json.loads((run/'summary.json').read_text()); rows=json.loads((run/'pairs.json').read_text())
    records=json.loads((run/'episodes.json').read_text()); inputs=json.loads((run/'lineage.json').read_text())
    meta=json.loads((run/'metadata.json').read_text())
    assert digest(run/'config.json') == meta['config_sha256']
    assert digest(run/'implementation.py') == meta['runner_sha256']
    bykey={(r['dataset'],r['episode'],*r['pair']):r for r in rows}
    checked=0
    for inp in inputs:
        file=ROOT/inp['logits_file']; assert digest(file)==inp['logits_sha256']
        assert digest(file.parent/'metadata.json')==inp['metadata_sha256']
        md=json.loads((file.parent/'metadata.json').read_text())
        assert digest(md['manifest'])==inp['manifest_sha256']==md['manifest_sha256']
        raw=torch.load(file,map_location='cpu',weights_only=True)
        scores={k:np.asarray(v,dtype=np.float64) for k,v in raw['corners'].items()}
        labels=np.r_[np.asarray(raw['support_labels']),np.asarray(raw['query_labels'])]
        assert len(labels)==100 and len(set(labels))==5
        fulladd=scores['L0']+scores['0C']-scores['00']
        np.testing.assert_allclose(scores['LC']-fulladd,raw['interaction'],atol=1e-5,rtol=1e-5)
        er=next(e for e in records if e['dataset']==inp['dataset'] and e['episode']==inp['episode'])
        for k,col in [('LC','joint_accuracy'),('00','initial_accuracy')]:
            np.testing.assert_allclose(er[col],np.mean(scores[k][25:].argmax(1)==labels[25:])*100,atol=1e-8)
        np.testing.assert_allclose(er['additive_accuracy'],np.mean(fulladd[25:].argmax(1)==labels[25:])*100,atol=1e-8)
        for a in range(5):
            for b in range(a+1,5):
                r=bykey[(inp['dataset'],inp['episode'],a,b)]
                margins={}; displacement=[]
                for k,z in scores.items():
                    margins[k]=np.asarray([(z[i,a]-z[i,b])*(1 if labels[i]==a else -1) for i in range(100) if labels[i] in (a,b)])
                # Balanced support precedes balanced query in the archived concatenation.
                assert all(len(v)==40 for v in margins.values())
                alpha=margins['L0'][:10]-margins['00'][:10]
                beta=margins['0C'][:10]-margins['00'][:10]
                denominator=sum(abs(alpha))+sum(abs(beta))
                cancellation=1-sum(abs(alpha+beta))/denominator if denominator>1e-7 else 0.
                for i in range(25):
                    if labels[i] in (a,b):
                        d=scores['LC'][i]-scores['00'][i]
                        displacement.extend((d-d.mean())**2)
                initloss=np.mean([np.log1p(np.exp(-m)) for m in margins['00'][:10]])
                finalloss=np.mean([np.log1p(np.exp(-m)) for m in margins['LC'][:10]])
                expect={'cancellation':max(0.,min(1.,float(cancellation))), 'support_initial_ce':initloss,
                        'support_ce_improvement':initloss-finalloss,'support_displacement':np.sqrt(np.mean(displacement)),
                        'support_margin_gain':np.mean(margins['LC'][:10]-margins['00'][:10]),
                        'query_margin_gain':np.mean(margins['LC'][10:]-margins['00'][10:]),
                        'support_interaction_margin':np.mean(margins['LC'][:10]-margins['L0'][:10]-margins['0C'][:10]+margins['00'][:10]),
                        'query_interaction_margin':np.mean(margins['LC'][10:]-margins['L0'][10:]-margins['0C'][10:]+margins['00'][10:])}
                for k,v in expect.items(): np.testing.assert_allclose(v,r[k],atol=1e-9,rtol=1e-9)
                checked+=1
    domains=list(cfg['datasets']); n=50 if summary['smoke_only'] else 2000
    diagnostics={}
    for ds,rr,ref in [('pooled',rows,summary['pooled'])]+[(d,[r for r in rows if r['dataset']==d],summary['datasets'][d]) for d in domains]:
        dd=domains if ds=='pooled' else [ds]
        value,ci,loo,condition=fit(rr,dd,n,cfg['bootstrap_seed'])
        np.testing.assert_allclose(value,ref['cancellation_coefficient'],atol=1e-9)
        np.testing.assert_allclose(ci,ref['bootstrap_ci95'],atol=1e-9)
        np.testing.assert_allclose(loo,ref['leave_one_episode_out_negative_fraction'],atol=1e-9)
        diagnostics[ds]={'design_condition_number':condition}
    stable=[d for d in domains if summary['datasets'][d]['cancellation_coefficient']<0 and summary['datasets'][d]['leave_one_episode_out_negative_fraction']>=.8 and summary['datasets'][d]['rank']==summary['datasets'][d]['columns']]
    harmed=[]
    for d in domains:
        rr=[r for r in rows if r['dataset']==d]
        rate=sum(r['support_margin_gain']>0 and r['query_margin_gain']<0 for r in rr)/len(rr)
        np.testing.assert_allclose(rate,summary['datasets'][d]['support_gain_query_harm_pair_fraction'])
        if rate>=.1: harmed.append(d)
    passed=not summary['smoke_only'] and summary['pooled']['bootstrap_ci95'][1]<0 and len(stable)>=2 and len(harmed)>=2 and summary['pooled']['rank']==summary['pooled']['columns']
    assert passed==summary['gate']['passed']
    assert checked==len(rows)==len(inputs)*10
    result={'passed':True,'pairs_independently_reconstructed':checked,'episodes':len(inputs),'gate_reproduced':passed,
            'bootstrap_replays_per_regression':n,'diagnostics':diagnostics,'runtime_seconds':time.monotonic()-start,
            'auditor_sha256':digest(__file__),'run_summary_sha256':digest(run/'summary.json')}
    (run/'independent_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
