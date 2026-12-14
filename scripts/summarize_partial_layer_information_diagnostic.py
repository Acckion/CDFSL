import sys,json,time
from pathlib import Path
import numpy as np
sys.path.insert(0,'scripts')
import compare_adaptation as base
from layer_information import all_readouts
from audit_layer_information_diagnostic import independent_scores
run=Path('experiments/runs/20261016T100800_195733Z_layer_information_diagnostic')
start=time.monotonic()
meta=json.loads((run/'metadata.json').read_text()); cfg=meta['config']
rows=[json.loads(s) for s in (run/'full_conditions.jsonl').read_text().splitlines()]
sy=np.repeat(np.arange(5),5); qy=np.repeat(np.arange(5),15)
records=[]; maxerr=0
for row in rows:
    assert base.sha256(run/row['output'])==row['output_sha256']
    with np.load(run/row['output']) as f: z={k:f[k] for k in f.files}
    scored={'native_joint':z['native_logits'].astype(float)}
    details={}
    for state in ['frozen','adapted']:
        features={k[len(state)+1:]:v for k,v in z.items() if k.startswith(state+'_')}
        scores,info=all_readouts(features,sy,cfg)
        scored.update({state+'_'+k:v for k,v in scores.items()});details[state]=info
        # Independent kernel-mean implementation for all principal comparisons.
        kernels={k:features[k].astype(float)@features[k].astype(float).T for k in ['F','H','I','P8','P12']}
        kernels['B']=sum(kernels[k] for k in ['F','H','I','P8','P12'])/5
        kernels['G']=(kernels['F']+2*kernels['H']+2*kernels['I'])/5
        for key,kernel in kernels.items():
            check=independent_scores(kernel,sy)
            maxerr=max(maxerr,float(np.abs(check-scores[key]).max()))
            np.testing.assert_allclose(check,scores[key],atol=1e-6)
            np.testing.assert_array_equal(check.argmax(1),scores[key].argmax(1))
    rec={k:row[k] for k in ['task_id','dataset','episode_id']};rec['methods']={};rec['details']=details
    for name,s in scored.items():
        rec['methods'][name]={'accuracy_pct':float(100*np.mean(s[25:].argmax(1)==qy)),'support_accuracy_pct':float(100*np.mean(s[:25].argmax(1)==sy)),'predictions':s[25:].argmax(1).tolist(),'scores':s[25:].tolist()}
    records.append(rec)
(run/'partial_episode_readouts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
rng=np.random.default_rng(2050)
draws={};groups={}
for d in cfg['datasets']:
    ids=np.array([i for i,r in enumerate(records) if r['dataset']==d]);groups[d]=ids
    draws[d]=rng.choice(ids,(4000,len(ids)),replace=True)
methods=list(records[0]['methods']);stats={};pairs={}
for d,ids in groups.items():
    stats[d]={k:float(np.mean([records[i]['methods'][k]['accuracy_pct'] for i in ids])) for k in methods}
# Equal domain weighting, even though ChestX has fewer completed episodes.
stats['macro']={k:float(np.mean([stats[d][k] for d in cfg['datasets']])) for k in methods}
for a,b in [('frozen_B','frozen_F'),('frozen_B','native_joint'),('frozen_B','frozen_F_RBF'),('frozen_B','frozen_G'),('frozen_B','frozen_B_shuffle_mean'),('adapted_B','adapted_F'),('adapted_B','native_joint')]:
    name=a+'_minus_'+b;x=np.array([r['methods'][a]['accuracy_pct']-r['methods'][b]['accuracy_pct'] for r in records]);pairs[name]={}
    macro=[]
    for d,ids in groups.items():
        boot=x[draws[d]].mean(1);macro.append(boot)
        pairs[name][d]={'mean':float(x[ids].mean()),'bootstrap95':np.quantile(boot,[.025,.975]).tolist()}
    pairs[name]['macro']={'mean':float(np.mean([x[ids].mean() for ids in groups.values()])),'bootstrap95':np.quantile(np.mean(macro,axis=0),[.025,.975]).tolist()}
report={'status':'partial_budget_exhausted','formal_gate_decision_eligible':False,'completed':len(rows),'planned':80,'counts':{d:len(v) for d,v in groups.items()},'statistics':stats,'comparisons_pp':pairs,'runtime_seconds':meta['stages']['full']['elapsed_seconds'],'smoke_seconds':meta['stages']['smoke']['elapsed_seconds'],'partial_audit':{'independent_principal_readout_scores_and_predictions':True,'max_score_error':maxerr},'CPU_seconds':time.monotonic()-start,'query_label_tuning':False}
(run/'partial_results.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'status':report['status'],'counts':report['counts'],'primary':{d:{k:stats[d][k] for k in ['frozen_F','frozen_B','native_joint','adapted_F','adapted_B']} for d in stats},'comparisons':{k:v['macro'] for k,v in pairs.items()},'CPU_seconds':report['CPU_seconds'],'max_independent_score_error':maxerr}),flush=True)
