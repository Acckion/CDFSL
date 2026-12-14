"""Does finite score interaction affect decisions,and does removing it help?"""
from datetime import datetime,timezone
import os
from pathlib import Path
import sys
import time
import numpy as np
from source_visual_relation_kd import ROOT,read,write,sha

RUN=ROOT/'experiments/runs/20261024T083330_256324Z_source_target_bundle_crossing'
CORNERS=['S0_A0','S0_A1','S1_A0','S1_A1']
DOMAINS=['CropDiseases','EuroSAT RGB','ISIC 2018 Task 3','ChestX']


def main():
    start=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert read(RUN/'resume_process.json')['status']=='completed_fixed_analysis'
    tasks=read(RUN/'tasks.json');records=read(RUN/'records.json')
    mapping={(r['task_id'],r['corner']):r for r in records}
    paths=[Path(__file__),RUN/'analysis.json',RUN/'tasks.json',RUN/'records.json']
    paths += [RUN/r['output'] for r in records]
    pins={str(p):sha(p) for p in paths}
    regpath=RUN/'score_additivity_registration.json';assert not regpath.exists()
    write(regpath,dict(UTC=datetime.now(timezone.utc).isoformat(),
        status='posthoc_after_fourcorner_accuracy_before_score_surrogate_outcomes',
        question='Can accuracy interaction be explained by additive scores crossing argmax thresholds,and is uniform removal of score interaction beneficial?',
        fixed_counterfactual='Zadd=Z10+Z01-Z00;allcoefficients1,nofit. Centerclassscoresforresidualnormonly. '
            'Freezeall80querysurrogateoutputs before correctness joins. ReportactualRversusZadd,not selectamethod.',
        falsifiers='Identicalactual/additivedecisions leave threshold effects sufficient at the decision level. '
            'Decisiondifferencesestablishfiniteoutputinteraction,not encoder-internalnonlinearity or gradientconflict. '
            'IfactualRoutperformsZadd,uniforminteractionremoval isnot a supported repair. '
            'A CIcrossingzero is insufficient precision,not equivalence.',
        scope='Exposeddevelopmenttasks. Scoresincludevision,L2normalization,textLoRAandCoOp;'
            'additivesurrogateisnotanindependentlytrainednetworkoraproposeddeploymentmethod.',
        primary='ActualS1_A1accuracyminusadditivesurrogate,95%pairedstratifiedbootstrap4000drawsseed20261103.',
        input_hashes=pins,command=[sys.executable,*sys.argv],CPU_seconds_cap=120,new_GPU_seconds=0,new_fits=0,goal_complete=False))
    arrays={};residuals=[];margins=[];changed=[]
    for task in tasks:
        tid=task['task_id'];scores={}
        for c in CORNERS:
            with np.load(RUN/mapping[tid,c]['output']) as z:scores[c]=z['joint_logits'][25:].astype(np.float64)
        add=scores['S1_A0']+scores['S0_A1']-scores['S0_A0'];actual=scores['S1_A1']
        arrays[tid+'__additive']=add;arrays[tid+'__actual']=actual
        residual=actual-add;residual-=residual.mean(1,keepdims=True)
        residuals.extend(np.linalg.norm(residual,axis=1).tolist())
        sorted_scores=np.sort(actual,axis=1);margins.extend((sorted_scores[:,-1]-sorted_scores[:,-2]).tolist())
        changed.extend((actual.argmax(1)!=add.argmax(1)).tolist())
    np.savez_compressed(RUN/'score_additivity_predictions.npz',**arrays)
    write(RUN/'score_additivity_frozen_before_truth.json',dict(output_sha256=sha(RUN/'score_additivity_predictions.npz'),
        coefficients_selected=False,query_labels_used_for_construction=False))
    truth=np.repeat(np.arange(5),15);rows=[]
    for task in tasks:
        tid=task['task_id'];actual=arrays[tid+'__actual'].argmax(1);add=arrays[tid+'__additive'].argmax(1)
        good=actual==truth;other=add==truth
        rows.append(dict(task_id=tid,dataset=task['dataset'],actual_correct=int(good.sum()),additive_correct=int(other.sum()),
            actual_only=int((good&~other).sum()),additive_only=int((other&~good).sum()),changed=int((actual!=add).sum())))
    values=np.array([[r['actual_correct']-r['additive_correct'] for r in rows if r['dataset']==d] for d in DOMAINS])
    draws=np.random.default_rng(20261103).integers(0,20,(4000,4,20))
    bootstrap=values[np.arange(4)[None,:,None],draws].sum(axis=(1,2))*100/6000
    scalar=[sum(int(values[d,int(i)]) for d in range(4) for i in draws[j,d])*100/6000 for j in range(4000)]
    np.testing.assert_allclose(bootstrap,scalar,atol=1e-12,rtol=0)
    totals={k:sum(r[k] for r in rows) for k in ['actual_correct','additive_correct','actual_only','additive_only','changed']}
    assert totals['actual_correct']==read(RUN/'analysis.json')['counts']['S1_A1_joint_text']
    assert totals['actual_only']-totals['additive_only']==totals['actual_correct']-totals['additive_correct']
    for p,h in pins.items():assert sha(Path(p))==h,p
    assert time.monotonic()-start<120
    result=dict(status='completed_frozen_score_counterfactual_with_scalar_interval_replay',
        UTC=datetime.now(timezone.utc).isoformat(),totals=totals,rows=rows,
        actual_minus_additive_pp=float(values.sum()*100/6000),descriptive_95CI_pp=np.quantile(bootstrap,[.025,.975]).tolist(),
        by_dataset={d:{k:sum(r[k] for r in rows if r['dataset']==d) for k in totals} for d in DOMAINS},
        centered_logit_residual_L2_quantiles=np.quantile(residuals,[.25,.5,.75,.9]).tolist(),
        actual_top2_margin_quantiles=np.quantile(margins,[.25,.5,.75,.9]).tolist(),
        registration_sha256=sha(regpath),CPU_seconds=time.monotonic()-start,new_GPU_seconds=0,new_fits=0,
        scope='Fixedfunction-levelcounterfactualincludesbothmodalitiesandnormalization;notanencoderorgradientmechanismproof.',
        independent_confirmation=False,new_method_claim=False,goal_complete=False)
    write(RUN/'score_additivity.json',result)
    write(ROOT/'experiments/results/source_target_score_additivity_20261024.json',{k:v for k,v in result.items() if k!='rows'})
    print({k:result[k] for k in ['status','totals','actual_minus_additive_pp','descriptive_95CI_pp','CPU_seconds']})


if __name__=='__main__':main()
