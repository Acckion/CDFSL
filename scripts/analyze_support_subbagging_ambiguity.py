"""Post-hoc decomposition on development outputs; no decisions or new predictions."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def analyze():
    start=time.monotonic();cp=ROOT/'experiments/results/support_subbagging_20261019.json';r=json.loads(cp.read_text())
    assert r['audit']['status']=='passed';run=Path(r['run']);out=[];truth=np.repeat(np.arange(5),15);y=np.eye(5)[truth]
    for e in r['episodes']:
        p=run/(e['task_id']+'_scores.npz');assert sha(p)==e['scores_sha256']
        row={'task_id':e['task_id'],'dataset':e['dataset'],'methods':{}}
        with np.load(p) as f:
            for kind,key in [('subset','primary'),('full','full_seed_ensemble')]:
                logits=f[kind+'_logits'];v=np.exp(logits-logits.max(-1,keepdims=True));v/=v.sum(-1,keepdims=True)
                mean=v.mean(0);np.testing.assert_allclose(mean,f[key],atol=1e-14,rtol=0)
                pred=v.argmax(-1);correct=pred==truth[None,:];ensemble_correct=mean.argmax(-1)==truth
                member_brier=float(np.square(v-y).sum(-1).mean());ensemble_brier=float(np.square(mean-y).sum(-1).mean())
                diversity=float(np.square(v-mean).sum(-1).mean())
                assert abs(member_brier-ensemble_brier-diversity)<1e-13
                row['methods'][kind]={
                    'member_mean_accuracy':float(100*correct.mean()),'ensemble_accuracy':float(100*ensemble_correct.mean()),
                    'ensemble_minus_member_accuracy_pp':float(100*(ensemble_correct.mean()-correct.mean())),
                    'prediction_disagreement_pct':float(100*np.mean([np.mean(pred[i]!=pred[j]) for i,j in [(0,1),(0,2),(1,2)]])),
                    'pair_double_fault_pct':float(100*np.mean([np.mean(~correct[i]&~correct[j]) for i,j in [(0,1),(0,2),(1,2)]])),
                    'all_three_wrong_pct':float(100*np.mean(~correct.any(0))),
                    'all_three_correct_pct':float(100*np.mean(correct.all(0))),
                    'member_mean_Brier':member_brier,'ensemble_Brier':ensemble_brier,'ambiguity_Brier_reduction':diversity}
                assert abs(row['methods'][kind]['ensemble_accuracy']-e['accuracy'][key])<1e-10
        out.append(row)
    domains=list(r['config']['datasets']);summary={}
    for d in [*domains,'macro']:
        es=[e for e in out if d=='macro' or e['dataset']==d]
        summary[d]={kind:{k:float(np.mean([e['methods'][kind][k] for e in es])) for k in es[0]['methods'][kind]} for kind in ['subset','full']}
    result={'status':'completed_descriptive_posthoc_no_new_method','source_result':str(cp),'source_result_sha256':sha(cp),
            'script_sha256':sha(__file__),'command':[sys.executable,*sys.argv],'episodes':out,'summary':summary,
            'limits':['Development tasks only; does not establish new-task gain','Brier ambiguity decomposition and error correlation are established ensemble diagnostics','Prediction disagreement alone does not establish useful uncertainty or accuracy gains','No configuration, weights, checkpoint or rule changes feed from this analysis into confirmation'],
            'CPU_seconds':time.monotonic()-start,'GPU_seconds':0}
    destination=ROOT/'experiments/results/support_subbagging_ambiguity_20261019.json';destination.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'macro':summary['macro'],'CPU_seconds':result['CPU_seconds']},ensure_ascii=False))


if __name__=='__main__':analyze()
