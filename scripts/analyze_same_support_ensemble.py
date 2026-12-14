"""Fixed same-support seed ensemble diagnostic; no extra labels or new fits."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'experiments/runs/20261015T114211_297438Z_support_seed_diagnostic'


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    started=time.monotonic();assert read(SOURCE/'independent_audit.json')['status']=='passed'
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_same_support_ensemble')
    run.mkdir(exist_ok=False)
    plan={'date':'2026-10-19','study':'same_support_predictive_uncertainty_diagnostic','status':'post_hoc_reuse_pilot',
          'source':str(SOURCE),'source_metadata_sha256':sha(SOURCE/'metadata.json'),
          'source_conditions_sha256':sha(SOURCE/'full_conditions.jsonl'),'script_sha256':sha(Path(__file__)),
          'support_group':'A only','training_seeds':[0,1,2],'primary':'equal arithmetic mean of class probabilities',
          'secondary':'equal mean logits','controls':['mean individual accuracy','seed0','three copies of seed0'],
          'ignored':'All B/C conditions and their labels; never average models with different support pools',
          'budget':{'CPU_seconds':60,'threads':2,'GPU_seconds':0,'new_fits':0,'extra_support_labels':0},
          'statistics':{'draws':4000,'seed':2090,'resampling':'paired episodes within domain, macroequal4domains'},
          'continue_gate':'Probability ensemble minus mean single-seed accuracy>=1pp with paired lower95>0; >=2positive domains; no domain<-1pp.',
          'query_label_tuning':False,'limits':['Only8previously viewed development tasks','3times model inference cost; no efficiency claim',
                                           'Averaging NLL improvement versus mean member loss is a Jensen inequality, not a novel mechanism',
                                           'Deep ensembling is established; this is an empirical gate, not an innovation claim']}
    (run/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    (run/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    tasks=read(SOURCE/'tasks.json');rows=[json.loads(l) for l in (SOURCE/'full_conditions.jsonl').read_text().splitlines()]
    labels=np.repeat(np.arange(5),15);episodes=[]
    for task in tasks:
        selected=[r for r in rows if r['task_id']==task['task_id'] and r['support_group']=='A']
        selected=sorted(selected,key=lambda r:r['training_seed']);assert [r['training_seed'] for r in selected]==[0,1,2]
        values=[]
        for r in selected:
            p=SOURCE/r['logits'];assert sha(p)==r['logits_sha256']
            assert not r['query_labels_passed_to_model'] and r['frozen_state_exact']
            with np.load(p) as f:z=f['adapted'][75:].astype(np.float64)
            assert z.shape==(75,5);values.append(z)
        logits=np.stack(values);e=np.exp(logits-logits.max(-1,keepdims=True));probs=e/e.sum(-1,keepdims=True)
        single=(probs.argmax(-1)==labels).mean(-1)*100
        probability_average=probs.mean(0);logit_average=logits.mean(0)
        duplicate=np.mean([probs[0]]*3,axis=0)
        np.testing.assert_array_equal(duplicate.argmax(1),probs[0].argmax(1))
        acc=float(100*np.mean(probability_average.argmax(1)==labels))
        episodes.append({'task_id':task['task_id'],'dataset':task['dataset'],
                         'input_scores_sha256':[r['logits_sha256'] for r in selected],
                         'single_seed_accuracy':single.tolist(),'mean_single_accuracy':float(single.mean()),
                         'probability_ensemble_accuracy':acc,'logit_ensemble_accuracy':float(100*np.mean(logit_average.argmax(1)==labels)),
                         'seed0_accuracy':float(single[0]),'delta_ensemble_mean_pp':acc-float(single.mean()),
                         'member_mean_NLL':float(-np.log(np.take_along_axis(probs,labels[None,:,None],axis=-1)).mean()),
                         'ensemble_NLL':float(-np.log(probability_average[np.arange(75),labels]).mean()),
                         'query_support_A_indices':task['supports']['A'],'query_indices':task['query']})
    assert len(episodes)==8
    domains=list(dict.fromkeys(e['dataset'] for e in episodes));rng=np.random.default_rng(2090);groups={};draws={}
    for d in domains:
        ids=np.array([i for i,e in enumerate(episodes) if e['dataset']==d]);assert len(ids)==2
        groups[d]=ids;draws[d]=rng.choice(ids,(4000,2),replace=True)
    groups['macro']=np.arange(8);draws['macro']=np.hstack(list(draws.values()))
    def stat(field):
        x=np.array([e[field] for e in episodes]);return {d:{'mean':round(float(x[ids].mean()),12),'paired95':np.round(np.quantile(x[draws[d]].mean(1),[.025,.975]),12).tolist()} for d,ids in groups.items()}
    stats={f:stat(f) for f in ['mean_single_accuracy','seed0_accuracy','probability_ensemble_accuracy','logit_ensemble_accuracy','delta_ensemble_mean_pp','member_mean_NLL','ensemble_NLL']}
    delta=stats['delta_ensemble_mean_pp']
    checks={'gain_and_paired_lower':delta['macro']['mean']>=1 and delta['macro']['paired95'][0]>0,
            'at_least2positive_domains':sum(delta[d]['mean']>0 for d in domains)>=2,
            'no_domain_below_minus1pp':min(delta[d]['mean'] for d in domains)>=-1}
    result={**plan,'run':str(run),'episodes':episodes,'statistics':stats,'gate_components':checks,
            'continue_gate_met':bool(all(checks.values())),'CPU_seconds':time.monotonic()-started}
    assert result['CPU_seconds']<60
    (run/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'run':str(run),'statistics':stats,'gate_components':checks,'continue_gate_met':result['continue_gate_met'],'CPU_seconds':result['CPU_seconds']},ensure_ascii=False))


if __name__=='__main__':main()
