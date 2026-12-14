"""Curate completed transport diagnostics without changing original measurements."""
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
from teacher_head_transport import ROOT,read,write,sha


def main():
    runs={
        'teacher_head_transport': 'experiments/runs/20261022T095228_270970Z_teacher_head_transport',
        'teacher_head_transport_controls': 'experiments/runs/20261022T095711_978074Z_teacher_head_transport_controls',
        'teacher_head_transport_replication': 'experiments/runs/20261022T100516_163071Z_teacher_head_transport_replication',
        'teacher_class_code_decomposition': 'experiments/runs/20261022T101221_685152Z_teacher_class_code_decomposition'}
    results={k:read(ROOT/p/'result.json') for k,p in runs.items()}
    rep=results['teacher_head_transport_replication'];dec=results['teacher_class_code_decomposition']
    lookup={(r['dataset'],r['episode_id'],r['family'],r['condition']):r for r in dec['episodes']}
    datasets=rep['config']['datasets']
    delta=np.array([[((lookup[d,e,'frozen_CLIP_F','actual_teacher']['fused']['correct']-lookup[d,e,'frozen_CLIP_F','class_code_only']['fused']['correct'])-
                      (lookup[d,e,'native_CLIP_F','actual_teacher']['fused']['correct']-lookup[d,e,'native_CLIP_F','class_code_only']['fused']['correct']))/75
                      for e in range(5,20)] for d in datasets])
    rng=np.random.default_rng(20261022);idx=rng.integers(0,15,size=(8000,4,15))
    bs=np.take_along_axis(np.broadcast_to(delta,(8000,4,15)),idx,axis=2).mean((1,2))*100
    posthoc=dict(status='post_outcome_descriptive_accounting',UTC=datetime.now(timezone.utc).isoformat(),
        scope='Difference between frozen and adapted feature-state actual-minus-class-code effects;old development tasks,not a causal feature-erasure effect or a new primary contrast.',
        seed=20261022,bootstrap_samples=8000,mean_pp=float(delta.mean()*100),descriptive_CI95_pp=np.quantile(bs,[.025,.975]).tolist(),
        by_dataset_pp={d:float(delta[j].mean()*100) for j,d in enumerate(datasets)},
        source={str((ROOT/runs['teacher_class_code_decomposition']/'result.json').relative_to(ROOT)):sha(ROOT/runs['teacher_class_code_decomposition']/'result.json')},
        source_script_sha256=sha(Path(__file__)))
    write(ROOT/runs['teacher_class_code_decomposition']/'post_outcome_interaction.json',posthoc)
    interpretation={
        'progress':'Teacher-space positive control now certifies exact decision recovery;the earlier approximate-fidelity control did not. Sixty-task replication tests support-only target content beyond the four-task positive pilot.',
        'exact_control':'All64S25teacher-feature transports recover all100teacher probabilities and native-context winners. This does not eliminate the need for query teacher features in this privileged control.',
        'pilot_correction':'Four-task native-feature teacher transport93/140 did not become a net gain on the fixed60additional development tasks. Native65.622percent,actual65.333,hard-label65.533,wrong-identity65.022,within-class-cycle65.667.',
        'precision':'Actual-minus-hard=-.20pp with adjusted98.333percentCI[-1.00,.578];actual-minus-cycle=-.333[-1.267,.563]. These do not support a1pp increment for this fixed map. Actual-minus-derangement=.311[-.652,1.267],still permits1pp;do not claim equivalence or reject all correct-class relationships.',
        'target_value':'Actual teacher in its original feature space fused with native67.844percent versus native65.622. Full external teacher utility remains;the current CLIP map does not transfer it as a net improvement.',
        'class_code':'Teacher support logits split exactly into class means and within-class residual;the affine predictor is target-linear. Native-feature class-code-only65.622 versus full65.333;frozen code65.511 versus full66.156. Prediction/classification utility is not additive.',
        'correction_accounting':'Frozen full/code rescue counts both190,breaks166versus195;the29net-correct difference is fewer native breaks,not29extra rescues. Native full/code rescues103versus29,breaks116versus29;net-13. These are count differences,not claims that individual corrected sets coincide.',
        'feature_state_interaction':posthoc,
        'cause_unresolved':'Exact teacher-space coverage does not imply CLIP linear recoverability or explain actual neural optimization. More training-output constraints alone did not automatically repair CLIP. Limited linear accessibility,representation/readout bias and actual finite training remain distinct.',
        'reference_membership':'Four of five teacher heads saw each support image. The S25within-class residual contains potential reference-membership effects;it is not verified intrinsic visual attributes. The original U mean targets are outside teacher training supports.',
        'protocol':'Main replication usesS25only and75queries per task;the pilot usedE35for historical matching. No query/U fitting,new neural training or teacher forward. Every task is already development data.',
        'novelty':'Head reuse,classwise target decomposition,confidence controls and relational transfer have prior art. CrossKD/SimKD and2026TGT inform diagnosis,not a new method claim.',
        'remaining_question':'Identify a useful teacher comparison whose expression and new-image execution through student features can be verified,and separate its task/data constraints from actual optimizer behavior before another neural intervention.',
        'new_neural_training_selected':False,
        'claim_boundary':'No stable four-domain supervised5shot gain,no independent confirmation,no unique baseline failure mechanism,no broad teacher-rule rejection.'}
    outputs={}
    for name,r in results.items():
        run=ROOT/runs[name]
        curated={k:r[k] for k in ['date','run','audit','resources','confirmation','new_method_claim','goal_complete']}
        curated.update(status='completed_audited_and_interpreted',config_path='experiments/configs/'+name+'.json',
            run_result_sha256=sha(run/'result.json'),registration_sha256=sha(run/'registration.json'),
            per_episode_results=str((run/'result.json').relative_to(ROOT)),
            git_commit=read(run/'registration.json')['git_commit'],
            literature='docs/literature/teacher_head_transport_20261022.json',interpretation=interpretation,
            page_record=dict(pending=True,page_id='page_6ac3de6c4d6481918242dc9b30133dbe'))
        if 'primary60' in r['aggregates']:curated['primary60']=r['aggregates']['primary60']
        elif name=='teacher_head_transport':curated['aggregates']=r['aggregates']
        else:curated['aggregates']=r['aggregates']
        for k in ['primary_contrasts','actual_minus_class_code']:
            if k in r:curated[k]=r[k]
        out=ROOT/'experiments/results'/(name+'_20261022.json');write(out,curated);outputs[name]=str(out.relative_to(ROOT))
    chain_path=ROOT/'experiments/results/kd_evidence_chain_20261020.json';chain=read(chain_path)
    chain['as_of_UTC']=datetime.now(timezone.utc).isoformat()
    chain['status']='exact_teacher_head_control_passed_support_only_transport_content_unresolved'
    chain['teacher_head_transport_followup']=dict(results={k:dict(path=p,sha256=sha(ROOT/p)) for k,p in outputs.items()},interpretation=interpretation,
        GPU_seconds=0,new_neural_training=0,independent_confirmation=False,page_record=dict(pending=True,page_id='page_6ac3de6c4d6481918242dc9b30133dbe'))
    chain['active_question']=interpretation['remaining_question']
    lit='docs/literature/teacher_head_transport_20261022.json'
    if isinstance(chain.get('literature_scope_files'),list) and lit not in chain['literature_scope_files']:chain['literature_scope_files'].append(lit)
    chain['goal_complete']=False;write(chain_path,chain)
    print(json.dumps(dict(outputs=outputs,status=chain['status'],posthoc_interaction=posthoc['descriptive_CI95_pp'],total_CPU_seconds=sum(r['resources']['CPU_seconds'] for r in results.values())),ensure_ascii=False))


if __name__=='__main__':main()
