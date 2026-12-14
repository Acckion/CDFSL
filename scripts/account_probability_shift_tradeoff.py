"""Posthoc fixed-output accounting; no method or training intervention selected."""
from datetime import datetime,timezone
import os
from pathlib import Path
import platform
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from source_seen_comparison_audit import ROOT,read,write,sha,logsoftmax


def main():
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s posthoc accounting cap')))
    signal.alarm(120)
    ps=ROOT/'experiments/runs/20261024T161128_765446Z_source_probability_shift_control'
    reg=read(ps/'registration.json');ev=ROOT/reg['config']['evaluation_run']
    binding=ROOT/'experiments/runs/20261024T142141_939843Z_source_teacher_binding_evaluation_recovery'
    weight=ROOT/'experiments/runs/20261024T150731_614644Z_source_binary_weight_control'
    assert read(ps/'completed_research_unit_receipt.json')['status']=='completed_and_curated'
    inputs=[ps/'registration.json',ps/'analysis.json',ps/'source_schedule.npz',ps/'completed_research_unit_receipt.json',
        ev/'tasks.json',ev/'analysis.json',binding/'analysis.json',weight/'analysis.json']
    for parent in [ev,binding,weight,ps]:
        assert sha(parent/'scores.npz')==read(parent/'scores_frozen_before_correctness_join.json')['sha256']
        inputs.extend([parent/'scores.npz',parent/'scores_frozen_before_correctness_join.json'])
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_probability_shift_tradeoff_accounting')
    run.mkdir();(run/'source_code').mkdir();shutil.copy2(Path(__file__),run/'source_code'/Path(__file__).name)
    write(run/'registration.json',dict(status='posthoc_analysis_registered_before_new_accounting',
        UTC=datetime.now(timezone.utc).isoformat(),input_sha256={str(p.relative_to(ROOT)):sha(p) for p in inputs},
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),ROOT/'scripts/source_seen_comparison_audit.py']},
        command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,platform=platform.platform(),
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),CPU_cap_seconds=120,
        scope='After PS outcomes,inspect target structure and exact overlap of original teacher-exclusive corrections across completed controls. All exposed development data. No new inferential primary,selector,threshold or causal source-image attribution.',
        new_neural_fits=0,new_classifier_solutions=0,new_visual_forwards=0,GPU_seconds=0))
    # Probability multiset preservation is not preservation of labeled conditional relations.
    with np.load(ps/'source_schedule.npz') as z:target=z['teacher_directions'].astype(np.float64).reshape(-1,5)
    y=np.tile(np.arange(5).repeat(5),512);rr=np.arange(12800);m=target.argmax(1);wrong=m!=y
    q=np.exp(logsoftmax(4*target));fixed=q.copy();fixed[rr,y]=q[rr,m];fixed[rr,m]=q[rr,y]
    rest=np.array([np.delete(q[i],y[i]) for i in range(12800)])
    newrest=np.array([np.delete(fixed[i],y[i]) for i in range(12800)])
    rank=1+(target>target[rr,y,None]).sum(1)
    changed=np.any(np.argsort(rest,axis=1)!=np.argsort(newrest,axis=1),axis=1)
    r0=rest/rest.sum(1,keepdims=True);r1=newrest/newrest.sum(1,keepdims=True)
    assert np.array_equal(np.sort(q,axis=1),np.sort(fixed,axis=1))
    assert int(wrong.sum())==382
    structure=dict(modified_rows=int(wrong.sum()),true_class_rank_on_errors={str(k):int((wrong&(rank==k)).sum()) for k in range(2,6)},
        non_target_order_changed_rows=int((wrong&changed).sum()),
        conditional_non_target_distribution_changed_rows=int((wrong&(abs(r0-r1).max(1)>1e-12)).sum()),
        probability_multisets_preserved_exactly=True,
        limit='All382error rows change conditional non-target probabilities;only93change their ordering. This doesnot show that those changes caused new-image losses. No alternative target or student fit is selected.')
    # Reuse all11 fixed banks on the exact same384 task contexts.
    old=read(ev/'analysis.json');names=list(old['summary']['uniform']['focal']['correct'])
    names+=['ce_kd_mass_shuffled','ce_kd_relations_shuffled','ce_kd_binary_mass_shuffled_weight_original']
    names+=reg['config']['source']['conditions'];assert len(names)==11
    cache={}
    for parent in [ev,binding,weight,ps]:
        with np.load(parent/'scores.npz') as z:
            for key in z.files:assert key not in cache;cache[key]=z[key].argmax(1)
    tasks=read(ev/'tasks.json');summary={};arrays={}
    for mode in ['uniform','similar']:
        good=[];identities=[];classes=[]
        for t in tasks:
            if t['mode']!=mode:continue
            f=t['focal_local'];sl=slice(224*f,224*(f+1))
            good.append(np.array([cache[t['task_id']+'__'+mode+'__'+n][sl]==f for n in names]))
            identities.append(np.array(t['rows'][25:])[sl]);classes.append(np.full(224,t['focal_class']))
        good=np.concatenate(good,1);identities=np.concatenate(identities);classes=np.concatenate(classes)
        cohort=~good[names.index('baseline')]&~good[names.index('ce_labels')]&good[names.index('Qwen')]
        original=good[names.index('ce_kd_real')];psgood=good[names.index('ce_kd_probability_shift')]
        values={};lost={}
        for i,n in enumerate(names):
            kept=cohort&original&good[i];missed=cohort&original&~good[i];gained=cohort&~original&good[i]
            values[n]=dict(correct=int((cohort&good[i]).sum()),retained_original=int(kept.sum()),
                lost_original=int(missed.sum()),new_beyond_original=int(gained.sum()),
                unique_images_correct=int(len(set(identities[cohort&good[i]].tolist()))),
                unique_images_lost=int(len(set(identities[missed].tolist()))))
            assert values[n]['correct']==values[n]['retained_original']+values[n]['new_beyond_original']
            assert values[n]['retained_original']+values[n]['lost_original']==int((cohort&original).sum())
            lost[n]=missed
        comparison=['ce_kd_mass_shuffled','ce_kd_relations_shuffled','ce_kd_binary_mass_shuffled_weight_original']
        overlap={n:dict(PS_lost_and_other_lost=int((lost['ce_kd_probability_shift']&lost[n]).sum()),
            PS_lost_other_retained=int((lost['ce_kd_probability_shift']&~lost[n]).sum()),
            PS_retained_other_lost=int((cohort&original&psgood&lost[n]).sum())) for n in comparison}
        jointly=cohort&original&~psgood
        for n in comparison:jointly&=~good[names.index(n)]
        byclass={str(c):dict(cohort=int((cohort&(classes==c)).sum()),original_correct=int((cohort&original&(classes==c)).sum()),
            PS_correct=int((cohort&psgood&(classes==c)).sum()),PS_lost_original=int((lost['ce_kd_probability_shift']&(classes==c)).sum())) for c in range(16)}
        summary[mode]=dict(cohort_allocations=int(cohort.sum()),cohort_unique_images=int(len(set(identities[cohort].tolist()))),
            original_correct=int((cohort&original).sum()),original_correct_unique_images=int(len(set(identities[cohort&original].tolist()))),
            methods=values,PS_original_loss_overlap=overlap,
            original_corrections_lost_under_PS_and_all3controls=int(jointly.sum()),
            joint_lost_unique_images=int(len(set(identities[jointly].tolist()))),by_focal_class=byclass)
        arrays[mode+'_correct']=good;arrays[mode+'_cohort']=cohort;arrays[mode+'_image_ids']=identities
        for parent in [ev,binding,weight,ps]:
            a=read(parent/'analysis.json')
            for n,num in a['summary'][mode]['focal']['cells']['B0_L0_T1']['correct'].items():assert values[n]['correct']==num
    np.savez_compressed(run/'paired_masks.npz',**arrays)
    result=dict(status='completed_posthoc_probability_shift_tradeoff_accounting',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)),target_structure=structure,teacher_exclusive_original_correction_overlap=summary,
        mask_sha256=sha(run/'paired_masks.npz'),CPU_seconds=time.monotonic()-begin,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        interpretation_limits=[
            'Exact development-output accounting,not an independent test or training-seed estimate. Repeated contextual allocations and unique image counts are both reported;unique lost and retained image sets can overlap.',
            'Overlap across different finite interventions doesnot establish a common latent feature,cause or useful deployment rule.',
            'Conditional target changes,shared optimization and the refitted readout remain competing explanations. No new neural comparison or alternative target selected.',
        ],new_neural_fits=0,new_visual_forwards=0,new_classifier_solutions=0,GPU_seconds=0,
        target_inputs_opened=False,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    assert result['CPU_seconds']<120
    write(run/'analysis.json',result);write(ROOT/'experiments/results/probability_shift_tradeoff_accounting_20261025.json',result)
    signal.alarm(0)
    print({k:result[k] for k in ['status','run','CPU_seconds']},flush=True)


if __name__=='__main__':main()
