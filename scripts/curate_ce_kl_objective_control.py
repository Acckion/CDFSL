"""Curate the completed source-only objective comparison; no new fits."""
from datetime import datetime,timezone
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261024T101021_705774Z_source_ce_kl_objective_control'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def create(p,v):
    assert not p.exists(),p
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')

def main():
    start=time.monotonic();a=read(RUN/'analysis.json');proc=read(RUN/'process.json')
    assert proc['exit_code']==proc['CPU_analysis_exit_code']==0 and proc['wall_seconds']<=2400
    assert proc['peak_observed_GPU_MiB']<=2.75*1024 and proc['peak_child_RSS_bytes']<=6*1024**3
    assert a['independent_primal_solutions']==672 and a['legacy_count_MSE_replays']==1568
    assert a['both_primary_intervals_scalar_replayed']
    paths=[RUN/'analysis.json',RUN/'source_scores.npz',RUN/'registration.json',RUN/'process.json',
           RUN/'gpu_smoke.json',Path(__file__)]
    pins={str(p):sha(p) for p in paths}
    create(RUN/'curation_registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        scope='All10sourcebanks,bothsplits,all8native/CElabel/Qwencorrectnesscells;exacteventaccounting,not a new significance test or method selection.',
        input_hashes=pins,command=[sys.executable,*sys.argv],new_GPU_seconds=0,new_fits=0))
    names=list(a['summary']['validation']['correct']);truth=np.repeat(np.arange(5),5)
    rows=[];table=[]
    with np.load(RUN/'source_scores.npz') as z:
        for row in a['rows']:
            tid=row['task_id'];good={m:z[tid+'__'+m].argmax(1)==truth for m in names}
            for m in names:assert int(good[m].sum())==row['counts'][m]
            B,L,T=[good[m] for m in ['baseline','ce_labels','Qwen']]
            cells={}
            for b in [0,1]:
                for l in [0,1]:
                    for t in [0,1]:
                        mask=(B==b)&(L==l)&(T==t)
                        cells[f'B{b}_L{l}_T{t}']=dict(n=int(mask.sum()),correct={m:int((mask&g).sum()) for m,g in good.items()})
            pairs={}
            for ref in ['baseline','ce_labels','ce_kd_shuffle','shared_label_teacher','labels']:
                real=good['ce_kd_real'];other=good[ref]
                pairs[ref]=dict(wins=int((real&~other).sum()),losses=int((~real&other).sum()),
                    fewer_native_errors_corrected=int((other&~B).sum()-(real&~B).sum()),
                    fewer_native_successes_broken=int((~other&B).sum()-(~real&B).sum()))
            rows.append(dict(task_id=tid,split=row['split'],focal_class=row['focal_class'],cells=cells,pairs=pairs))
    pooled={}
    for sp in ['train','validation']:
        rr=[r for r in rows if r['split']==sp]
        cells={key:dict(n=sum(r['cells'][key]['n'] for r in rr),
            correct={m:sum(r['cells'][key]['correct'][m] for r in rr) for m in names}) for key in rr[0]['cells']}
        pairs={ref:{k:sum(r['pairs'][ref][k] for r in rr) for k in rr[0]['pairs'][ref]}
               for ref in rr[0]['pairs']}
        for v in pairs.values():assert v['wins']-v['losses']==v['fewer_native_successes_broken']-v['fewer_native_errors_corrected']
        counts=a['summary'][sp]['correct']
        interaction=(counts['ce_kd_real']-counts['ce_labels'])-(counts['shared_label_teacher']-counts['labels'])
        pooled[sp]=dict(cells=cells,pairs=pairs,objective_form_teacher_increment_difference_correct=interaction)
        for m in names:
            table.append(dict(dataset='miniImageNet',split=sp,head='frozen_source_visual_ridge',method=m,
                correct=counts[m],query_allocations=a['summary'][sp]['query_allocations'],
                accuracy_percent=a['summary'][sp]['accuracy_percent'][m],
                descriptive_CI95_low=a['summary'][sp]['descriptive_accuracy95CI_percent'][m][0],
                descriptive_CI95_high=a['summary'][sp]['descriptive_accuracy95CI_percent'][m][1]))
    assert pooled['validation']['pairs']['ce_labels']['fewer_native_successes_broken']==13
    assert pooled['validation']['pairs']['ce_labels']['fewer_native_errors_corrected']==8
    output=ROOT/'experiments/results/source_ce_kl_accuracy_20261024.tsv';assert not output.exists()
    with output.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(table[0]),delimiter='\t');writer.writeheader();writer.writerows(table)
    for p,h in pins.items():assert sha(Path(p))==h,p
    create(RUN/'curation.json',dict(status='completed_all20accuracyrows_and_exact_cohort_accounting',
        UTC=datetime.now(timezone.utc).isoformat(),pooled=pooled,rows=rows,input_hashes=pins,
        table=str(output.relative_to(ROOT)),table_sha256=sha(output),CPU_seconds=time.monotonic()-start,new_GPU_seconds=0,new_fits=0))
    interpretation=dict(UTC=datetime.now(timezone.utc).isoformat(),status='completed_source_objective_control',
        run=str(RUN.relative_to(ROOT)),source_summary=a['summary'],accounting=pooled,
        findings=[
            'All3newsourcefits completed512steps. Held-source-class CEreal2333/2400(97.2083),CElabels2328(97.0),CEshuffle2324(96.8333). Primarydescriptive97.5percentCIs are[-.375,.75]ppand[-.208333,1.041667]pp;bothinconclusive.',
            'CErealversusmatchedCElabels hasnet5morecorrect =13fewerbrokennative successes minus8fewerrescuednativeerrors. VersusCEshuffle,net9=12fewerbreaks minus3fewerrescues. Thesearegroupnetcounts,notcausalfeaturepreservation or exactpairedimageidentities.',
            'Among50nativewrong/Qwencorrectheldsourceallocations,CEreal31versusCElabels37andCEshuffle33. The teacher-only advantage is notestablished despite thepositiveoverallpointestimate.',
            'Onsource trainingtasks,CEreal3169/3200isbelowCElabels3185andCEshuffle3183. Betterheldsourcepointaccuracycoexistswithlowertrainingfit;regularization/retention remains an important competing explanation.',
            'CErealversusoldsharedMSEimproves21correct,whileCElabelsversusoldlabelMSEimproves12. Thedifferencein teacherincrementis9correct(.375pp);this isposthoc signedarithmetic,not a new inferential test or unique loss mechanism.',
            'No cross-domain or jointCoOp+LoRAtarget result was produced. Sourceeffectprecision and source/targetmechanism differences do notjustify broadly rejecting or accepting teacherknowledge transfer.'
        ],
        next_mechanism_question='Does a source teacher drawn onlyfromtheoriginalCLIP already reproduce the apparent retention benefit? A matched self-teacher would test priorpreservation without addingexternalmodelknowledge;not a newmethod.',
        limits=['Same oldsource developmentdata;focalclassblockintervals are descriptive and images/competitors recur.',
                'Only sourceobjectiveformchanges;unit logitnorm remains fixed. Notcomplete conventionalKDrecipe reproduction.',
                'RawQwenvisualridge is theteacher;not fullMLLMlanguageinference. Source trainingupdatesvisualLoRAonly. Targetjointbaselineunchanged.',
                'A gainfromselfKDcouldwitnessregularizationwithoutnewexternalinformation,butwouldnotprovethateveryexternalteacherbenefit is redundant. Any real/selfcomparisonalsochanges teacheroutputquality.'],
        resources=dict(GPU_process_seconds=proc['wall_seconds'],registered_cap_seconds=2400,
            peak_observed_GPU_MiB=proc['peak_observed_GPU_MiB'],peak_host_RSS_bytes=proc['peak_child_RSS_bytes']),
        new_target_fits=0,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    create(ROOT/'experiments/results/source_ce_kl_interpretation_20261024.json',interpretation)
    print(json.dumps(dict(status=interpretation['status'],validation_pair_counts=pooled['validation']['pairs'],
        native_and_CElabels_wrong_teacher_correct=pooled['validation']['cells']['B0_L0_T1']),ensure_ascii=False))

if __name__=='__main__':main()
