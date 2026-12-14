"""Recover the registered branch-replay summary from its frozen predictions."""
import argparse
from datetime import datetime,timezone
import shutil
import sys
import time
import numpy as np
from decision_branch_replay import ROOT,read,write,sha,data,verify,timer,probability,counts


def main(run):
    start=time.monotonic();timer(30)
    m=read(run/'metadata.json');assert m['status']=='analysis_technical_failure'
    verify(run,m);cfg=m['config'];frozen=read(run/'predictions_frozen_before_accuracy.json')
    assert sha(run/'analysis_predictions.npz')==frozen['sha256']
    assert sha(run/'numeric_audit.json')==frozen['numeric_sha256']
    assert m['formal_outcomes_opened']
    src='scripts/analyze_decision_branch_replay.py';dst=run/'source'/src;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/src,dst)
    recovery=dict(kind='output_key_lookup_only',source=src,sha256=sha(dst),command=[sys.executable,*sys.argv],
        environment_correction='env -u LD_LIBRARY_PATH; no system library change',CPU_cap_seconds=30,
        no_new_predictions=True,no_new_fits=True,no_new_GPU=True,original_frozen_prediction_sha256=frozen['sha256'])
    write(run/'analysis_recovery_registration.json',recovery)
    arrays=data(run/'analysis_predictions.npz');source=data(ROOT/cfg['parent']/'scores.npz')
    tasks=read(run/'tasks.json');splits=read(run/'splits.json');numeric=read(run/'numeric_audit.json');rows=[]
    for task in tasks:
        tid=task['task_id'];native=arrays[tid+'__native'].argmax(1);target=arrays[tid+'__actual_teacher_fused'].argmax(1)
        student=arrays[tid+'__teacher_reference__teacher_reference__fused'].argmax(1)
        for split in ['U40','E']:
            ids=np.array(splits[tid][split]);truth=(ids-25)//15;nn=native[ids];tt=target[ids]
            lost=(tt==truth)&(student[ids]!=truth)&(nn!=truth)
            for vi in cfg['states']:
                for ti in cfg['states']+['common_ridge']:
                    prefix=tid+'__'+vi+('__ridge_' if ti=='common_ridge' else '__'+ti+'__')
                    z=arrays[prefix+'standalone'][ids];p=probability(z) if ti=='common_ridge' else z
                    pred=arrays[prefix+'fused'][ids].argmax(1);change=tt!=nn
                    rows.append(dict(task_id=tid,dataset=task['dataset'],split=split,visual=vi,text=ti,
                        standalone=counts(p.argmax(1),truth,nn),fused=counts(pred,truth,nn),
                        teacher_KL=float(np.mean(np.sum(source[tid+'__teacher'][ids]*(np.log(source[tid+'__teacher'][ids])-np.log(p)),axis=1))),
                        teacher_context_agreement=int((pred==tt).sum()),teacher_proposed_changes=int(change.sum()),teacher_change_agreement=int((change&(pred==tt)).sum()),
                        original_missing_teacher_rescues=int(lost.sum()),recovered_original_missing_rescues=int((lost&(pred==truth)).sum())))
    aggregate={}
    for split in ['U40','E']:
        aggregate[split]={}
        for vi in cfg['states']:
            aggregate[split][vi]={}
            for ti in cfg['states']+['common_ridge']:
                rr=[r for r in rows if r['split']==split and r['visual']==vi and r['text']==ti]
                out={k:{n:sum(r[k][n] for r in rr) for n in ['correct','n','rescues','breaks']} for k in ['standalone','fused']}
                for k in ['teacher_context_agreement','teacher_proposed_changes','teacher_change_agreement','original_missing_teacher_rescues','recovered_original_missing_rescues']:out[k]=sum(r[k] for r in rr)
                out['mean_teacher_KL']=float(np.mean([r['teacher_KL'] for r in rr]));aggregate[split][vi][ti]=out
    old=read(ROOT/cfg['pair_result'])
    for name in ['teacher_reference','native_rank_teacher_confidence']:
        assert aggregate['E'][name][name]['fused']==old['aggregates']['E'][name]['student']
    records=[__import__('json').loads(s) for s in (run/'full_records.jsonl').read_text().splitlines()]
    result=dict(status='completed_pending_independent_audit',date=cfg['date'],run=str(run.relative_to(ROOT)),config=cfg,aggregates=aggregate,episodes=rows,
        audit=dict(status='internal_checks_passed',all12cached_logits_bitexact=True,all12self_corner_probability_identities=12,FP64_bound_rows=3600,
            uncertified_near_tie_rows=sum(r['uncertified_near_tie_rows'] for r in numeric),CPU_GPU_winner_differences=sum(r['CPU_GPU_winner_differences'] for r in numeric),
            parameters_and_gradients_unchanged=True,old_primary_E_outcomes_exact=True),
        resources=dict(GPU_seconds=sum(x['elapsed_seconds'] for x in m['stages'].values()),CPU_recovery_seconds=time.monotonic()-start,
            failed_CPU_analysis_seconds='unmeasured;90s hard cap',new_neural_training=0,new_teacher_forwards=0,common_ridge_fits=12,
            peak_GPU_reserved_bytes=max(r.get('peak_GPU_reserved_bytes',0) for r in records)),
        technical_recovery=recovery,confirmation=False,new_method_claim=False,goal_complete=False)
    assert len(rows)==96
    write(run/'result.json',result);m['status']='completed_pending_independent_audit';m['result_sha256']=sha(run/'result.json');m['correction_source_hashes']={src:sha(dst)};write(run/'metadata.json',m)
    compact={s:{v:{t:dict(correct=r['fused']['correct'],agreement=r['teacher_change_agreement'],missing_rescues_recovered=r['recovered_original_missing_rescues'],KL=r['mean_teacher_KL']) for t,r in bank.items()} for v,bank in aggregate[s].items()} for s in ['U40','E']}
    print(__import__('json').dumps(dict(run=result['run'],metrics=compact,resources=result['resources'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=__import__('pathlib').Path);a=p.parse_args();main(a.run.resolve())
