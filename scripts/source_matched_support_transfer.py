"""Frozen same-class/same-query support replacement counterfactual."""
from datetime import datetime,timezone
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
STARTED=time.monotonic()
import numpy as np
import source_function_context_transfer as core

ROOT=Path(__file__).resolve().parents[1]
read,save,sha=core.read,core.save,core.sha


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    cp=ROOT/'experiments/configs/source_matched_support_transfer.json';cfg=read(cp);p=cfg['protocol']
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('registered180secondCPUcap')))
    signal.setitimer(signal.ITIMER_REAL,180-(time.monotonic()-STARTED))
    fr=ROOT/cfg['function_run'];base=ROOT/cfg['feature_run'];tr=ROOT/cfg['teacher_run'];previous=ROOT/cfg['context_diagnostic']
    assert read(previous/'curation.json')['status']=='independently_curated'
    assert read(tr/'source_images.json')==read(base/'source_images.json')
    files=[cp,Path(__file__).resolve(),ROOT/'scripts/source_function_context_transfer.py',ROOT/'scripts/source_shared_role_feature_control.py',
       ROOT/cfg['literature_scope'],ROOT/'docs/EXPERIMENT_RULES.md',previous/'result.json',previous/'curation.json',
       fr/'all_endpoints_frozen_before_validation.json',base/'source_schedule.npz',base/'environment.json',base/'source_images.json',
       base/'source_raw_ce_kd_relation_preserving_repair_features.npz',tr/'source_qwen_features.npz',tr/'metadata.json',ROOT/cfg['target_file']]
    files += [fr/f'endpoint_{a}.npz' for a in ['keep','shuffle','CE']]
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_matched_support_transfer');run.mkdir()
    for f in [cp,Path(__file__).resolve()]:shutil.copy2(f,run/f.name)
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    save(run/'registration.json',dict(status='registered_before_support_replacement_outputs',UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg,pid=os.getpid(),input_and_code_sha256={str(f.relative_to(ROOT)):sha(f) for f in files},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),command=[sys.executable,*sys.argv],
        python=sys.version,numpy=np.__version__,GPU_seconds=0,new_fits=0))
    print(dict(stage='registered',run=str(run.relative_to(ROOT)),pid=os.getpid()),flush=True)
    with np.load(base/'source_schedule.npz') as z:old=z['indices'].copy();classes=z['classes'].copy()
    rng=np.random.default_rng(p['support_replacement_seed']);new=old.copy()
    for i,(row,cls) in enumerate(zip(old,classes)):
        for j,c in enumerate(cls):
            used=np.r_[row[5*j:5*(j+1)],row[25+5*j:25+5*(j+1)]]
            pool=np.setdiff1d(np.arange(32*c,32*(c+1)),used);assert len(pool)==22
            new[i,5*j:5*(j+1)]=rng.choice(pool,5,replace=False)
        assert len(set(new[i].tolist()))==50 and not set(new[i,:25].tolist())&set(row.tolist())
        np.testing.assert_array_equal(new[i]//32,row//32)
    np.testing.assert_array_equal(new[:,25:],old[:,25:])
    np.savez_compressed(run/'matched_assignments.npz',original=old,replaced=new,classes=classes)
    save(run/'assignments_frozen_before_outputs.json',dict(sha256=sha(run/'matched_assignments.npz'),same_classes_and_all12800query_images=True))
    with np.load(base/'source_raw_ce_kd_relation_preserving_repair_features.npz') as z:X=np.asarray(z['train'],dtype=np.float64)
    with np.load(tr/'source_qwen_features.npz') as z:T=np.asarray(z['train_V'],dtype=np.float64)
    matrices={'identity':np.eye(512)}
    for a in ['keep','shuffle','CE']:
        with np.load(fr/f'endpoint_{a}.npz') as z:matrices[a]=z['W'].copy()
    banks={a:core.normalize(core.normalize(X)@W) for a,W in matrices.items()};arrays={};maxerror=0.;svds=0
    with np.load(ROOT/cfg['target_file']) as z:original_q=z['original'].reshape(-1,5).copy()
    for condition,ids in [('original',old),('replaced',new)]:
        q=[];m=[];scores={a:[] for a in banks}
        for i,row in enumerate(ids):
            ts=core.head(T,row);qq,mm=core.teacher_target(ts);q.append(qq);m.append(mm)
            for a,bank in banks.items():scores[a].append(core.head(bank,row))
            if i<8:
                for bank,score in [(T,ts)]+[(banks[a],scores[a][-1]) for a in banks]:
                    err=float(np.abs(core.head(bank,row,True)-score).max());assert err<1e-12
                    maxerror=max(maxerror,err);svds+=1
        arrays[condition+'__q']=np.array(q).reshape(-1,5);arrays[condition+'__m']=np.array(m).reshape(-1,5)
        for a,ss in scores.items():arrays[condition+'__'+a]=np.array(ss).reshape(-1,5)
        if condition=='original':
            np.testing.assert_allclose(arrays[condition+'__q'],original_q,atol=1e-14,rtol=0)
            for a in ['keep','shuffle','CE']:
                with np.load(fr/f'endpoint_{a}.npz') as z:np.testing.assert_allclose(arrays[condition+'__'+a],z['source_score'].reshape(-1,5),atol=1e-12,rtol=0)
    np.savez_compressed(run/'frozen_arrays.npz',**arrays)
    save(run/'scores_frozen_before_summaries.json',dict(UTC=datetime.now(timezone.utc).isoformat(),sha256=sha(run/'frozen_arrays.npz')))
    values={};summaries={};primary_wrong=original_q.argmax(1)!=np.tile(np.arange(5).repeat(5),512)
    assert int(primary_wrong.sum())==382
    improvement={}
    for condition in ['original','replaced']:
        truth,wrong,v=core.measure({a:arrays[condition+'__'+a] for a in banks},arrays[condition+'__q'],arrays[condition+'__m'])
        values[condition]=v;improvement[condition]=v['identity']['conditional']-v['keep']['conditional']
        summaries[condition]=dict(teacher_errors=int(wrong.sum()),teacher_accuracy_percent=100*float((~wrong).mean()),
            methods={a:x['summary'] for a,x in v.items()},
            fixed_original_teacher_error_stratum={a:dict(conditional_KL=float(x['conditional'][primary_wrong].mean()),mean_full_effective_KL=float(x['full'][primary_wrong].mean())) for a,x in v.items()},
            KL_improvement_on_fixed_original_error_stratum=float(improvement[condition][primary_wrong].mean()),
            mean_full_KL_improvement_all_queries=float((v['identity']['full']-v['keep']['full']).mean()))
    query=old[:,25:].reshape(-1);effect=improvement['replaced']-improvement['original']
    numerator=np.bincount(query,weights=effect*primary_wrong,minlength=2048)
    denominator=np.bincount(query,weights=primary_wrong,minlength=2048)
    rng=np.random.default_rng(p['bootstrap_seed']);bn=np.zeros(4000);bd=np.zeros(4000)
    for c in range(64):
        draw=rng.integers(0,32,(4000,32))+32*c;bn+=numerator[draw].sum(1);bd+=denominator[draw].sum(1)
    assert np.all(bd>0);ci=np.quantile(bn/bd,[.025,.975]);margin=p['material_loss_margin_nats']
    interpretation='material_support_dependent_loss' if ci[1]<-margin else ('specified_material_loss_not_supported' if ci[0]>-margin else 'inconclusive_at_registered_margin')
    gain0=summaries['original']['KL_improvement_on_fixed_original_error_stratum'];gain1=summaries['replaced']['KL_improvement_on_fixed_original_error_stratum']
    assert abs(gain0-0.34183543310369846)<1e-12
    elapsed=time.monotonic()-STARTED;assert elapsed<180
    result=dict(status='completed_matched_support_transfer',UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),summaries=summaries,
       paired_effect=dict(stratum='same382original teacher-error allocations',replaced_minus_original_KL_improvement=float(effect[primary_wrong].mean()),
         conditional_query_image_CI95=ci.tolist(),material_loss_margin_nats=margin,classification=interpretation,
         fraction_of_original_KL_improvement_retained=float(gain1/gain0)),
       checks=dict(all12800query_assignments_exact=True,all512class_assignments_exact=True,all_new_support_disjoint_from_old_support_and_query=True,
         all_seen_targets_and1536student_scores_replayed=True,independent_SVD_readouts=svds,max_SVD_score_error=maxerror),
       resources=dict(CPU_wall_seconds=elapsed,CPU_cap_seconds=180,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
         GPU_seconds=0,new_fits=0,new_visual_forwards=0,new_target_fits=0),
       limits=['Support-only intervention on the finite shared-matrix source candidate, trained on32replays of512episodes; not a finding about all teacher methods or imported baseline.',
               'Teacher targets legitimately change with support; same original error stratum is retained even if replacement teacher becomes correct.',
               'Exposed training images/classes; query-image bootstrap fixes support contexts and matrices, without new-class or training-seed uncertainty.',
               'No new student training, novel method, target query exposure or four-domain accuracy gain.'],
       new_method_claim=False,independent_confirmation=False,major_progress_claim=False,goal_complete=False)
    save(run/'result.json',result);print(dict(status=result['status'],run=result['run'],paired_effect=result['paired_effect'],resources=result['resources']),flush=True)


if __name__=='__main__':main()
