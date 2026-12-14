"""Actual source-LoRA scope check; fixed cached features and task pairs only."""
from datetime import datetime,timezone
import json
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
    cp=ROOT/'experiments/configs/source_lora_support_scope.json';cfg=read(cp)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('registered120secondCPUcap')))
    signal.setitimer(signal.ITIMER_REAL,120-(time.monotonic()-STARTED))
    source=ROOT/cfg['source_run'];paired=ROOT/cfg['matched_support_run'];previous=ROOT/cfg['prior_resampling_run']
    assert read(source/'completed_research_unit_receipt.json')['status']=='completed_and_curated'
    assert read(paired/'curation.json')['status']==read(previous/'curation.json')['status']=='independently_curated'
    origin=Path(read(source/'registration.json')['baseline_features'])
    assert read(origin.parent/'source_images.json')==read(source/'source_images.json')
    names=cfg['protocol']['methods']
    files=[cp,Path(__file__).resolve(),ROOT/'scripts/source_function_context_transfer.py',ROOT/'scripts/source_shared_role_feature_control.py',
       ROOT/'docs/EXPERIMENT_RULES.md',ROOT/cfg['literature_reused'],source/'registration.json',source/'environment.json',source/'source_images.json',
       source/'source_schedule.npz',source/'seen_comparison_scores.npz',origin,origin.parent/'source_images.json',
       paired/'matched_assignments.npz',paired/'frozen_arrays.npz',paired/'curation.json',previous/'result.json',previous/'curation.json']
    for n in names[1:]:
        path=source/f'source_{n}_features.npz';record=read(source/f'source_{n}_record.json')
        assert sha(path)==record['output_hashes'][path.name]
        assert record['steps']==512 and record['trainable_names'] and len(record['trainable_names'])==72
        assert record['student_raw_gain']==8 and not record['output_row_L2_normalization']
        files.extend([path,source/f'source_{n}_record.json'])
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_lora_support_scope');run.mkdir()
    for path in [cp,Path(__file__).resolve()]:shutil.copy2(path,run/path.name)
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    save(run/'registration.json',dict(status='registered_before_actualLoRA_support_outputs',UTC=datetime.now(timezone.utc).isoformat(),
       config=cfg,pid=os.getpid(),input_and_code_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},
       git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),command=[sys.executable,*sys.argv],
       python=sys.version,numpy=np.__version__,environment_inherited=str(source/'environment.json'),GPU_seconds=0,new_fits=0))
    print(json.dumps(dict(stage='registered',run=str(run.relative_to(ROOT)),pid=os.getpid())),flush=True)
    with np.load(paired/'matched_assignments.npz') as z:old=z['original'].copy();new=z['replaced'].copy()
    with np.load(source/'source_schedule.npz') as z:np.testing.assert_array_equal(z['indices'],old)
    assert len({tuple(x) for x in old.tolist()})==512
    np.testing.assert_array_equal(old[:,25:],new[:,25:]);np.testing.assert_array_equal(old//32,new//32)
    with np.load(origin) as z:banks={'original':np.asarray(z['train_X'],dtype=np.float64)}
    for n in names[1:]:
        with np.load(source/f'source_{n}_features.npz') as z:banks[n]=np.asarray(z['train'],dtype=np.float64)
    arrays={};maxerr=0.;svds=0
    with np.load(source/'seen_comparison_scores.npz') as archive:
        for frame,ids in [('original_support',old),('replaced_support',new)]:
            for n,bank in banks.items():
                sc=np.array([core.head(bank,row) for row in ids]);arrays[frame+'__'+n]=sc.reshape(-1,5)
                for i in range(0,512,64):
                    err=float(np.abs(core.head(bank,ids[i],True)-sc[i]).max());assert err<1e-12
                    maxerr=max(maxerr,err);svds+=1
                if frame=='original_support':np.testing.assert_allclose(sc,archive['baseline' if n=='original' else n],atol=1e-12,rtol=0)
    np.savez_compressed(run/'scores.npz',**arrays)
    save(run/'scores_frozen_before_summaries.json',dict(UTC=datetime.now(timezone.utc).isoformat(),sha256=sha(run/'scores.npz')))
    with np.load(paired/'frozen_arrays.npz') as z:targets={f:{key:z[p+'__'+key].copy() for key in ['q','m']} for f,p in [('original_support','original'),('replaced_support','replaced')]}
    truth=np.tile(np.arange(5).repeat(5),512);wrong=targets['original_support']['q'].argmax(1)!=truth;assert wrong.sum()==382
    summary={};values={};episodes={}
    for frame in targets:
        _,dynamic_wrong,v=core.measure({n:arrays[frame+'__'+n] for n in names},targets[frame]['q'],targets[frame]['m'])
        values[frame]=v;summary[frame]={n:dict(**x['summary'],conditional_KL_fixed382=float(x['conditional'][wrong].mean())) for n,x in v.items()}
        for n,x in v.items():episodes[frame+'__'+n]=dict(correct=x['correct'].reshape(512,25).sum(1).tolist(),mean_full_effective_KL=x['full'].reshape(512,25).mean(1).tolist(),original_error_KL_sum=(x['conditional']*wrong).reshape(512,25).sum(1).tolist())
    CE='raw_ce_labels';R='raw_ce_kd_real';RS='raw_ce_kd_shuffle';P='raw_ce_kd_probability_shift';PS=P+'_shuffle';K='raw_ce_kd_relation_preserving_repair';KS=K+'_shuffle'
    contrasts={'CE_vs_original':(CE,'original'),'R_vs_CE':(R,CE),'PS_vs_CE':(P,CE),'Keep_vs_CE':(K,CE),
       'R_vs_own_shuffle':(R,RS),'PS_vs_own_shuffle':(P,PS),'Keep_vs_own_shuffle':(K,KS),
       'R_vs_original':(R,'original'),'PS_vs_original':(P,'original'),'Keep_vs_original':(K,'original')}
    gains={f:{label:values[f][ref]['conditional']-values[f][method]['conditional'] for label,(method,ref) in contrasts.items()} for f in targets}
    query=old[:,25:].reshape(-1);den=np.bincount(query,weights=wrong,minlength=2048)
    rng=np.random.default_rng(20261114);bd=np.zeros(4000)
    weights={f:{c:np.bincount(query,weights=g*wrong,minlength=2048) for c,g in gg.items()} for f,gg in gains.items()}
    boots={f:{c:np.zeros(4000) for c in contrasts} for f in targets}
    for cl in range(64):
        draw=rng.integers(0,32,(4000,32))+32*cl;bd+=den[draw].sum(1)
        for f in targets:
            for c in contrasts:boots[f][c]+=weights[f][c][draw].sum(1)
    assert np.all(bd>0);paired_stats={}
    for c in contrasts:
        oldgain=float(gains['original_support'][c][wrong].mean());newgain=float(gains['replaced_support'][c][wrong].mean())
        effect=(boots['replaced_support'][c]-boots['original_support'][c])/bd;ci=np.quantile(effect,[.025,.975]).tolist()
        paired_stats[c]=dict(original_gain=oldgain,replaced_gain=newgain,replacement_minus_original=newgain-oldgain,conditional_query_image_CI95=ci,
           original_gain_CI95=np.quantile(boots['original_support'][c]/bd,[.025,.975]).tolist(),
           replaced_gain_CI95=np.quantile(boots['replaced_support'][c]/bd,[.025,.975]).tolist(),
           retained_fraction=newgain/oldgain if oldgain>.05 else None)
    primary=paired_stats['Keep_vs_CE'];lo,hi=primary['conditional_query_image_CI95'];margin=.05
    decision='material_support_loss' if hi<-margin else ('specified_loss_excluded_conditionally' if lo>-margin else 'inconclusive')
    save(run/'per_episode.json',episodes);save(run/'contrast_definitions.json',{k:list(v) for k,v in contrasts.items()})
    elapsed=time.monotonic()-STARTED;assert elapsed<120
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;assert rss<3*1024**3
    result=dict(status='completed_actual_sourceLoRA_support_scope',UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),
       summary=summary,paired_conditional_fidelity=paired_stats,primary_interpretation=decision,
       verification=dict(all4096original_scores_replayed=True,all512classes_and12800queries_fixed=True,actual_LoRA_unique_episodes512=True,
                         independent_SVD_heads=svds,max_SVD_score_error=maxerr,all_raw_gain8=True),
       resources=dict(CPU_wall_seconds=elapsed,CPU_cap_seconds=120,peak_RSS_bytes=rss,GPU_seconds=0,new_fits=0,new_visual_forwards=0,new_target_fits=0),
       limitations=['Source train/development images/classes only,one source seed and frozen models;conditional image intervals do not include context/model-seed uncertainty.',
         'Original source visual representation is read under common rawgain8;older baseline normalizedgain4fidelity summaries are not substituted.',
         'Actual source visualLoRA stage does not establish four-domain target jointCoOp+LoRA behavior.',
         'Relation fidelity,preservation relative toCE,and classification utility are distinct;no novel teacher method or automatic training expansion.'],
       new_method_claim=False,major_progress_claim=False,independent_confirmation=False,goal_complete=False)
    save(run/'result.json',result)
    print(json.dumps(dict(status=result['status'],run=result['run'],primary=primary,primary_interpretation=decision,
        summaries=summary,resources=result['resources'])),flush=True)


if __name__=='__main__':main()
