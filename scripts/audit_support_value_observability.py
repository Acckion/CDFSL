"""Independent outcome replay and labelled posthoc scope checks; no learned rule."""
import argparse
from datetime import datetime, timezone
from itertools import permutations
from pathlib import Path
import sys
import time

import numpy as np

from run_kd_readout_replication import ROOT, read, write, sha, timer


def softmax(x):
    p=np.exp(x-x.max(-1,keepdims=True));return p/p.sum(-1,keepdims=True)


def norm(x):
    v=x-x.mean(-1,keepdims=True);return v/np.linalg.norm(v,axis=-1,keepdims=True)


def empirical_auc(h,b):
    h=np.asarray(h);b=np.asarray(b)
    return float(((h[:,None]>b[None])+.5*(h[:,None]==b[None])).sum()),len(h)*len(b)


def main(run):
    start=time.monotonic();timer(30)
    summary=read(run/'summary.json');reg=read(run/'registration.json');cfg=reg['config']
    write(run/'audit_registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),source_sha256=sha(Path(__file__)),
        parent_summary_sha256=sha(run/'summary.json'),command=[sys.executable,*sys.argv],
        scope='Independent endpoint/outcome replay plus POSTHOC classwise-skill controls,role-ranking uncertainty and receiver-set accounting;not a new model or original confirmatory analysis.',
        budget=dict(CPU_wall_seconds=30,independent_SVDs=20,GPU_seconds=0,new_neural_fits=0,new_risk_fits=0)))
    with np.load(run/'profiles_and_scores.npz',allow_pickle=False) as z:bank={k:z[k] for k in z.files}
    tasks={t['task_id']:t for t in read(ROOT/cfg['feature_run']/'tasks.json')}
    profiles=read(run/'support_profiles.json');groups=read(run/'query_event_accounting.json')
    assert read(run/'profiles_frozen_before_query_outcomes.json')['scores_sha256']==sha(run/'profiles_and_scores.npz')
    assert read(run/'profiles_frozen_before_query_outcomes.json')['profiles_sha256']==sha(run/'support_profiles.json')
    # Independent primal SVD reconstruction of five real teacher heads in each domain.
    seen=set();maxerr=0.
    for tid,t in tasks.items():
        if t['dataset'] in seen:continue
        seen.add(t['dataset'])
        with np.load(ROOT/cfg['feature_run']/'features'/(tid+'.npz'),allow_pickle=False) as z:x=np.asarray(z['V'],float)
        x=x/np.linalg.norm(x,axis=1,keepdims=True)
        for fold in range(5):
            ids=np.flatnonzero(np.arange(25)%5!=fold);mu=x[ids].mean(0);h=x[ids]-mu
            u,s,vh=np.linalg.svd(h,full_matrices=False);scale=np.mean(np.sum(h*h,axis=1))
            beta=4*(vh.T*(s/(s*s+.8*scale)))@u.T@(np.eye(5)[ids//5]-.2)
            actual=(x-mu)@beta+.8;expected=bank[tid+'__teacher_logits'][fold]
            maxerr=max(maxerr,float(np.max(np.abs(actual-expected))))
    assert maxerr<1e-10
    bykey={(r['cohort'],r['task_id']):r for r in summary['episodes']}
    replays=0;receiver_rows={c:[] for c in groups};controls={c:[] for c in groups};ranking_boot={}
    for co,gg in groups.items():
        for g in gg:
            tid=g['task_id'];events=g['events'];r=bykey[co,tid]
            # All comparisons use exactly the recorded query rows.
            if co=='expanded_development':ids=np.arange(25,100)
            else:
                pr=read(cfg['predictive_result']);oc=read(Path(pr['run'])/'registration.json')['config'];rr=read(oc['parent_result']);rc=read(Path(rr['run'])/'registration.json')['config'];ids=np.asarray(read(Path(rc['source_run'])/'splits.json')[tid]['E'])
            y=np.repeat(np.arange(5),15)[ids-25]
            q=bank[tid+'__teacher_logits'];b=bank[tid+'__frozen_fold_logits'];full=bank[tid+'__frozen_full_logits'];native=bank[tid+'__native_logits'];tp=softmax(q).mean(0)
            paths={
                'matched_heads':(b.argmax(-1),(norm(b)+norm(q)).argmax(-1)),
                'fixedbase_heads':(np.broadcast_to(full.argmax(-1),(5,100)),(norm(full)[None]+norm(q)).argmax(-1)),
                'frozen_ensemble':(full.argmax(-1),(norm(full)+norm(np.log(tp))).argmax(-1)),
                'joint_native':(native.argmax(-1),(norm(native)+norm(np.log(tp))).argmax(-1))}
            for name,(aa,bb) in paths.items():
                a=aa[...,ids];c=bb[...,ids];truth=np.broadcast_to(y,a.shape);m=r['paths'][name]
                assert int((a==truth).sum())==m['base_correct'] and int((c==truth).sum())==m['fusion_correct']
                assert int(((a!=truth)&(c==truth)).sum())==m['rescues']
                assert int(((a==truth)&(c!=truth)).sum())==m['breaks'];replays+=1
            af,bf=[z[ids] for z in paths['frozen_ensemble']];aj,bj=[z[ids] for z in paths['joint_native']]
            fr=(af!=y)&(bf==y);jr=(aj!=y)&(bj==y);other=(aj!=bj)&(aj!=y)&(bj!=y);top=tp[ids].argmax(1)
            receiver_rows[co].append(dict(task_id=tid,dataset=g['dataset'],frozen_rescues=int(fr.sum()),
                frozen_rescues_already_joint_correct=int((fr&(aj==y)).sum()),
                shared_rescues=int((fr&jr).sum()),frozen_rescues_remaining_joint_error_not_rescued=int((fr&(aj!=y)&~jr).sum()),
                joint_new_rescues=int((jr&~fr).sum()),joint_rescues=int(jr.sum()),
                joint_changes_both_wrong=int(other.sum()),teacher_top_correct_outside_AB=int((other&(top==y)).sum()),
                oracle_A_or_B=int(((aj==y)|(bj==y)).sum()),oracle_A_or_B_or_teacher_top=int(((aj==y)|(bj==y)|(top==y)).sum())))
            # Classwise top1 competence is a direct prior-art attribution control.
            skill=np.asarray(profiles[tid]['profiles']['teacher_class_accuracy']);counts=5*skill
            h=[e for e in events if e['value']==1];bad=[e for e in events if e['value']==-1]
            scores={
                'support_logLR':lambda e:e['support_logLR'],
                'teacher_margin':lambda e:e['teacher_margin'],
                'class_skill_difference':lambda e:skill[e['B']]-skill[e['A']],
                'class_skill_logodds':lambda e:np.log((counts[e['B']]+.5)/(5-counts[e['A']]+.5))}
            row=dict(task_id=tid,dataset=g['dataset'],helpful=len(h),harmful=len(bad),pairs=len(h)*len(bad),wins={})
            for name,fn in scores.items():row['wins'][name]=empirical_auc([fn(e) for e in h],[fn(e) for e in bad])[0]
            controls[co].append(row)
        # Within-task pairwise rankings,task bootstrap stratified by domain;descriptive reuse only.
        rows=controls[co];rng=np.random.default_rng(20261023);domains=cfg['datasets'];boot={name:np.zeros(4000) for name in rows[0]['wins']};den=np.zeros(4000)
        for d in domains:
            rr=[z for z in rows if z['dataset']==d];ix=rng.integers(0,len(rr),(4000,len(rr)))
            ds=np.array([z['pairs'] for z in rr]);den+=ds[ix].sum(1)
            for name in boot:boot[name]+=np.array([z['wins'][name] for z in rr])[ix].sum(1)
        valid=den>0
        ranking_boot[co]={'undefined_draws':int((~valid).sum()),'point':{},'CI95':{},'paired_difference_CI95':{}}
        for name,v in boot.items():
            ranking_boot[co]['point'][name]=sum(z['wins'][name] for z in rows)/sum(z['pairs'] for z in rows)
            ranking_boot[co]['CI95'][name]=np.quantile(v[valid]/den[valid],[.025,.975]).tolist()
        for name in ['teacher_margin','class_skill_difference','class_skill_logodds']:
            v=(boot['support_logLR'][valid]-boot[name][valid])/den[valid]
            ranking_boot[co]['paired_difference_CI95']['support_logLR_minus_'+name]=np.quantile(v,[.025,.975]).tolist()
    # Reconcile earlier rescue-probability interpretation with the three possible outcomes.
    old=read(cfg['value_result']);vold=read(Path(old['run'])/'summary.json');fit=vold['fit_records']['reference_conditional']
    h=fit[1]['positive'];wrong=fit[0]['positive'];n=fit[0]['n'];b=n-wrong
    def decomp(h,b,o):
        d=h+b+o;return dict(changes=d,rescues=h,breaks=b,outside_pair=o,pair_coverage=(h+b)/d,
            within_pair_B=h/(h+b),conditional_gain=(h-b)/d,task_A_or_B_accuracy_ceiling_gain=h)
    decomps={'source_train':decomp(h,b,wrong-h)}
    for name in ['source_validation','frozen_ridge','joint_native']:
        z=vold['aggregate'][name]['point_fusion'];decomps[name]=decomp(z['rescues'],z['breaks'],z['accepted']-z['rescues']-z['breaks'])
    assert all(sha(p)==v for p,v in read(run/'final_input_hashes.json').items())
    output=dict(status='passed',summary_sha256=sha(run/'summary.json'),independent_SVDs=20,independent_teacher_score_max_error=maxerr,
        outcome_paths_replayed=replays,role_control_scope='Posthoc attribution to classwise competence,not a new gate or sourcefit.',
        role_attribution=ranking_boot,role_attribution_episodes=controls,receiver_accounting=receiver_rows,
        correction_probability_scope=decomps,resources=dict(CPU_wall_seconds=time.monotonic()-start,GPU_seconds=0,new_neural_fits=0,new_risk_fits=0),
        limitations='Both cohorts are known development data. Classwise controls andintervals are posthoc. PairwiseAUROC excludesoutside-pair zeros;receivercohortschange togetherwithdecisions,not a unique adaptationcause.')
    write(run/'audit.json',output);print({c:z['point'] for c,z in ranking_boot.items()});print('auditpassed',run)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);main(Path(parser.parse_args().run))
