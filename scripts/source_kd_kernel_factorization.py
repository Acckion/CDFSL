"""Cache-only factorization of task-conditioned geometry and support label rules."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from source_visual_relation_kd import ROOT, read, write, sha, timer
from run_observer_readout_match import processed, ridge
from source_kd_teacher_origin import cells

CONFIG = ROOT/'experiments/configs/source_kd_kernel_factorization.json'
BANKS = ['baseline_frozen','real_frozen','shuffle_frozen','baseline_joint','real_joint','shuffle_joint']
GRID = ['00','10','01','11']
LABEL = np.eye(5)[np.repeat(np.arange(5),5)] - .2


def paths_and_tasks(cfg):
    run=ROOT/cfg['parent_run'];source=ROOT/cfg['source_teacher_run'];target=ROOT/cfg['target_teacher_run']
    parent=read(run/'registration.json')['config'];st=read(source/'tasks.json');tt=read(run/'tasks.json')
    sr={r['task_id']:r for r in read(source/'records.json')}
    tr={(r['task_id'],r['condition']):r for r in read(run/'target_records.json')}
    tf={r['task_id']:r for r in read(target/'feature_records.json')}
    paths=[CONFIG,Path(__file__),ROOT/'scripts/audit_source_kd_kernel_factorization.py',ROOT/'scripts/run_observer_readout_match.py',
           ROOT/'scripts/source_visual_relation_kd.py',ROOT/'scripts/source_kd_teacher_origin.py',ROOT/'docs/EXPERIMENT_RULES.md',
           ROOT/'docs/literature/source_kd_kernel_factorization_20261023.json',
           run/'registration.json',run/'teacher_origin_audit.json',run/'displacement_null_audit.json',run/'analysis_predictions.npz',
           run/'tasks.json',run/'target_records.json',run/'source_images.json',run/'source_real_features.npz',run/'source_shuffle_features.npz',
           source/'metadata.json',source/'tasks.json',source/'records.json',source/'source_qwen_features.npz',
           target/'metadata.json',target/'tasks.json',target/'feature_records.json',
           ROOT/parent['source_run']/'source_features.npz']
    assert len(st)==224 and len(tt)==80
    old={t['task_id']:t for t in read(target/'tasks.json')}
    assert read(source/'metadata.json')['expected_parameter_hash']==read(target/'metadata.json')['expected_parameter_hash']
    for task in st:
        record=sr[task['task_id']];p=source/record['path'];assert sha(p)==record['sha256'];paths.append(p)
        assert len(task['assignments']['rows'])==50 and len(set(task['assignments']['rows']))==50
    for task in tt:
        tid=task['task_id']
        for k in ['dataset','episode_id','assignments','image_keys']:assert task[k]==old[tid][k]
        p=Path(task['cached']['output']);assert sha(p)==task['cached']['output_sha256'];paths.append(p)
        for arm in ['real','shuffle']:
            record=tr[tid,arm];p=run/record['output'];assert sha(p)==record['output_sha256'];paths.append(p)
        p=target/'features'/f'{tid}.npz';assert sha(p)==tf[tid]['sha256'];paths.append(p)
        paths.append(target/'scores'/f'{tid}.npz')
    return list(dict.fromkeys(paths)),st,tt


def cases(cfg):
    run=ROOT/cfg['parent_run'];source=ROOT/cfg['source_teacher_run'];target=ROOT/cfg['target_teacher_run']
    parent=read(run/'registration.json')['config'];base={};changed={}
    with np.load(ROOT/parent['source_run']/'source_features.npz') as z:
        for sp in ['train','validation']:base[sp]=z[sp+'_X'].copy()
    with np.load(source/'source_qwen_features.npz') as z:teacher={sp:z[sp+'_V'].copy() for sp in base}
    for arm in ['real','shuffle']:
        with np.load(run/f'source_{arm}_features.npz') as z:changed[arm]={sp:z[sp].copy() for sp in base}
    for task in read(source/'tasks.json'):
        ids=task['assignments']['rows'];sp=task['split']
        with np.load(source/'outputs'/f"{task['task_id']}.npz") as z:
            archive={k:z[k][25:].copy() for k in ['CLIP_scores','Qwen_scores']}
        banks={'baseline_frozen':base[sp][ids],**{arm+'_frozen':changed[arm][sp][ids] for arm in changed}}
        yield dict(scope='source',group=sp,task=task,teacher=teacher[sp][ids],banks=banks,archive=archive,
                   B=archive['CLIP_scores'].argmax(1),F=archive['CLIP_scores'].argmax(1))
    records={(r['task_id'],r['condition']):r for r in read(run/'target_records.json')}
    with np.load(run/'analysis_predictions.npz') as z:preds={k:z[k].copy() for k in z.files}
    for task in read(run/'tasks.json'):
        tid=task['task_id']
        with np.load(task['cached']['output']) as z:banks={'baseline_frozen':z['frozen_F'].copy(),'baseline_joint':z['adapted_F'].copy()}
        for arm in ['real','shuffle']:
            with np.load(run/records[tid,arm]['output']) as z:
                banks[arm+'_frozen']=z['frozen_features'].copy();banks[arm+'_joint']=z['joint_features'].copy()
        with np.load(target/'features'/f'{tid}.npz') as z:t=z['V'].copy()
        with np.load(target/'scores'/f'{tid}.npz') as z:archive={'Qwen_scores':z['V_ridge'].copy()}
        archive.update({bank:preds[tid+'__'+bank.replace('_frozen','_frozen_visual_ridge').replace('_joint','_joint_visual_ridge')] for bank in BANKS})
        yield dict(scope='target',group=task['dataset'],task=task,teacher=t,banks=banks,archive=archive,
                   B=preds[tid+'__baseline_joint_text'],F=preds[tid+'__baseline_frozen_visual_ridge'])


def factor(student,teacher,teacher_system=None):
    s=processed(student);t=processed(teacher)
    ss=s[:25]@s[:25].T;sq=s[25:]@s[:25].T;ts=t[:25]@t[:25].T;tq=t[25:]@t[:25].T
    wt=np.linalg.solve(ts+np.eye(25),LABEL) if teacher_system is None else teacher_system
    ws=np.linalg.solve(ss+np.eye(25),LABEL)
    z={'00':tq@wt+.2,'10':sq@wt+.2,'01':tq@ws+.2,'11':sq@ws+.2}
    dq=z['10']-z['00'];ds=z['11']-z['10'];total=z['11']-z['00']
    support_resolvent=-sq@np.linalg.solve(ss+np.eye(25),(ss-ts)@wt)
    err=max(float(np.max(abs(total-dq-ds))),float(np.max(abs(ds-support_resolvent))))
    assert err<1e-10
    stat=dict(query_kernel_MSE=float(np.square(sq-tq).mean()),support_kernel_MSE=float(np.square(ss-ts).mean()),
              function_MSE=float(np.square(total).mean()),query_first_effect_MSE=float(np.square(dq).mean()),
              support_second_effect_MSE=float(np.square(ds).mean()),cross_term=float(2*np.mean(dq*ds)),
              interaction_MSE=float(np.square(z['11']-z['10']-z['01']+z['00']).mean()),
              support_rule_only_MSE=float(np.square(z['01']-z['00']).mean()),
              support_condition=float(np.linalg.cond(ss+np.eye(25))),teacher_condition=float(np.linalg.cond(ts+np.eye(25))),
              max_identity_error=err)
    assert abs(stat['function_MSE']-stat['query_first_effect_MSE']-stat['support_second_effect_MSE']-stat['cross_term'])<1e-10
    return z,stat


def summary(rows):
    out={}
    for bank in sorted({r['bank'] for r in rows}):
        rr=[r for r in rows if r['bank']==bank];n=sum(r['nquery'] for r in rr)
        out[bank]=dict(tasks=len(rr),nquery=n,
          accuracy_pp={g:100*sum(r['correct'][g] for r in rr)/n for g in GRID},
          correct={g:sum(r['correct'][g] for r in rr) for g in GRID},
          corrects_native={g:sum(r['corrects_native'][g] for r in rr) for g in GRID},
          breaks_native={g:sum(r['breaks_native'][g] for r in rr) for g in GRID},
          mean_metrics={k:float(np.mean([r['metrics'][k] for r in rr])) for k in rr[0]['metrics']},
          cohorts={k:dict(count=sum(r['cohorts'][k]['count'] for r in rr),correct={g:sum(r['cohorts'][k]['correct'][g] for r in rr) for g in GRID}) for k in rr[0]['cohorts']})
    return out


def smoke():
    rng=np.random.default_rng(20261028);s=rng.normal(size=(35,9));t=rng.normal(size=(35,13))
    z,st=factor(s,t);same,_=factor(s,s)
    for a in GRID:np.testing.assert_allclose(same[a],same['00'],atol=1e-12,rtol=0)
    np.testing.assert_allclose(z['11'],ridge(processed(s))[25:],atol=1e-12,rtol=0)
    one,_=factor(np.r_[s[:25],s[25:26]],np.r_[t[:25],t[25:26]])
    for a in GRID:np.testing.assert_allclose(one[a][0],z[a][0],atol=1e-12,rtol=0)
    return dict(status='passed',zero_change_grid_equal=True,existing_ridge_equal=True,querybatch_independent=True,identity_error=st['max_identity_error'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['register','analyze']);args=parser.parse_args()
    cfg=read(CONFIG);run=ROOT/cfg['parent_run'];regpath=run/'kernel_factorization_registration.json'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    timer(cfg['budget']['registration_seconds'] if args.stage=='register' else cfg['budget']['analysis_seconds'])
    if args.stage=='register':
        assert not regpath.exists();start=time.monotonic();paths,st,tt=paths_and_tasks(cfg)
        write(regpath,dict(status='registered_before_crossed_kernel_outputs',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
          input_hashes={str(p):sha(p) for p in paths},git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
          python=sys.version,numpy=np.__version__,command=[sys.executable,*sys.argv],source_tasks=len(st),target_tasks=len(tt),
          CPU_seconds=time.monotonic()-start,previous_goal_turn_classification='progress',new_outputs_not_yet_computed=True))
        snapshot=run/'kernel_factorization_sources';snapshot.mkdir()
        for path in [CONFIG,Path(__file__),ROOT/'scripts/audit_source_kd_kernel_factorization.py',ROOT/'docs/literature/source_kd_kernel_factorization_20261023.json']:
            shutil.copy2(path,snapshot/path.name)
        (run/'kernel_factorization_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--no-ext-diff']))
        print('Kernel factorization registered.');return
    start=time.monotonic();reg=read(regpath)
    for p,h in reg['input_hashes'].items():assert sha(p)==h,p
    write(run/'kernel_factorization_smoke.json',smoke());rows=[];scores={};maxarchive=0.;solves=0
    for case in cases(cfg):
        tid=case['task']['task_id'];truth=np.repeat(np.arange(5),5 if case['scope']=='source' else 15)
        t=processed(case['teacher']);wt=np.linalg.solve(t[:25]@t[:25].T+np.eye(25),LABEL);solves+=1
        ts=(t[25:]@t[:25].T)@wt+.2
        error=float(np.max(abs(ts-case['archive']['Qwen_scores'])));assert error<1e-9;maxarchive=max(maxarchive,error)
        for bank,s in case['banks'].items():
            z,metrics=factor(s,case['teacher'],wt);solves+=1
            if case['scope']=='source' and bank=='baseline_frozen':
                error=float(np.max(abs(z['11']-case['archive']['CLIP_scores'])));assert error<1e-9;maxarchive=max(maxarchive,error)
            if case['scope']=='target':assert np.array_equal(z['11'].argmax(1),case['archive'][bank])
            pred={g:z[g].argmax(1) for g in GRID};ok={g:pred[g]==truth for g in GRID}
            ok.update(B=case['B']==truth,F=case['F']==truth,T=ts.argmax(1)==truth)
            part=['B','F','T'] if case['scope']=='target' else ['F','T']
            cohort=cells(ok,part)
            for v in cohort.values():v['correct']={g:v['correct'][g] for g in GRID}
            row=dict(scope=case['scope'],group=case['group'],task_id=tid,bank=bank,nquery=len(truth),metrics=metrics,
                     correct={g:int(ok[g].sum()) for g in GRID},corrects_native={g:int((~ok['B']&ok[g]).sum()) for g in GRID},
                     breaks_native={g:int((ok['B']&~ok[g]).sum()) for g in GRID},cohorts=cohort)
            rows.append(row);scores[case['scope']+'__'+tid+'__'+bank]=np.stack([z[g] for g in GRID])
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20<cfg['budget']['host_RSS_GiB']
    assert solves==cfg['budget']['fixed_readout_solutions'] and len(rows)==cfg['budget']['auxiliary_identity_solves']
    target=[r for r in rows if r['scope']=='target'];contrasts={};rng=np.random.default_rng(20261028)
    draws=rng.integers(0,20,size=(4000,4,20))
    for bank in ['real_frozen','real_joint']:
        dif=np.array([[r['correct']['10']-r['correct']['11'] for r in target if r['bank']==bank and r['group']==d] for d in cfg['datasets']])
        bt=sum(dif[i][draws[:,i]].sum(1) for i in range(4))*100/6000
        contrasts[bank]=dict(mean_pp=float(dif.sum()*100/6000),CI97_5_pp=np.quantile(bt,[.0125,.9875]).tolist(),
                             by_dataset_pp={d:float(dif[i].sum()*100/1500) for i,d in enumerate(cfg['datasets'])})
    groups={}
    for scope,names in [('source',['train','validation']),('target',cfg['datasets'])]:
        groups[scope]={g:summary([r for r in rows if r['scope']==scope and r['group']==g]) for g in names}
    result=dict(status='completed_pending_independent_audit',config=cfg,rows=rows,groups=groups,
                target=summary(target),target_contrasts=contrasts,max_archive_score_error=maxarchive,fixed_readout_solutions=solves,
                auxiliary_identity_solves=len(rows),peak_host_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                command=[sys.executable,*sys.argv],CPU_seconds=time.monotonic()-start,GPU_seconds=0,new_neural_fits=0,
                registration_sha256=sha(regpath),independent_confirmation=False,new_method_claim=False,goal_complete=False)
    write(run/'kernel_factorization.json',result);np.savez_compressed(run/'kernel_factorization_scores.npz',**scores)
    print({'CPU_seconds':result['CPU_seconds'],'solves':solves,'source_validation':{k:v['accuracy_pp'] for k,v in groups['source']['validation'].items()},
           'target':{k:v['accuracy_pp'] for k,v in result['target'].items()},'contrasts':contrasts},flush=True)


if __name__=='__main__':main()
