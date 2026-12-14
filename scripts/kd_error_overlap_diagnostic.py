"""Cache-only, explicitly retrospective teacher-error and task-overlap diagnostic."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha, timer

CONFIG = ROOT/'experiments/configs/kd_error_overlap_diagnostic.json'
GROUPS = ['J_correct_T_correct','J_correct_T_wrong','J_wrong_T_correct','J_wrong_T_wrong']


def jsonl(p):
    return [json.loads(s) for s in p.read_text().splitlines()]


def partitions(pred):
    y = np.repeat(np.arange(5),15)
    j,t = pred['joint']==y,pred['teacher']==y
    return [j&t,j&~t,~j&t,~j&~t]


def summarize_task(t, scores, bins):
    y = np.repeat(np.arange(5),15)
    pred = {c:x.argmax(1) for c,x in scores.items()}
    masks = partitions(pred)
    def counts(mask,c):
        good = pred[c]==y
        jc = pred['joint']==y
        tw = pred['teacher']!=y
        return dict(correct=int(np.count_nonzero(mask&good)),
                    rescued=int(np.count_nonzero(mask&good&~jc)),
                    broken=int(np.count_nonzero(mask&~good&jc)),
                    teacher_wrong_prediction=int(np.count_nonzero(mask&tw&(pred[c]==pred['teacher']))),
                    switch_to_teacher_wrong=int(np.count_nonzero(mask&tw&(pred[c]==pred['teacher'])&(pred[c]!=pred['joint']))))
    groups = {g:dict(opportunities=int(mask.sum()),methods={c:counts(mask,c) for c in pred}) for g,mask in zip(GROUPS,masks)}
    strata=[]
    for b in range(4):
        for index in [0,1]:
            mask=masks[index]&(bins==b)
            strata.append(dict(bin=b,group=GROUPS[index],opportunities=int(mask.sum()),methods={c:counts(mask,c) for c in pred}))
    return dict(task_id=t['task_id'],dataset=t['dataset'],episode_id=t['episode_id'],groups=groups,strata=strata,
                correct={c:int(np.count_nonzero(p==y)) for c,p in pred.items()})


def smoke():
    truth=np.repeat(np.arange(5),15)
    jp=truth.copy();tp=truth.copy()
    jp[2:4]=(jp[2:4]+1)%5;tp[[1,3]]=(tp[[1,3]]+2)%5
    scores={c:np.eye(5)[p] for c,p in [('joint',jp),('teacher',tp)]}
    r=summarize_task(dict(task_id='toy',dataset='toy',episode_id=0),scores,np.arange(75)%4)
    assert [r['groups'][g]['opportunities'] for g in GROUPS]==[72,1,1,1]
    assert sum(r['groups'][g]['methods']['teacher']['correct']-r['groups'][g]['methods']['joint']['correct'] for g in GROUPS)==0
    assert r['groups']['J_correct_T_wrong']['methods']['teacher']['switch_to_teacher_wrong']==1
    assert r['groups']['J_wrong_T_correct']['methods']['teacher']['rescued']==1
    assert sum(s['opportunities'] for s in r['strata'])==73
    return dict(status='passed',four_way_partition=True,net_additivity=True,exact_teacher_switch=True,zero_counts_retained=True)


def verify(run,m):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/'source'/p)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifacts'].items():assert sha(run/p)==h


def statistics(records,cfg):
    ds=cfg['datasets'];cs=cfg['conditions']
    draw=np.random.default_rng(cfg['statistics']['seed']).integers(18,size=(8000,4,18))
    def array(c,g,field):
        return np.array([[r['groups'][g]['methods'][c][field] for r in records if r['dataset']==d] for d in ds])
    specs=[dict(name='net__'+c+'__'+g,left=c,right='joint',group=g,field='correct') for c in cs for g in GROUPS]
    specs += [dict(name='teacher_error_switch__'+a+'__minus__'+b,left=a,right=b,group=GROUPS[1],field='switch_to_teacher_wrong') for a,b in cfg['statistics']['focus_contrasts']]
    result={}
    for sp in specs:
        v=array(sp['left'],sp['group'],sp['field'])-array(sp['right'],sp['group'],sp['field'])
        boot=np.stack([v[j][draw[:,j]].mean(1) for j in range(4)]).mean(0)*100/75
        result[sp['name']]=dict(**sp,mean_pp=float(v.mean()*100/75),CI95_pp=np.quantile(boot,[.025,.975]).tolist(),
                               by_dataset_pp={d:float(v[j].mean()*100/75) for j,d in enumerate(ds)})
    return result


def totals(records,cfg):
    result={};standard={}
    for d in cfg['datasets']:
        rr=[r for r in records if r['dataset']==d]
        result[d]={}
        for g in GROUPS:
            n=sum(r['groups'][g]['opportunities'] for r in rr)
            result[d][g]=dict(opportunities=n,methods={})
            for c in cfg['conditions']:
                nums={k:sum(r['groups'][g]['methods'][c][k] for r in rr) for k in rr[0]['groups'][g]['methods'][c]}
                result[d][g]['methods'][c]=dict(**nums,conditional_error_percent=(100*(n-nums['correct'])/n if n else None))
        cells={(b,g):[s for r in rr for s in r['strata'] if s['bin']==b and s['group']==g] for b in range(4) for g in GROUPS[:2]}
        n={(b,g):sum(s['opportunities'] for s in cell) for (b,g),cell in cells.items()}
        valid=[b for b in range(4) if all(n[b,g]>=5 for g in GROUPS[:2])]
        standard[d]=dict(eligible_bins=valid,counts=[dict(bin=b,both_correct=n[b,GROUPS[0]],joint_correct_teacher_wrong=n[b,GROUPS[1]]) for b in range(4)],
                         eligible_joint_correct_assignments=sum(n[b,g] for b in valid for g in GROUPS[:2]),
                         total_joint_correct_assignments=sum(n.values()),contrasts={})
        for left,right in cfg['statistics']['focus_contrasts']:
            vv=[]
            for b in valid:
                rates={g:sum(s['methods'][left]['broken']-s['methods'][right]['broken'] for s in cells[b,g])/n[b,g] for g in GROUPS[:2]}
                vv.append(rates[GROUPS[1]]-rates[GROUPS[0]])
            standard[d]['contrasts'][left+'__minus__'+right]=100*float(np.mean(vv)) if vv else None
    return result,standard


def analyze():
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_analysis_max_seconds'])
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='2' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'])
    synthetic=smoke()
    kd,raw,teacher=[ROOT/cfg[k] for k in ['KD_run','RAW_run','teacher_run']]
    parents=[]
    for p in [kd,raw,teacher]:
        m=read(p/'metadata.json');assert m['status']=='completed_audited' and read(p/'audit.json')['status']=='passed'
        if 'audit_sha256' in m:assert sha(p/'audit.json')==m['audit_sha256']
        parents.extend(p/n for n in ['metadata.json','audit.json','summary.json','tasks.json'])
    tasks=read(raw/'tasks.json');assert tasks==read(kd/'tasks.json') and len(tasks)==72
    tt={t['task_id']:t for t in read(teacher/'tasks.json')}
    ts={r['task_id']:r for r in read(teacher/'summary.json')['episodes']}
    fr={r['task_id']:r for r in read(teacher/'feature_records.json')}
    parents.append(teacher/'feature_records.json')
    kr={(r['task_id'],r['condition']):r for r in jsonl(kd/'full_conditions.jsonl')}
    rw={(r['task_id'],r['condition']):r for r in jsonl(raw/'full_conditions.jsonl')}
    parents.extend([kd/'full_conditions.jsonl',raw/'full_conditions.jsonl',kd/'teacher_targets.npz',raw/'teacher_targets.npz'])
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_kd_error_overlap')
    run.mkdir();(run/'outputs').mkdir()
    sources=['scripts/kd_error_overlap_diagnostic.py','scripts/audit_kd_error_overlap.py','scripts/run_kd_readout_replication.py',str(CONFIG.relative_to(ROOT)),'docs/literature/kd_error_overlap_20261020.json','docs/EXPERIMENT_RULES.md']
    for path in sources:
        dest=run/'source'/path;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/path,dest)
    write(run/'tasks.json',tasks);write(run/'smoke.json',synthetic)
    meta=dict(status='registered',config=cfg,git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,source_hashes={p:sha(ROOT/p) for p in sources},
              GPU_seconds=0,new_neural_fits=0,new_encoder_forwards=0,query_label_tuning=False,
              original_provenance=read(raw/'metadata.json')['source_provenance'],teacher_model_revision=read(raw/'metadata.json')['teacher_model_revision'])
    write(run/'metadata.json',meta)
    bank={};records=[]
    for t in tasks:
        tid=t['task_id'];assert t['assignments']==tt[tid]['assignments'] and t['image_keys']==tt[tid]['image_keys']
        p=teacher/'scores'/(tid+'.npz');assert sha(p)==ts[tid]['score_sha256'];parents.append(p)
        with np.load(p) as z:sc={c:z[k].copy() for c,k in [('joint','native'),('teacher','V_ridge'),('fusion','J_V_ridge')]}
        for c in ['joint','teacher','fusion']:
            key={'joint':'native','teacher':'V_ridge','fusion':'J_V_ridge'}[c]
            np.testing.assert_array_equal(sc[c].argmax(1),ts[tid]['predictions'][key])
        for c,oldname in cfg['archived_KD_conditions'].items():
            row=kr[tid,oldname];p=kd/row['output'];assert sha(p)==row['output_sha256'];parents.append(p)
            with np.load(p) as z:sc[c]=z['logits'][25:].copy()
        for c in ['RAW_full','RAW_flat']:
            row=rw[tid,c];p=raw/row['output'];assert sha(p)==row['output_sha256'];parents.append(p)
            with np.load(p) as z:sc[c]=z['logits'][25:].copy()
        for c,v in sc.items():assert v.shape==(75,5) and np.isfinite(v).all()
        p=Path(t['cached']['output']);assert sha(p)==t['cached']['output_sha256'];parents.append(p)
        with np.load(p) as z:np.testing.assert_array_equal(sc['joint'],z['native_logits'][25:])
        feature=teacher/'features'/(tid+'.npz');assert sha(feature)==fr[tid]['sha256'];parents.append(feature)
        bank[tid]=sc
    cuts={}
    for d in cfg['datasets']:
        margins=[]
        for t in tasks:
            if t['dataset']==d:
                s=np.sort(bank[t['task_id']]['joint'].astype(float),axis=1);margins.extend(s[:,-1]-s[:,-2])
        cuts[d]=np.quantile(margins,[.25,.5,.75]).tolist()
    outputs=[]
    for t in tasks:
        tid=t['task_id'];sc=bank[tid];z=np.sort(sc['joint'].astype(float),axis=1)
        bins=np.searchsorted(cuts[t['dataset']],z[:,-1]-z[:,-2],side='right')
        records.append(summarize_task(t,sc,bins))
        p=run/'outputs'/(tid+'.npz');np.savez_compressed(p,**sc,bins=bins)
        outputs.append(dict(task_id=tid,path=str(p.relative_to(run)),sha256=sha(p)))
    write(run/'records.json',records);write(run/'outputs.json',outputs);write(run/'margin_cuts.json',cuts)
    group_totals,stratified=totals(records,cfg)
    result=dict(status='completed_pending_audit',run=str(run.relative_to(ROOT)),config=cfg,statistics=statistics(records,cfg),
                group_totals=group_totals,margin_standardized=stratified,episodes=records,
                accuracy={c:sum(r['correct'][c] for r in records)*100/5400 for c in cfg['conditions']})
    write(run/'summary.json',result)
    for n,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/n).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    meta.update(status='completed_pending_audit',parent_hashes={str(p):sha(p) for p in parents},
                artifacts={p:sha(run/p) for p in ['tasks.json','smoke.json','records.json','outputs.json','margin_cuts.json']},
                CPU_analysis_seconds=time.monotonic()-start)
    write(run/'metadata.json',meta);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(run=str(run),status=meta['status'],tasks=72,GPU_seconds=0,CPU_seconds=meta['CPU_analysis_seconds'])),flush=True)


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args();analyze()
