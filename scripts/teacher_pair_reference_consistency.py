"""Cache-only check of reference unanimity on actual native/teacher comparisons."""
from datetime import datetime, timezone
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

import numpy as np

from run_kd_readout_replication import ROOT, read, write, sha, timer


TOL = 1e-10


def unit(z):
    z = np.asarray(z, np.float64)
    z = z - z.mean(-1, keepdims=True)
    length = np.linalg.norm(z, axis=-1, keepdims=True)
    assert (length > 1e-12).all()
    return z / length


def softmax(z):
    z = np.asarray(z, np.float64)
    z = np.exp(z - z.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


def hwm():
    return int(next(s.split()[1] for s in Path('/proc/self/status').read_text().splitlines()
                    if s.startswith('VmHWM:'))) * 1024


def main(parent):
    started = time.monotonic()
    timer(60)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    pm = read(parent / 'metadata.json')
    assert pm['status'] == 'completed_audited'
    tasks, splits, inputs = [read(parent / f) for f in ['tasks.json', 'splits.json', 'inputs.json']]
    assert len(tasks) == len(inputs) == 16
    rows = {r['task_id']: r for r in inputs}
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
                                      + '_teacher_pair_reference_consistency')
    run.mkdir()
    (run / 'source').mkdir()
    source = Path(__file__).resolve()
    shutil.copy2(source, run / 'source' / source.name)
    pins = {str(parent / f): sha(parent / f) for f in ['metadata.json', 'tasks.json', 'splits.json', 'inputs.json']}
    for r in inputs:
        for path, expected in [(parent / r['teacher_path'], r['teacher_sha256']),
                               (Path(r['native']['path']), r['native']['sha256'])]:
            assert sha(path) == expected
            pins[str(path)] = expected
    previous = ROOT / 'experiments/results/teacher_native_order_accounting_20261023.json'
    pins[str(previous)] = sha(previous)
    old = read(previous)
    latest_run = ROOT / read(ROOT / 'experiments/results/standardized_decision_intervention_20261022.json')['run']
    pins[str(latest_run / 'scores.npz')] = sha(latest_run / 'scores.npz')
    registration = dict(UTC=datetime.now(timezone.utc).isoformat(), parent=str(parent.relative_to(ROOT)),
        question='Do harmful teacher-proposed native decision changes also have unanimous support-reference comparisons?',
        task_ids=[t['task_id'] for t in tasks], source_sha256=sha(source), input_sha256=pins,
        primary_comparison='A=native top1,B=fixed native+mean-teacher unit-logit fusion top1;analyze A!=B.',
        reference_measure='Count of five4shot reference heads preferring B overA;also count supporting B overA after fixednative fusion.',
        scope='Retrospective characterization of16reused development tasks,S25/U40/E35. No new gate,fit or threshold search.',
        no_calibrated_uncertainty_claim='Five heads share a frozen encoder and overlapping support;unanimity is finite-reference stability,not posterior correctness probability.',
        teacher_E_access_diagnostic_only=True, query_labels_for_accounting_only=True,
        budget=dict(CPU_wall_seconds=60, host_memory_MiB=512, GPU_seconds=0, new_fits=0, new_forwards=0),
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        environment=dict(python=sys.version,numpy=np.__version__,CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES']),
        command=[sys.executable,*sys.argv], provenance_parent='Parentmetadata pins data,CLIPweights,teacher inputs and training states.')
    write(run / 'registration.json', registration)
    bank, checks, max_margin_error = {}, 0, 0.0
    with np.load(latest_run / 'scores.npz',allow_pickle=False) as z:
        latest = {k:z[k] for k in z.files}
    for task in tasks:
        tid=task['task_id']; r=rows[tid]
        with np.load(parent/r['teacher_path'],allow_pickle=False) as z:
            teacher=np.asarray(z['original'],np.float64)
        with np.load(r['native']['path'],allow_pickle=False) as z:
            native=np.asarray(z['original'],np.float64)
        assert teacher.shape==(5,100,5) and native.shape==(100,5)
        assert np.isfinite(teacher).all() and np.isfinite(native).all()
        probabilities=softmax(teacher).mean(0)
        nn,tt=unit(native),unit(teacher)
        ideal=nn+unit(np.log(probabilities))
        # [image,newclass,oldclass]; each count records references favoring newclass.
        teacher_margin=teacher[:,:,:,None]-teacher[:,:,None,:]
        operating=tt+nn[None]
        operating_margin=operating[:,:,:,None]-operating[:,:,None,:]
        votes=(teacher_margin>TOL).sum(0)
        operating_votes=(operating_margin>TOL).sum(0)
        for i in range(100):
            for b in range(5):
                for a in range(5):
                    v=sum(teacher[f,i,b]-teacher[f,i,a]>TOL for f in range(5))
                    assert v==votes[i,b,a]
                    nv=native[i]-native[i].mean(); nl=np.linalg.norm(nv)
                    m=[]
                    for f in range(5):
                        tv=teacher[f,i]-teacher[f,i].mean()
                        m.append((native[i,b]-native[i,a])/nl
                                 +(teacher[f,i,b]-teacher[f,i,a])/np.linalg.norm(tv))
                    max_margin_error=max(max_margin_error,float(np.max(np.abs(np.array(m)-operating_margin[:,i,b,a]))))
                    assert sum(x>TOL for x in m)==operating_votes[i,b,a]
                    checks+=1
        assert max_margin_error<1e-12
        if tid+'__teacher' in latest:
            np.testing.assert_array_equal(probabilities,latest[tid+'__teacher'])
            np.testing.assert_array_equal(softmax(native),latest[tid+'__native'])
        for name,value in [('native_prediction',native.argmax(1)),('teacher_prediction',probabilities.argmax(1)),
                           ('ideal_prediction',ideal.argmax(1)),('teacher_votes',votes),('operating_votes',operating_votes)]:
            bank[tid+'__'+name]=value
    np.savez_compressed(run/'label_blind_votes.npz',**bank)
    write(run/'votes_frozen_before_truth_join.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        artifact_sha256=sha(run/'label_blind_votes.npz'),old_outcomes_already_exposed=True,
        no_restored_independence=True,all_class_pairs_computed_without_query_labels=True))
    episodes,identities=[],{'U40':set(),'E':set()}
    totals={split:{kind:{str(v):dict(n=0,helpful=0,harmful=0,wrong_to_wrong=0) for v in range(6)}
                   for kind in ['teacher_votes','operating_votes']} for split in ['U40','E']}
    cases=[]
    extra={(x['task_id'],x['image_row']) for x in old['additional_raw_teacher_native_breaks']}
    for task in tasks:
        tid=task['task_id'];truth=np.array([c for c,imgs in enumerate(task['assignments']['query']) for _ in imgs])
        for split in ['U40','E']:
            ids=np.array(splits[tid][split]);y=truth[ids-25]
            native=bank[tid+'__native_prediction'][ids];ideal=bank[tid+'__ideal_prediction'][ids]
            groups={kind:{str(v):dict(n=0,helpful=0,harmful=0,wrong_to_wrong=0) for v in range(6)}
                    for kind in ['teacher_votes','operating_votes']}
            for j,i in enumerate(ids):
                identities[split].add(task['image_keys'][int(i)])
                a,b=int(native[j]),int(ideal[j])
                if a!=b:
                    outcome='helpful' if b==y[j] else ('harmful' if a==y[j] else 'wrong_to_wrong')
                    for kind in ['teacher_votes','operating_votes']:
                        v=int(bank[tid+'__'+kind][i,b,a]);groups[kind][str(v)]['n']+=1;groups[kind][str(v)][outcome]+=1
                if split=='E' and (tid,int(i)) in extra:
                    # These four inherited cases were selected in the preceding accounting,not here.
                    teacher=int(bank[tid+'__teacher_prediction'][i])
                    cases.append(dict(task_id=tid,dataset=task['dataset'],image_row=int(i),native=a,
                        teacher=teacher,ideal=b,truth=int(y[j]),
                        teacher_votes_for_teacher_over_native=int(bank[tid+'__teacher_votes'][i,teacher,a]),
                        operating_votes_for_teacher_over_native=int(bank[tid+'__operating_votes'][i,teacher,a])))
            for kind in groups:
                for v in groups[kind]:
                    for k in groups[kind][v]:totals[split][kind][v][k]+=groups[kind][v][k]
            episodes.append(dict(task_id=tid,dataset=task['dataset'],split=split,n=len(ids),
                native_correct=int((native==y).sum()),ideal_correct=int((ideal==y).sum()),groups=groups))
    assert len(cases)==4
    ee=[r for r in episodes if r['split']=='E']
    assert sum(r['native_correct'] for r in ee)==368 and sum(r['ideal_correct'] for r in ee)==381
    for split in totals:
        for kind in totals[split]:
            for row in totals[split][kind].values():assert row['n']==row['helpful']+row['harmful']+row['wrong_to_wrong']
    resources=dict(CPU_wall_seconds=time.monotonic()-started,GPU_seconds=0,new_fits=0,new_forwards=0,
                   peak_host_RSS_bytes=hwm(),getrusage_maxrss_including_possible_preexec_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    assert resources['peak_host_RSS_bytes']<512*2**20
    assert pins=={p:sha(p) for p in pins}
    result=dict(status='completed_checked',UTC=datetime.now(timezone.utc).isoformat(),registration_sha256=sha(run/'registration.json'),
        episodes=episodes,totals=totals,additional_raw_teacher_break_cases=cases,
        unique_image_keys_by_split={k:len(v) for k,v in identities.items()},scalar_pair_checks=checks,
        maximum_operating_margin_check_error=max_margin_error,resources=resources,
        no_gate_fitted=True,confirmation=False,new_method_claim=False,goal_complete=False)
    write(run/'summary.json',result);timer(0)
    print(__import__('json').dumps(dict(run=str(run.relative_to(ROOT)),totals=totals,cases=cases,resources=resources),ensure_ascii=False),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
