"""Post-hoc decision survival with fixed readouts and archived teacher evidence."""
import argparse
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = ['baseline', 'labels', 'teacher', 'within_class_shuffle',
           'shared_label_teacher', 'shared_label_shuffle']
HEADS = ['initial_text', 'frozen_ridge', 'joint_ridge', 'joint_text']
REFERENCES = ['baseline', 'labels', 'shared_label_shuffle', 'teacher']
DOMAINS = ['CropDiseases', 'EuroSAT RGB', 'ISIC 2018 Task 3', 'ChestX']
LEFT = 'shared_label_teacher'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    assert not path.exists(), path
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def locations(run):
    config = read(run / 'registration.json')['config']
    parent = ROOT / config['parent_run']
    relation = ROOT / read(parent / 'registration.json')['config']['parent_run']
    target = ROOT / read(relation / 'registration.json')['config']['target_run']
    return parent, target


def aggregate(rows):
    origins = {}
    for cell in rows[0]['origin_cells']:
        origins[cell] = dict(n=sum(r['origin_cells'][cell]['n'] for r in rows),
            correct={key:sum(r['origin_cells'][cell]['correct'][key] for r in rows)
                     for key in rows[0]['origin_cells'][cell]['correct']})
    pairs = {}
    for ref in REFERENCES:
        rr = [r['pairs'][ref] for r in rows]
        patterns = {k:sum(r['patterns'][k] for r in rr) for k in rr[0]['patterns']}
        cohorts = {k:{x:sum(r['cohorts'][k][x] for r in rr) for x in rr[0]['cohorts'][k]}
                   for k in rr[0]['cohorts']}
        teacher_cohorts = {k:{x:sum(r['teacher_cohorts'][k][x] for r in rr)
                             for x in rr[0]['teacher_cohorts'][k]}
                           for k in rr[0]['teacher_cohorts']}
        visual_gap = sum(c['shared_visual_correct']-c['reference_visual_correct'] for c in cohorts.values())
        common = sum(cohorts[k]['shared_visual_correct']-cohorts[k]['reference_visual_correct']
                     for k in ['reference0_shared0','reference1_shared1'])
        pairs[ref] = dict(patterns=patterns, cohorts=cohorts, teacher_cohorts=teacher_cohorts,
                         visual_gap=visual_gap, visual_gap_common_initial_correctness=common,
                         visual_gap_different_initial_correctness=visual_gap-common)
    return dict(origin_cells=origins, pairs=pairs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['register', 'analyze'])
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU cap')))
    signal.setitimer(signal.ITIMER_REAL, 60)
    run = (ROOT / args.run).resolve()
    parent, target = locations(run)
    tasks = read(run / 'tasks.json')
    prior_tasks = {t['task_id']:t for t in read(target / 'tasks.json')}
    for task in tasks:
        for field in ['assignments','image_keys','dataset','episode_id']:
            assert task[field] == prior_tasks[task['task_id']][field]
    files = [Path(__file__), run/'target_analysis.json', run/'target_predictions.npz',
             run/'completed_research_unit_receipt.json', run/'tasks.json',
             parent/'teacher_origin.json', target/'tasks.json', target/'audit.json']
    files += [target/'scores'/f"{t['task_id']}.npz" for t in tasks]
    registration = run/'correction_survival_registration.json'
    if args.stage == 'register':
        assert read(run/'completed_research_unit_receipt.json')['target_fits'] == 160
        write(registration, dict(UTC=datetime.now(timezone.utc).isoformat(),
            status='registered_after_aggregate_outcomes_before_this_event_level_accounting',
            failure='Shared real has+30frozen native correct counts but-11final visual and-16final text. '
                    'Versus labels,+79frozen becomes+29visual/+17text;versus shared shuffle,binding advantage grows.',
            question='Which initial corrections survive,and can initial-correctness composition or final-readout differences alone account for the endpoint gaps?',
            comparisons=REFERENCES, methods=METHODS, heads=HEADS, datasets=DOMAINS,
            design='All16patterns(reference frozen,shared frozen,reference final visual,shared final visual);'
                   'all4initial-correctness cohorts and both raw-teacher correctness states;'
                   'all8native-joint/frozen/raw-Qwen-origin groups,all24readouts. '
                   'Scalar/vector replay and every legacy marginal checked. No selected subset or new fit.',
            competing_explanations=[
                'A pure count-of-available-errors explanation predicts that only differing initial correctness accounts for the visual gap.',
                'A final-text-head-only explanation predicts that visual readout repairs the relevant failures.',
                'Initial wins may be replaced by different wins;net counts alone do not demonstrate removal of information.',
                'Image binding may help despite a remaining gap to native;do not infer universal harmful adaptation.'
            ],
            falsifiers='A gap on common initial correctness rejects the pure error-count account,not all difficulty effects. '
                       'Wrong decisions under both fixed readouts reject readout-only repair for those decisions,not all recoverable information. '
                       'Initial correct-to-wrong events localize prediction changes,not causal feature destruction. '
                       'No subgroup result automatically selects an intervention or rejects teacher methods.',
            input_hashes={str(p):sha(p) for p in files}, command=[sys.executable,*sys.argv],
            prior_exposure='All80tasks and aggregate scores exposed. Posthoc descriptive accounting,not independent confirmation.',
            query_label_use='Correctness conditioning only;no fitting,gating,tuning,checkpoint choice or target adaptation.',
            CPU_seconds_cap=60, new_GPU_seconds=0, new_fits=0, new_method_claim=False, goal_complete=False))
        print('Fixed post-hoc survival accounting registered.');return
    started=time.monotonic();reg=read(registration)
    for p,h in reg['input_hashes'].items():assert sha(Path(p))==h,p
    analysis=read(run/'target_analysis.json')
    old={r['task_id']:r for r in read(parent/'teacher_origin.json')['rows']}
    truth=np.repeat(np.arange(5),15)
    with np.load(run/'target_predictions.npz') as bank:
        pred={k:bank[k].copy() for k in bank.files}
    rows=[]
    for task in tasks:
        tid=task['task_id']
        good={m+'_'+h:pred[tid+'__'+m+'_'+h]==truth for m in METHODS for h in HEADS}
        with np.load(target/'scores'/f'{tid}.npz') as bank:
            teacher=bank['V_ridge'].argmax(1)==truth
        native=good['baseline_joint_text'];frozen=good['baseline_frozen_ridge']
        origins={}
        for bits in product([0,1],repeat=3):
            key='_'.join(k+str(v) for k,v in zip(['B','F','T'],bits))
            mask=(native==bits[0])&(frozen==bits[1])&(teacher==bits[2])
            selected=[i for i in range(75) if tuple(map(int,[native[i],frozen[i],teacher[i]]))==bits]
            n=int(mask.sum());assert n==len(selected)==old[tid]['cells'][key]['count']
            counts={k:int((v&mask).sum()) for k,v in good.items()}
            for k,v in good.items():
                assert counts[k]==sum(int(v[i]) for i in selected)
                if k in old[tid]['cells'][key]['correct']:
                    assert counts[k]==old[tid]['cells'][key]['correct'][k]
            origins[key]=dict(n=n,correct=counts)
        pairs={}
        for ref in REFERENCES:
            r0=good[ref+'_frozen_ridge'];s0=good[LEFT+'_frozen_ridge']
            rv=good[ref+'_joint_ridge'];sv=good[LEFT+'_joint_ridge']
            rt=good[ref+'_joint_text'];st=good[LEFT+'_joint_text']
            patterns={''.join(map(str,b)):0 for b in product([0,1],repeat=4)}
            for i in range(75):patterns[''.join(str(int(x[i])) for x in [r0,s0,rv,sv])]+=1
            for k,n in patterns.items():
                assert n==int(np.all(np.stack([r0,s0,rv,sv],1)==np.array(list(map(int,k)),bool),1).sum())
            cohorts={};tc={}
            def count(mask):
                return dict(n=int(mask.sum()),reference_visual_correct=int((rv&mask).sum()),
                            shared_visual_correct=int((sv&mask).sum()),
                            reference_text_correct=int((rt&mask).sum()),shared_text_correct=int((st&mask).sum()),
                            shared_visual_and_text_wrong=int((~sv&~st&mask).sum()))
            for x,y in product([0,1],repeat=2):
                key=f'reference{x}_shared{y}';mask=(r0==x)&(s0==y)
                cohorts[key]=count(mask)
                for t in [0,1]:tc[key+f'_teacher{t}']=count(mask&(teacher==t))
            pairs[ref]=dict(patterns=patterns,cohorts=cohorts,teacher_cohorts=tc)
        rows.append(dict(task_id=tid,dataset=task['dataset'],origin_cells=origins,pairs=pairs))
    pooled=aggregate(rows);domains={d:aggregate([r for r in rows if r['dataset']==d]) for d in DOMAINS}
    for method in METHODS:
        for head in HEADS:
            key=method+'_'+head
            assert sum(c['correct'][key] for c in pooled['origin_cells'].values())==analysis['target_counts'][key]
    assert sum(c['n'] for c in pooled['origin_cells'].values())==6000
    for ref,stats in pooled['pairs'].items():
        assert stats['visual_gap']==analysis['target_counts'][LEFT+'_joint_ridge']-analysis['target_counts'][ref+'_joint_ridge']
        for key,cohort in stats['cohorts'].items():
            for field,value in cohort.items():
                assert sum(v['pairs'][ref]['cohorts'][key][field] for v in domains.values())==value
                assert sum(stats['teacher_cohorts'][key+f'_teacher{t}'][field] for t in [0,1])==value
    for p,h in reg['input_hashes'].items():assert sha(Path(p))==h,p
    result=dict(status='completed_scalar_vector_legacy_origin_and_all_marginals_reconciled',
        UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),pooled=pooled,
        by_dataset=domains,rows=rows,registration_sha256=sha(registration),CPU_seconds=time.monotonic()-started,
        new_GPU_seconds=0,new_fits=0,primary_contrasts_changed=False,independent_confirmation=False,
        boundary='Posthoc fixed-classifier decisions,not causal information loss or an identified training mechanism. '
                 'Equal correctness doesnot match feature geometry,margins or difficulty. '
                 'Raw teacher predictions are diagnostic references,not target training supervision.',
        new_method_claim=False,goal_complete=False)
    write(run/'correction_survival.json',result)
    write(ROOT/'experiments/results/shared_label_correction_survival_20261024.json',
          {k:v for k,v in result.items() if k!='rows'})
    print(json.dumps(dict(status=result['status'],hard_teacher_cohort=pooled['origin_cells']['B0_F0_T1'],
        pairs={k:{x:v[x] for x in ['visual_gap','visual_gap_common_initial_correctness','visual_gap_different_initial_correctness','cohorts']} for k,v in pooled['pairs'].items()},
        CPU_seconds=result['CPU_seconds']),ensure_ascii=False))


if __name__=='__main__':main()
