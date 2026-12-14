"""Operational completion of three unextracted tasks, without outcome inspection.

The original 900-second extraction timeout is preserved. A separately bounded
120-second phase completes only missing tasks. Methods and statistical gates do
not change. This script never reads query accuracies or chooses configurations.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import subprocess
import time

from run_spatial_statistics_diagnostic import ROOT,read,write,rows
import compare_adaptation as base


def make_tail(parent):
    started=time.monotonic();m=read(parent/'metadata.json');tasks=read(parent/'tasks.json');done=rows(parent/'full_tasks.jsonl')
    assert m['stages']['full']['status']=='failed' and m['failures'][-1]['type']=='TimeoutError'
    assert len(done)==77 and len({r['task_id'] for r in done})==77
    missing=[t for t in tasks if t['task_id'] not in {r['task_id'] for r in done}]
    assert len(missing)==3 and {t['dataset'] for t in missing}=={'ChestX'}
    assert [t['episode_id'] for t in missing]==[17,18,19]
    for r in done:assert base.sha256(parent/r['output'])==r['output_sha256']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_spatial_statistics_tail');run.mkdir(exist_ok=False)
    for filename in ['tasks.json','images.json','git-status.txt','git.diff','pip-freeze.txt']:
        shutil.copy2(parent/filename,run/filename)
    for filename in m['source_hashes']:
        assert base.sha256(ROOT/filename)==m['source_hashes'][filename]
        shutil.copy2(parent/Path(filename).name,run/Path(filename).name)
    additional=['scripts/complete_spatial_statistics.py','scripts/audit_spatial_statistics_completion.py']
    for filename in additional:
        m['source_hashes'][filename]=base.sha256(ROOT/filename);shutil.copy2(ROOT/filename,run/Path(filename).name)
    original_config=read(parent/'metadata.json')['config']
    m['config']={**original_config,'datasets':['ChestX'],'episode_ids':[17,18,19]}
    m['stages']={'smoke':dict(status='completed',completed_tasks=4,elapsed_seconds=0,reference_run=str(parent),reference_stage='smoke',accounting='All46.611762366seconds charged toparent; no repeatmodel check required forunchangedcode.')}
    m['CPU_stages']={};m['failures']=[];m['status']='tail_frozen'
    m['CPU_prepare_seconds']=time.monotonic()-started
    m['operational_addendum']=dict(parent_run=str(parent),parent_metadata_sha256=base.sha256(parent/'metadata.json'),parent_full_records_sha256=base.sha256(parent/'full_tasks.jsonl'),
                                  parent_GPU_seconds=sum(s['elapsed_seconds'] for s in read(parent/'metadata.json')['stages'].values()),
                                  additional_GPU_cap_seconds=120,total_GPU_cap_seconds=1020,enforcement='external timeout120s plus original runner SIGTERM handler',
                                  missing_tasks=[t['task_id'] for t in missing],method_and_statistical_settings_unchanged=True,query_outcomes_not_inspected=True,
                                  selection_override_fields=['datasets','episode_ids'],config_provenance='Originalscientificconfig archivedunmodified; metadata override selects onlymissingtasks.')
    write(run/'metadata.json',m);write(parent/'completion_registration.json',m['operational_addendum'])
    print(run,flush=True)


def merge(parent,tail):
    started=time.monotonic();pm=read(parent/'metadata.json');tm=read(tail/'metadata.json')
    assert pm['stages']['full']['status']=='failed' and tm['stages']['full']['status']=='completed'
    assert tm['operational_addendum']['parent_metadata_sha256']==base.sha256(parent/'metadata.json')
    combined=[]
    for source in [parent,tail]:
        for row in rows(source/'full_tasks.jsonl'):
            assert base.sha256(source/row['output'])==row['output_sha256']
            combined.append({**row,'output':str((source/row['output']).resolve()),'extraction_source_run':str(source)})
    assert len(combined)==80 and len({r['task_id'] for r in combined})==80
    tasks=read(parent/'tasks.json');lookup={r['task_id']:r for r in combined}
    combined=[lookup[next(t['task_id'] for t in tasks if t['dataset']==d and t['episode_id']==eid)] for d in pm['config']['datasets'] for eid in pm['config']['episode_ids']]
    assert {r['task_id'] for r in combined}=={t['task_id'] for t in tasks}
    aggregate=parent/'full_80_analysis';aggregate.mkdir(exist_ok=False)
    for filename in ['tasks.json','images.json','git-status.txt','git.diff','pip-freeze.txt','smoke_tasks.jsonl']:
        shutil.copy2(parent/filename,aggregate/filename)
    m={**pm};m['source_hashes']={**tm['source_hashes']}
    for filename,digest in m['source_hashes'].items():
        assert base.sha256(ROOT/filename)==digest;shutil.copy2(ROOT/filename,aggregate/Path(filename).name)
    phases=[]
    for source,metadata,cap in [(parent,pm,900),(tail,tm,120)]:
        phases.append(dict(run=str(source),metadata_sha256=base.sha256(source/'metadata.json'),records_sha256=base.sha256(source/'full_tasks.jsonl'),
                           cap_seconds=cap,GPU_seconds=sum(v['elapsed_seconds'] for v in metadata['stages'].values()),completed_tasks=len(rows(source/'full_tasks.jsonl')),full_status=metadata['stages']['full']['status']))
    assert phases[0]['GPU_seconds']<=901 and phases[1]['GPU_seconds']<=121
    total=sum(p['GPU_seconds'] for p in phases);assert total<=1020
    m['resource_addendum']=dict(total_GPU_cap_seconds=1020,original_GPU_cap_seconds=900,additional_GPU_cap_seconds=120,extraction_phases=phases,
                                method_and_statistics_unchanged=True,original_timeout_preserved=True,query_outcomes_not_inspected_at_extension=True)
    m['stages']={'smoke':{**pm['stages']['smoke'],'reference_run':str(parent)},
                 'full':dict(status='completed',completed_tasks=80,elapsed_seconds=pm['stages']['full']['elapsed_seconds']+tm['stages']['full']['elapsed_seconds'],
                             accounting='Logical80task cohort from77completedparentrecords plus3tailrecords; originalfailedstage neveroverwritten.',command=['complete_spatial_statistics.py','--merge',str(parent),str(tail)])}
    m['CPU_prepare_seconds']=pm['CPU_prepare_seconds']+tm['CPU_prepare_seconds']+time.monotonic()-started
    m['CPU_stages']={};m['status']='full_cohort_completed_after_bounded_extension'
    m['failures']=[dict(**failure,source_run=str(parent)) for failure in pm['failures']]
    m['smoke_source_run']=str(parent)
    (aggregate/'full_tasks.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in combined))
    (aggregate/'completion-git-status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=ROOT))
    write(aggregate/'metadata.json',m);write(parent/'completion_record.json',dict(aggregate_run=str(aggregate),tail_run=str(tail),GPU_seconds=total,phases=phases))
    print(aggregate,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',type=Path);parser.add_argument('--merge',nargs=2,type=Path);args=parser.parse_args()
    if args.prepare:make_tail(args.prepare.resolve())
    else:merge(*(p.resolve() for p in args.merge))
