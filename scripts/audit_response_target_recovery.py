"""Verify the unchanged scientific settings and cumulative recovery resources."""
import argparse
from pathlib import Path
from run_response_target_intervention import ROOT,read,write,sha


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();run=a.run.resolve();m=read(run/'metadata.json');cfg=m['config'];recovery=cfg['recovery'];parent=ROOT/recovery['parent_run']
    old=read(parent/'metadata.json');assert old['status']=='technical_failure' and not old['formal_outcomes_opened'] and old['stages']['replay_zero']['status']=='failed'
    assert sha(parent/'metadata.json')==recovery['parent_metadata_sha256'] and read(run/'audit.json')['status']=='passed' and m['status']=='completed_audited'
    assert old['stages']['smoke']['completed_fits']==4 and old['stages']['replay_zero']['completed_fits']==0
    prior=sum(v['elapsed_seconds'] for v in old['stages'].values());assert prior==recovery['prior_GPU_seconds']
    expected=dict(old['config']);expected['budget']=dict(expected['budget']);expected['budget']['GPU_total_seconds_including_smoke_replay_full']=7200-prior
    expected['runtime_allocator_config']=cfg['runtime_allocator_config'];expected['recovery']=recovery
    assert expected==cfg and cfg['runtime_allocator_config']=='expandable_segments:True'
    assert all(m['source_hashes'][key]==value for key,value in old['source_hashes'].items())
    for stage in ['smoke','replay_zero','replay_common','full']:
        env=read(run/(stage+'_environment.json'));assert env['CUDA_VISIBLE_DEVICES']=='5' and env['PYTORCH_CUDA_ALLOC_CONF']==cfg['runtime_allocator_config']
        assert all(env[k]=='2' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'])
    current=sum(v['elapsed_seconds'] for v in m['stages'].values());assert current<=cfg['budget']['GPU_total_seconds_including_smoke_replay_full'] and current+prior<=7200
    for meta in [old,m]:
        for stage in meta['stages'].values():assert stage['peak_GPU_reserved_bytes']<=3*1024**3 and stage['peak_host_RSS_bytes']<=6*1024**3
    out=dict(status='passed',unchanged_scientific_settings=True,unchanged_training_analysis_audit_sources=True,prior_failed_attempt_GPU_seconds=prior,current_GPU_seconds=current,cumulative_GPU_seconds=current+prior,cumulative_cap_seconds=7200,allocator=cfg['runtime_allocator_config'],auditor_sha256=sha(__file__))
    write(run/'resource_recovery_audit.json',out);print(out,flush=True)
