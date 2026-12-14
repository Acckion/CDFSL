"""Preserve frozen results in a compact record; scientific interpretation remains separate."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import time
from run_kd_readout_replication import ROOT,read,write,sha

def curate(run):
    start=time.monotonic();m=read(run/'metadata.json');assert m['status']=='completed_audited'
    a=read(run/'audit.json');assert a['status']=='passed' and sha(run/'audit.json')==m['audit_sha256']
    assert sha(run/'summary.json')==m['summary_sha256'];s=read(run/'summary.json')
    result=dict(date='2026-10-22',as_of_UTC=datetime.now(timezone.utc).isoformat(),status='completed_audited_pending_interpretation',
        run=str(run.relative_to(ROOT)),actual_settings=m['config'],git_commit=m['git_commit'],profiles=s['profiles'],primary_accuracy_contrasts=s['primary_accuracy_contrasts'],
        secondary_contrasts=s['secondary_contrasts'],episodes=s['episodes'],audit=a,protocol=m['config']['protocol'],
        resources=dict(GPU_seconds=a['GPU_total_seconds'],GPU_cap_seconds=m['config']['budget']['GPU_total_seconds_including_all_attempts'],
            CPU_prepare_seconds=m['CPU_prepare_seconds'],CPU_freeze_seconds=m['CPU_freeze_seconds'],CPU_analysis_seconds=m['CPU_analysis_seconds'],CPU_audit_seconds=a['CPU_seconds'],
            peak_GPU_reserved_bytes=max(v['peak_GPU_reserved_bytes'] for v in m['stages'].values()),peak_host_RSS_bytes=max(v['peak_host_RSS_bytes'] for v in m['stages'].values())),
        reproducibility=dict(source_hashes=m['source_hashes'],parent_hashes=m['parent_hashes'],artifacts=m['artifacts'],weights=m['weights'],weights_sha256=m['weights_sha256'],
            metadata_sha256=sha(run/'metadata.json'),summary_sha256=sha(run/'summary.json'),audit_sha256=sha(run/'audit.json'),source_provenance=m['source_provenance'],
            python=m['python'],torch=m['torch'],numpy=m['numpy'],prepare_command=m['command'],freeze_command=m['freeze_command'],analysis_command=m['analysis_command'],
            GPU_commands={k:v['command'] for k,v in m['stages'].items()},audit_command=a['command']),
        target_unlabeled_adaptation=True,heldout_E_used_for_adaptation=False,query_labels_used_for_training=False,new_method_claim=False,goal_complete=False,page_completion_note_pending=True)
    p=ROOT/'experiments/results/response_native_anchor_factorial_20261022.json'
    if p.exists() and not (run/'curated_before_completion.json').exists():(run/'curated_before_completion.json').write_bytes(p.read_bytes())
    write(p,result);rp=ROOT/'experiments/results/kd_evidence_chain_20261020.json';root=read(rp)
    root['response_native_anchor_factorial'].update(status=result['status'],result=str(p.relative_to(ROOT)),sha256=sha(p),actual_resources=result['resources'],job_terminal=True,process_exit_code=0,page_completion_note_pending=True)
    root['status']='native_anchor_factorial_completed_audited_pending_interpretation';root['as_of_UTC']=result['as_of_UTC'];root['goal_complete']=False
    root['last_completed_research_unit']=dict(classification='progress',evidence='Completed48formalanchor-onfits,6smokes,6byte-hashcontrolreplaysand5412steps;independenttarget/loss/endpoint/primary-bootstrapauditpassed. Scientificinterpretationpending;no methodclaim.',current_run=str(run.relative_to(ROOT)),active_process_session_id=None)
    write(rp,root);print(dict(status=result['status'],result=str(p.relative_to(ROOT)),CPU_reporting_seconds=time.monotonic()-start),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();curate(a.run.resolve())
