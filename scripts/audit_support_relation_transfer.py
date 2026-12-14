"""Replay preregistered descriptive transfer profiles by raw Gram arithmetic."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from audit_support_relation_interface import independent_kernel

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def profiles(x):
    x=np.array(x,dtype=np.float64);x/=np.linalg.norm(x,axis=1)[:,None];a=x@x[:25].T
    p=a[25:]-a[25:].mean(1)[:,None]-a[:25].mean(0)[None,:]+a[:25].mean()
    residual=np.empty_like(p)
    for c in range(5):
        ids=list(range(5*c,5*c+5));residual[:,ids]=p[:,ids]-p[:,ids].mean(1)[:,None]
    out=[]
    for v in [p,residual]:out.append(v/np.maximum(np.sqrt(np.sum(v*v,axis=1))[:,None],1e-12))
    return out

def main():
    started=time.monotonic();run=ROOT/'experiments/runs/20261019T194945_104362Z_support_relation_interface';m=read(run/'metadata.json');reg=read(run/'transfer_probe_registration.json');probe=read(run/'stage_A_transfer_probe.json');assert reg['newqueryoutcomes_viewed'] is False and reg['no_primary_protocol_changes'];assert read(run/'stage_A_audit.json')['status']=='passed' and not read(run/'stage_A_summary.json')['continue_gate_met']
    for p,h in reg['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in probe['parent_hashes'].items():assert sha(p)==h
    tasks={t['task_id']:t for t in read(run/'tasks.json') if t['stage']=='A'};rr=[json.loads(s) for s in (run/'A_conditions.jsonl').read_text().splitlines()];lookup={(r['task_id'],r['condition']):r for r in rr};records=[];maximum=0.
    for t in tasks.values():
        tid=t['task_id'];qpath=ROOT/m['config']['qwen_feature_run']/'features'/f'{tid}.npz'
        with np.load(qpath) as z:q=z['V'].copy()
        qp,qr=profiles(q);qk=independent_kernel(q[:25])
        for c in ['joint']+m['config']['conditions']:
            p=Path(t['cached']['output']) if c=='joint' else run/lookup[tid,c]['output']
            with np.load(p) as z:x=z['adapted_F'].copy() if c=='joint' else z['F'].copy()
            sp,sr=profiles(x);values=dict(S_kernel_alignment=float((independent_kernel(x[:25])*qk).sum()),Q_profile_alignment=float(np.einsum('ij,ij->i',sp,qp).mean()),Q_withinclass_profile_alignment=float(np.einsum('ij,ij->i',sr,qr).mean()))
            reference=next(r for r in probe['episodes'] if r['task_id']==tid and r['condition']==c)
            for key,val in values.items():maximum=max(maximum,abs(val-reference[key]));assert abs(val-reference[key])<1e-12
            records.append(dict(task_id=tid,dataset=t['dataset'],condition=c,**values))
    for c in ['joint']+m['config']['conditions']:
        for key in ['S_kernel_alignment','Q_profile_alignment','Q_withinclass_profile_alignment']:
            vals=[r[key] for r in records if r['condition']==c];assert abs(np.mean(vals)-probe['macro'][c][key])<1e-12
            for d in m['config']['datasets']:assert abs(np.mean([r[key] for r in records if r['condition']==c and r['dataset']==d])-probe['by_dataset'][c][d][key])<1e-12
    metric='Q_withinclass_profile_alignment';by={(r['task_id'],r['condition']):r[metric] for r in records};positive={c:sum(by[tid,'Qwen_raw']>by[tid,c] for tid in tasks) for c in ['joint','Qwen_scores','Qwen_within_class_shuffle','CLIP_raw']}
    result=dict(status='passed',episodes=8,condition_records=40,max_metric_error=maximum,raw_positive_episode_counts_in_withinclass_profile_alignment=positive,query_labels_used=False,query_features_used_only_for_posthoc_geometry=True,probe_config_and_source_sha256=reg['source_hashes'],probe_output_sha256=sha(run/'stage_A_transfer_probe.json'),auditor_sha256=sha(__file__),CPU_seconds=time.monotonic()-started,command=[sys.executable,*sys.argv],limits='Geometryreplayonly;notextraclassificationevidence,noadditionalgates,nocandidatepromotion. Newteacherqueryfeaturesusedonlyafterprimaryexperimentcompleted/audited.')
    assert result['CPU_seconds']<30;out=run/'stage_A_transfer_probe_audit.json';assert not out.exists();out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
