"""Independent loss-scale numerical recovery audit; no GPU or method fitting."""
import argparse
import json
from pathlib import Path
import signal
import time
import numpy as np
from audit_train_eval_gradient import sha,unit,score

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();run=a.run.resolve();start=time.monotonic();m=read(run/'metadata.json')
    def timeout(*_):raise TimeoutError('Fixed60secondCPUauditcap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,60)
    assert m['stages']['smoke']['status']==m['stages']['full']['status']=='completed' and m['stages']['smoke']['completed_tasks']==2 and m['stages']['full']['completed_tasks']==8
    assert sum(s['elapsed_seconds'] for s in m['stages'].values())<=180
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==h==sha(run/Path(p).name)
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    for key in ['tasks','images']:assert sha(run/(key+'.json'))==m[key+'_sha256']
    for item in read(run/'images.json').values():assert sha(item['path'])==item['sha256']
    parent=ROOT/m['config']['parent'];assert sha(parent/'metadata.json')==m['parent_metadata_sha256'] and sha(parent/'audit.json')==m['parent_audit_sha256']
    tasks={t['task_id']:t for t in read(run/'tasks.json')};records=[];errmax=0.;smoke_norm_roundoff=[]
    for stage in ['smoke','full']:
        for r in map(json.loads,(run/(stage+'_tasks.jsonl')).read_text().splitlines()):
            assert sha(run/r['output'])==r['output_sha256'] and r['peak_GPU_reserved_bytes']<=5*1024**3 and not r['new_fits'] and not r['original_query_observations_used']
            assert all(r['checks'][k] for k in ['forward_bitexact_across_scales','parameters_unchanged','no_assigned_gradients'])
            with np.load(run/r['output']) as z:
                raw=z['raw'].astype('float64');s=z['scaled'].astype('float64');ref=z['reference'].astype('float64');assert raw.shape==s.shape==ref.shape==(1476608,) and np.isfinite(s).all()
                metric=dict(raw_reference_cosine=float(unit(raw)@unit(ref)),scaled_reference_cosine=float(unit(s)@unit(ref)),raw_relative_L2_error=float(np.linalg.norm(raw-ref)/np.linalg.norm(ref)),scaled_relative_L2_error=float(np.linalg.norm(s-ref)/np.linalg.norm(ref)),raw_zero_fraction=float((raw==0).mean()),scaled_zero_fraction=float((s==0).mean()))
                if stage=='smoke':assert r['checks']['FP32_scale_invariance_relative_error']<=1e-6 and np.linalg.norm(z['reference_scaled']-ref)/np.linalg.norm(ref)<=1e-6
                else:
                    assert r['checks']['native_parent_gradient_bitexact'];old=tasks[r['task_id']]['factor_parent'];assert sha(old['path'])==old['sha256']
                    with np.load(old['path']) as zz:np.testing.assert_array_equal(raw,zz['eval_half'][0]);np.testing.assert_array_equal(ref,zz['eval_float_A'])
                    metric.update(raw_heldout_quality=score(raw,z['reference_B'],z['reference_C']),scaled_heldout_quality=score(s,z['reference_B'],z['reference_C']))
            for k,v in metric.items():
                e=abs(v-r['metrics'][k]);errmax=max(errmax,e)
                if stage=='smoke' and k in ['raw_relative_L2_error','scaled_relative_L2_error']:
                    # Preserve the archived float32 report; verify its exact arithmetic,
                    # while independently retaining float64 as authoritative metric.
                    vector=raw if k.startswith('raw_') else s
                    reproduced=float(np.linalg.norm(vector.astype('float32')-ref.astype('float32'))/np.linalg.norm(ref.astype('float32')))
                    assert reproduced==r['metrics'][k],(k,reproduced,r['metrics'][k])
                    smoke_norm_roundoff.append(dict(task_id=r['task_id'],metric=k,archived_FP32=r['metrics'][k],recomputed_FP64=v,absolute_roundoff=e))
                else:assert e<=max(1e-6,1e-6*abs(v)),(k,v,r['metrics'][k])
            if stage=='full':records.append(dict(task_id=r['task_id'],dataset=r['dataset'],episode_id=r['episode_id'],metrics=metric))
    means={k:float(np.mean([r['metrics'][k] for r in records])) for k in records[0]['metrics']}
    gates=dict(seven_tasks_recovered=sum(r['metrics']['scaled_reference_cosine']>=.99 for r in records)>=7,macro_cosine_recovery=means['scaled_reference_cosine']-means['raw_reference_cosine']>=.2,macro_relative_error=means['scaled_relative_L2_error']<=.1)
    summary=dict(status='audited',run=str(run.relative_to(ROOT)),config=m['config'],per_episode=records,macro_metrics=means,gates=gates,numerical_recovery_gate_passed=all(gates.values()),GPU_seconds=sum(s['elapsed_seconds'] for s in m['stages'].values()),new_fits=0,original_query_observations_used=False)
    write(run/'summary.json',summary);audit=dict(status='passed',CPU_seconds=time.monotonic()-start,max_metric_absolute_error=errmax,all_hashes_verified=True,independent_metric_reconstruction=True,smoke_norm_reporting_roundoff=smoke_norm_roundoff,audit_v2_sha256=sha(Path(__file__)),original_audit_source_preserved=True);write(run/'audit.json',audit);m['status']='completed_audited';m['audit_sha256']=sha(run/'audit.json');m['summary_sha256']=sha(run/'summary.json');write(run/'metadata.json',m)
    print(json.dumps(dict(audit=audit,macro_metrics=means,gates=gates,numerical_recovery_gate_passed=all(gates.values()),GPU_seconds=summary['GPU_seconds'])),flush=True)


if __name__=='__main__':main()
