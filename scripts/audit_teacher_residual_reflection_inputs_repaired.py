"""Audit cached inputs and scalar cohort membership; no scientific analysis changes."""
import argparse
from datetime import datetime, timezone
import sys
import time
from pathlib import Path
import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha


def centered_unit(value):
    value=np.asarray(value)
    value=value-value.mean(axis=-1,keepdims=True)
    value=np.asarray(value,dtype=np.float64)
    return value/np.sqrt((value*value).sum(axis=-1,keepdims=True))


def main(run):
    start=time.monotonic();registration=read(run/'registration.json');cfg=registration['config']
    write(run/'input_audit_recovery_registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
          purpose='Expanded audit of raw-to-unit inputs and all scalar overlap/count fields. No new scientific endpoints or changes to predictions.',
          script_sha256=sha(Path(__file__)),registration_sha256=sha(run/'registration.json'),
          summary_sha256=sha(run/'summary.json'),command=[sys.executable,*sys.argv]))
    for path,expected in registration['input_hashes'].items():assert sha(Path(path))==expected
    z=np.load(run/'predictions.npz');raw=np.load(ROOT/cfg['pooling_run']/'scores.npz')
    bc=np.load(ROOT/cfg['persistence_run']/'scores.npz');summary=read(run/'summary.json');rows={r['key']:r for r in summary['episodes']}
    maxerr=0.;count=0
    for t in read(run/'tasks.json'):
        k=t['key'];n=t['n']
        heads=bc[t['task_id']+'__teacher_heads'][:,:50] if t['pool']=='target_BC' else raw[k+'__heads']
        native=bc[t['task_id']+'__native_logits'][:50] if t['pool']=='target_BC' else raw[k+'__joint']
        h=centered_unit(heads);nn=centered_unit(native)
        exp=np.exp(heads-heads.max(axis=-1,keepdims=True));prob=exp/exp.sum(axis=-1,keepdims=True)
        pp=centered_unit(np.log(prob.mean(axis=0)));mm=h.mean(axis=0)
        for name,value in [('h',h),('n',nn),('p',pp),('m',mm)]:
            maxerr=max(maxerr,float(np.max(abs(value-z[k+'__'+name]))))
            np.testing.assert_allclose(value,z[k+'__'+name],atol=1e-12,rtol=0)
        np.testing.assert_array_equal((h+nn[None]).argmax(-1).T,z[k+'__original_predictions'])
        np.testing.assert_array_equal((pp+nn).argmax(-1),z[k+'__pooled_predictions'])
        np.testing.assert_array_equal(native.argmax(-1),z[k+'__native_predictions'])
        y=np.tile(np.repeat(np.arange(5),5),2) if t['pool']=='target_BC' else np.repeat(np.arange(5),n//5)
        row=rows[k];base=z[k+'__native_predictions'];pooled=z[k+'__pooled_predictions']
        a=z[k+'__original_predictions'];b=z[k+'__reflected_predictions'];overlap={'both':0,'original_only':0,'reflected_only':0}
        nbase=npooled=nerr=nchanged=nheadchanged=0
        for i in range(n):
            nbase+=int(base[i]==y[i]);npooled+=int(pooled[i]==y[i]);err=base[i]!=y[i] and pooled[i]!=y[i];nerr+=int(err)
            aa=err and any(int(p)==int(y[i]) for p in a[i]);bb=err and any(int(p)==int(y[i]) for p in b[i])
            overlap['both']+=int(aa and bb);overlap['original_only']+=int(aa and not bb);overlap['reflected_only']+=int(bb and not aa)
            nchanged+=int(any(a[i,j]!=b[i,j] for j in range(5)));nheadchanged+=sum(a[i,j]!=b[i,j] for j in range(5))
        for name,value in [('native_correct',nbase),('pooled_correct',npooled),('fixed_joint_errors',nerr),('changed_images',nchanged),('changed_head_predictions',int(nheadchanged))]:assert row[name]==value
        assert row['opportunity_overlap']==overlap
        transform=z[k+'__transform'];np.testing.assert_allclose(transform.sum(axis=-1),np.ones((n,5)),atol=5e-8,rtol=0)
        np.testing.assert_array_equal((nn+mm).argmax(-1),(nn+z[k+'__reflected'].mean(0)).argmax(-1))
        count+=n
    write(run/'input_audit.json',dict(status='passed',raw_to_unit_and_action_assignments=count,
          max_raw_to_unit_error=maxerr,scalar_overlap_and_native_pool_counts_replayed=True,
          head_mean_action_unchanged=True,all_raw_input_hashes_unchanged=True,
          summary_sha256=sha(run/'summary.json'),predictions_sha256=sha(run/'predictions.npz'),
          script_sha256=sha(Path(__file__)),registration_sha256=sha(run/'input_audit_recovery_registration.json'),
          CPU_seconds=time.monotonic()-start,command=[sys.executable,*sys.argv],GPU_seconds=0,new_fits=0,new_visual_forwards=0))
    print(dict(status='passed',assignments=count,max_raw_input_error=maxerr))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);args=parser.parse_args();main(ROOT/args.run)
