"""Reproduce paired statistics from separate mode means, retaining audit source."""
from pathlib import Path
import sys
import time
import numpy as np
from run_kd_readout_replication import read,write,sha


def main():
    start=time.monotonic();run=Path(sys.argv[1]).resolve();s=read(run/'summary.json');rr=s['episodes']
    for split,nc in [('train',64),('validation',16)]:
        draws=np.random.default_rng(np.random.SeedSequence([20261023,nc])).integers(0,nc,(4000,nc))
        for field in ['teacher_OOF_accuracy','teacher_query_accuracy','focal_teacher_accuracy','focal_fusion_gain']:
            delta=[]
            for c in range(nc):
                mm={m:[r[field] for r in rr if r['split']==split and r['focal_class']==c and r['mode']==m]
                    for m in ['uniform','similar']}
                delta.append(np.mean(mm['similar'])-np.mean(mm['uniform']))
            actual=np.array(delta);boot=np.take(actual,draws).mean(axis=1)*100
            old=s['aggregate'][split]['paired_differences'][field]
            assert abs(old['similar_minus_uniform_pp']-actual.mean()*100)<1e-10
            np.testing.assert_allclose(old['descriptive_class_bootstrap_CI95_pp'],np.quantile(boot,[.025,.975]),rtol=0,atol=1e-10)
    write(run/'paired_statistics_runnable_audit.json',dict(status='passed',fields_recomputed=8,
        CPU_wall_seconds=time.monotonic()-start,numpy=np.__version__,command=[sys.executable,*sys.argv],
        source_sha256=sha(__file__),summary_sha256=sha(run/'summary.json'),
        scope='Separate per-mode means,4000fixed class-bootstrap draws. Repeated competitor classes still limit interpretation.'))
    (run/'paired_statistics_audit_source.py').write_bytes(Path(__file__).read_bytes())
    print(read(run/'paired_statistics_runnable_audit.json'))


if __name__=='__main__':main()
