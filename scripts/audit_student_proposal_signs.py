"""Recompute the six missing-rescue signs from original probability caches."""
from pathlib import Path
import math
import os
import sys
import time
import numpy as np
from teacher_head_transport import ROOT, read, write, sha, data


def unit_log(p):
    x=np.array([math.log(float(v)) for v in p]);x-=sum(x)/5
    return x/math.sqrt(sum(float(v*v) for v in x))


def main(run):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();reg=read(run/'registration.json');actual=ROOT/reg['config']['actual_student_parent']
    scores=data(actual/'scores.npz');splits=read(actual/'splits.json');out=[]
    for tid,ss in splits.items():
        for i in ss['E']:
            y=(i-25)//15;n=scores[tid+'__native'][i];t=scores[tid+'__teacher'][i];s=scores[tid+'__teacher_reference'][i]
            base=int(np.argmax(n));tw=int(np.argmax(unit_log(n)+unit_log(t)));sw=int(np.argmax(unit_log(n)+unit_log(s)))
            if tw==y and base!=y and sw!=y:
                pair=sorted(range(5),key=lambda c:(-float(n[c]),c))[:2];inside=y in pair
                margin=math.log(float(s[pair[1]]))-math.log(float(s[pair[0]]))
                out.append(dict(task_id=tid,query_row=i,truth_in_native_top2=inside,strict_wrong_student_order=inside and margin < -1e-12,
                                student_tie=inside and abs(margin)<=1e-12,student_restricted_correct=(pair[1] if margin>1e-12 else pair[0])==y))
    expected=read(run/'sign_tie_clarification.json')['details']
    assert len(out)==len(expected)==6
    by={(r['task_id'],r['query_row']):r for r in expected}
    for row in out:
        for key,value in row.items():assert value==by[row['task_id'],row['query_row']][key],(row,key)
    assert sum(r['strict_wrong_student_order'] for r in out)==4 and not any(r['student_tie'] for r in out)
    source='scripts/audit_student_proposal_signs.py'
    import shutil
    dst=run/'source'/source;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/source,dst)
    audit=dict(status='passed',CPU_seconds=time.monotonic()-start,GPU_seconds=0,recovered_missing_cases=6,strict_wrong_student_orders=4,
               original_probability_cache_sha256=sha(actual/'scores.npz'),clarification_sha256=sha(run/'sign_tie_clarification.json'),
               source_sha256={source:sha(ROOT/source)},command=[sys.executable,*sys.argv])
    write(run/'sign_tie_clarification_audit.json',audit);print(audit,flush=True)


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
