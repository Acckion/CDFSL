"""Post-outcome set accounting for the two fixed readouts; no new classifier."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'experiments/runs/20261022T070155_338975Z_decision_readout_contract'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())
def write(p, x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def unit(z):
    z=z-z.mean(-1,keepdims=True); n=np.linalg.norm(z,axis=-1,keepdims=True)
    return np.divide(z,n,out=np.zeros_like(z),where=n>1e-12)


def main():
    tick=time.monotonic(); result=read(RUN/'result.json'); source=RUN/'predictions.npz'
    assert not (RUN/'classification_accounting.json').exists()
    registration=read(RUN/'classification_accounting_registration.json')
    assert sha(source)==registration['predictions_sha256']
    assert sha(RUN/'result.json')==registration['primary_result_sha256']
    shutil.copy2(__file__,RUN/'classification_accounting_source.py')
    write(RUN/'classification_accounting_code_receipt.json',dict(
        original_registration_sha256=sha(RUN/'classification_accounting_registration.json'),
        source_sha256=sha(Path(__file__)),command=[sys.executable,*sys.argv],
        prior_failure='First inline attempt finished per-task counters but failed aggregating student-only fields across the16-task context. No result serialized. Context totals now use the three shared teacher-only fields; all formulas, inputs and rules unchanged.',
        prior_attempt_tool_wall_seconds=.041744495, prior_attempt_exit_code=1))
    with np.load(source) as z: a={k:z[k] for k in z.files}
    rows=[]
    for ep in result['episodes']:
        tid=ep['task_id']; e=a[tid+'__E_rows']; y=(e-25)//15
        n=a[tid+'__native__standalone'].argmax(1); t=a[tid+'__actual_teacher__standalone'].argmax(1)
        row={k:ep[k] for k in ['task_id','dataset','episode_id']}; row['interfaces']={}
        for interface in result['config']['readouts']:
            f=a[tid+'__actual_teacher__'+interface].argmax(1); rescue=(f==y)&(n!=y)
            d=dict(teacher_correct_rescues=int((rescue&(t==y)).sum()),teacher_wrong_complementary_rescues=int((rescue&(t!=y)).sum()),
                common_correct_broken=int(((n==y)&(t==y)&(f!=y)).sum()))
            assert d['common_correct_broken']==0
            assert d['teacher_correct_rescues']+d['teacher_wrong_complementary_rescues']==ep['readouts']['actual_teacher'][interface]['rescues']
            if ep['episode_id']==4:
                s=a[tid+'__teacher_reference__'+interface].argmax(1)
                projection=a[tid+'__span_observed_equivalent']; pn=a[tid+'__native_probability']
                pf=.5*pn+.5*projection if interface=='probability_half' else .5*unit(np.log(pn))+.5*unit(np.log(projection))
                pr=pf.argmax(1); lost=(f==y)&(pr!=y)
                d.update(teacher_fusion_correct_student_wrong=int(((f==y)&(s!=y)).sum()),student_correct_teacher_fusion_wrong=int(((s==y)&(f!=y)).sum()),
                    teacher_rescue_retained_by_student=int((rescue&(s==y)).sum()),teacher_rescue_not_retained=int((rescue&(s!=y)).sum()),
                    student_rescue_not_teacher_rescue=int(((s==y)&(n!=y)&~rescue).sum()),
                    span_projection_fusion_correct=int((pr==y).sum()),span_projection_fusion_changes=int((pr!=f).sum()),
                    full_fusion_correct_projection_wrong=int(lost.sum()),full_fusion_wrong_projection_correct=int(((f!=y)&(pr==y)).sum()),
                    span_lost_fusion_correct_overlapping_student_errors=int((lost&(s!=y)).sum()),
                    student_matches_projection_on_lost_fusion_correct=int((lost&(s==pr)).sum()))
                assert d['span_projection_fusion_correct']-ep['readouts']['actual_teacher'][interface]['correct']==d['full_fusion_wrong_projection_correct']-d['full_fusion_correct_projection_wrong']
                assert ep['readouts']['actual_teacher'][interface]['correct']-ep['readouts']['teacher_reference'][interface]['correct']==d['teacher_fusion_correct_student_wrong']-d['student_correct_teacher_fusion_wrong']
            row['interfaces'][interface]=d
        rows.append(row)
    groups={}
    shared=['teacher_correct_rescues','teacher_wrong_complementary_rescues','common_correct_broken']
    for tag,subset in [('primary4',[r for r in rows if r['episode_id']==4]),('context16',rows)]:
        groups[tag]={}
        for interface in result['config']['readouts']:
            keys=list(subset[0]['interfaces'][interface]) if tag=='primary4' else shared
            groups[tag][interface]={k:sum(r['interfaces'][interface][k] for r in subset) for k in keys}
    out=dict(status='completed_audited_pending_interpretation',registration_sha256=sha(RUN/'classification_accounting_registration.json'),
        code_receipt_sha256=sha(RUN/'classification_accounting_code_receipt.json'),episodes=rows,aggregates=groups,
        CPU_seconds=time.monotonic()-tick,new_fits=0,new_model_forwards=0,GPU_seconds=0,confirmation=False,no_causal_attribution=True)
    write(RUN/'classification_accounting.json',out)
    print(json.dumps(dict(aggregates=groups,CPU_seconds=out['CPU_seconds'])),flush=True)


if __name__=='__main__':main()
