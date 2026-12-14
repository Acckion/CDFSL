"""Independent scalar endpoint algebra, support counts and aggregates."""
import argparse
import json
import math
from pathlib import Path
import signal
import sys
import time
import numpy as np
from run_kd_readout_replication import read,write,sha,timer
from anchor_extension_scope import check


def probs(z):
    z=[float(v) for v in z];mx=max(z);v=[math.exp(x-mx) for x in z];den=math.fsum(v);return [x/den for x in v]


def stat(rows):
    if not rows:return dict(n=0)
    ints=['probability_extension_label_changes','log_score_extension_label_changes','probability_extension_below_half','log_score_extension_below_half','teacher_changed_label_mismatches','teacher_positive_gold_margin_drop']
    means=['mean_probability_gold','mean_log_score_gold','mean_total_variation','mean_teacher_gold_probability_drop','mean_teacher_gold_logmargin_drop']
    return dict(n=len(rows),**{k:int(sum(r[k] for r in rows)) for k in ints},**{k:math.fsum(r[k] for r in rows)/len(rows) for k in means})


def verify(a,b):
    assert a.keys()==b.keys()
    for k,v in a.items():assert abs(v-b[k])<2e-12,(k,v,b[k])


def audit(run):
    started=time.monotonic();timer(60);m=read(run/'metadata.json');assert m['status']=='completed_pending_audit';check(run,m);summary=read(run/'summary.json');byid={e['task_id']:e for e in summary['episodes']};outputs={v['task_id']:v for v in read(run/'outputs.json')};all_records=[];maxerr=0.;actual_count=0
    for task in read(run/'tasks.json'):
        tid=task['task_id'];assert len(task['support_image_keys'])==25 and sha(task['teacher']['path'])==task['teacher']['sha256']
        with np.load(task['teacher']['path']) as z:teacher0=z['original'];teacherv=z['changed']
        out=outputs[tid];assert sha(run/out['path'])==out['sha256']
        with np.load(run/out['path']) as z:cached={k:z[k] for k in z.files}
        records=[]
        for i in range(25):
            y=i//5;f=i%5;q0=probs(teacher0[f,i]);anchor=[.5*int(c==y)+.5*q0[c] for c in range(5)];orig_margin=float(teacher0[f,i,y])-max(float(teacher0[f,i,c]) for c in range(5) if c!=y)
            for v in range(2):
                qv=probs(teacherv[f,i,v]);p=[.5*int(c==y)+.5*qv[c] for c in range(5)]
                # Independent route: log-prob changes equal raw-logit changes modulo a constant.
                raw=[math.log(anchor[c])+float(teacherv[f,i,v,c])-float(teacher0[f,i,c]) for c in range(5)];l=probs(raw)
                for key,expected in [('probability',p),('log_score',l),('teacher_changed',qv)]:
                    err=max(abs(float(cached[key][i,v,c])-expected[c]) for c in range(5));maxerr=max(maxerr,err);assert err<2e-13
                margin=float(teacherv[f,i,v,y])-max(float(teacherv[f,i,v,c]) for c in range(5) if c!=y)
                r=dict(task_id=tid,dataset=task['dataset'],view=v,teacher_original_correct=int(np.argmax(q0))==y,
                    probability_extension_label_changes=int(np.argmax(p))!=y,log_score_extension_label_changes=int(np.argmax(l))!=y,
                    probability_extension_below_half=p[y]<.5-1e-12,log_score_extension_below_half=l[y]<.5-1e-12,
                    teacher_changed_label_mismatches=int(np.argmax(qv))!=y,teacher_positive_gold_margin_drop=orig_margin-margin>1e-10,
                    mean_probability_gold=p[y],mean_log_score_gold=l[y],mean_total_variation=.5*sum(abs(a-b) for a,b in zip(p,l)),mean_teacher_gold_probability_drop=q0[y]-qv[y],mean_teacher_gold_logmargin_drop=orig_margin-margin)
                assert p[y]>.5 and not r['probability_extension_label_changes'];records.append(r)
        for name,subset in [('all',records),('teacher_original_correct',[r for r in records if r['teacher_original_correct']])]:
            verify(stat(subset),byid[tid]['strata'][name])
            for v,view in enumerate(['high','low']):verify(stat([r for r in subset if r['view']==v]),byid[tid]['views'][view][name])
        for c,item in task['models'].items():
            assert sha(item['path'])==item['sha256']
            with np.load(item['path']) as z:original=z['original'][:25];changed=z['changed'][:25]
            original_correct=0;changed_mismatch=0;belowhalf=0;gold=[]
            for i in range(25):
                y=i//5;p0=probs(original[i]);original_correct+=int(np.argmax(p0))==y
                for v in range(2):
                    p=probs(changed[i,v]);np.testing.assert_allclose(p,cached[c+'__changed'][i,v],atol=1e-14,rtol=0)
                    changed_mismatch+=int(np.argmax(p))!=y;belowhalf+=p[y]<.5-1e-12;gold.append(p[y]);actual_count+=1
            verify(dict(original_correct=original_correct,changed_label_mismatches=changed_mismatch,changed_below_half=belowhalf,mean_changed_label_probability=math.fsum(gold)/50),byid[tid]['actual'][c])
        all_records.extend(records)
    for name,selected in [('all',all_records),('teacher_original_correct',[r for r in all_records if r['teacher_original_correct']])]:
        pooled=stat(selected);expected={k:v for k,v in pooled.items() if not k.startswith('mean_')}
        for key in [k for k in pooled if k.startswith('mean_')]:
            means=[stat([r for r in selected if r['dataset']==d])[key] for d in m['config']['datasets'] if any(r['dataset']==d for r in selected)];expected[key]=math.fsum(means)/len(means)
        verify(expected,summary['totals'][name])
    report=dict(status='passed',support_assignments=200,analytic_view_records=400,actual_model_support_views=actual_count,max_endpoint_error=maxerr,all_counts_and_macro_means_verified=True,
        query_labels_used=False,new_neural_training=0,GPU_seconds=0,CPU_seconds=time.monotonic()-started,command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__))
    write(run/'audit.json',report);m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
