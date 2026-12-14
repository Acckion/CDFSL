"""Independent SVD teacher replay, scalar decisions and vectorized cohort accounting."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
METHODS=['NORM_full','NORM_flat','NORM_permuted','CLIP_KD','RAW_full','RAW_flat']
KINDS=['all_correct','mixed','all_wrong']
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def close(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:close(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):close(x,y)
    elif isinstance(a,float):assert abs(a-b)<1e-11,(a,b)
    else:assert a==b,(a,b)


def primal(raw,train):
    x=np.array(raw,dtype=float,copy=True);x/=np.sqrt(np.einsum('ij,ij->i',x,x))[:,None]
    mu=np.sum(x[train],axis=0)/len(train);s=x[train]-mu;scale=np.sqrt(np.einsum('ij,ij->',s,s)/len(train))
    s/=scale;u,d,vt=np.linalg.svd(s,full_matrices=False)
    y=np.array([[float(c==i//5)-.2 for c in range(5)] for i in train])
    w=vt.T@((d/(d*d+len(train)/25))[:,None]*(u.T@y))
    return ((x-mu)/scale)@w+.2


def summary(rows):
    lab=np.array([r['label'] for r in rows]);nat=np.array([r['native'] for r in rows]);nc=nat==lab
    teachers=np.array([r['teachers'] for r in rows]);tc=teachers==lab[:,None]
    kinds=np.where(tc.all(1),'all_correct',np.where(tc.any(1),'mixed','all_wrong'))
    cons=np.all(teachers==nat[:,None],axis=1);old=np.array([r['full5_teacher_correct'] for r in rows])
    out={'n':len(rows),'native_correct':int(nc.sum()),'groups':{},'methods':{}}
    students={k:np.array([r['students'][k] for r in rows]) for k in METHODS}
    for good in [True,False]:
        for kind in KINDS:
            mask=(nc==good)&(kinds==kind)
            out['groups'][('N_correct' if good else 'N_wrong')+'__T_'+kind]={'n':int(mask.sum()),'student_correct':{k:int(np.count_nonzero(mask&(v==lab))) for k,v in students.items()}}
    for k,s in students.items():
        sc=s==lab;cr=cons&nc;cw=cons&~nc;oldmask=nc&old&~sc
        mm=[r['departure_margins'][k] for r in rows if k in r['departure_margins']]
        match=np.any((teachers==s[:,None])&(teachers!=lab[:,None]),axis=1)&nc&~sc
        out['methods'][k]={'correct':int(sc.sum()),'rescued':int(np.count_nonzero(sc&~nc)),'broken':int(np.count_nonzero(~sc&nc)),
            'right_consensus_n':int(cr.sum()),'right_consensus_departures':int(np.count_nonzero(cr&(s!=nat))),
            'wrong_consensus_n':int(cw.sum()),'wrong_consensus_departures':int(np.count_nonzero(cw&(s!=nat))),
            'wrong_consensus_corrected':int(np.count_nonzero(cw&sc)),
            'possible_wrong_teacher_winner_matches':int(match.sum()),'old_full5_both_correct_breaks':int(oldmask.sum()),
            'old_breaks_actual_family_partition':{kind:int(np.count_nonzero(oldmask&(kinds==kind))) for kind in KINDS},
            'right_consensus_margin_bounds':{'n':len(mm),'native_min':min((v['native'] for v in mm),default=None),
                'teacher_min':min((v['teacher_min'] for v in mm),default=None),'student_min':min((v['student'] for v in mm),default=None),
                'student_max':max((v['student'] for v in mm),default=None),'student_exact_zero':sum(v['student']==0 for v in mm)}}
    return out


def main():
    start=time.monotonic();ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);args=ap.parse_args();run=args.run.resolve()
    m=read(run/'metadata.json');cfg=m['config']
    def fail(*_):raise TimeoutError('Registered120second CPU audit limit')
    signal.signal(signal.SIGALRM,fail);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_seconds'])
    for path,h in m['pins'].items():assert sha(path)==h,path
    teacher=ROOT/cfg['teacher_run'];student=ROOT/cfg['student_run'];tm=read(teacher/'metadata.json')
    inputs={r['task_id']:r for r in read(teacher/'inputs.json')}
    features={r['task_id']:r for r in read(ROOT/tm['config']['feature_run']/'feature_records.json')}
    outputs={r['task_id']:r for r in read(student/'outputs.json')}
    tasks=read(run/'tasks.json');assert tasks==read(teacher/'tasks.json')
    result=read(run/'results.json');records=[json.loads(s) for s in (run/'per_query.jsonl').read_text().splitlines()]
    rows={(r['task_id'],r['query_position']):r for r in records};assert len(rows)==len(records)==5400
    maxerror=0.;heads=0;closure=0
    for task in tasks:
        tid=task['task_id'];path=Path(inputs[tid]['features']);assert sha(path)==features[tid]['sha256']
        with np.load(path,allow_pickle=False) as z:x=z['V'].copy()
        full=primal(x,list(range(25)))
        folds=np.array([primal(x,[i for i in range(25) if i%5!=k]) for k in range(5)]);heads+=6
        with np.load(teacher/'scores'/(tid+'.npz'),allow_pickle=False) as z:
            maxerror=max(maxerror,float(abs(full-z['full5']).max()),float(abs(folds-z['folds4']).max()))
            np.testing.assert_allclose(full,z['full5'],atol=3e-12,rtol=0)
            np.testing.assert_allclose(folds,z['folds4'],atol=3e-12,rtol=0)
            np.testing.assert_array_equal(folds.argmax(-1),z['folds4'].argmax(-1))
            # Margins must use the sealed exact functions, rather than rounding the independent replay.
            actual=z['folds4'][:,25:].copy();full_exact=z['full5'][25:].copy()
        with np.load(student/outputs[tid]['path'],allow_pickle=False) as z:logits={k:z[k].copy() for k in ['joint','teacher']+METHODS}
        for i in range(75):
            r=rows[tid,i];y=i//15;native=int(max(range(5),key=lambda c:float(logits['joint'][i,c])))
            teachers=[int(max(range(5),key=lambda c:float(actual[k,i,c]))) for k in range(5)]
            correct=sum(v==y for v in teachers);kind='all_correct' if correct==5 else 'all_wrong' if correct==0 else 'mixed'
            students={k:int(max(range(5),key=lambda c:float(logits[k][i,c]))) for k in METHODS}
            assert r['label']==y and r['image_key']==task['image_keys'][25+i]
            close(r['native'],native);close(r['teachers'],teachers);close(r['students'],students)
            close(r['native_correct'],native==y);close(r['teacher_kind'],kind);close(r['consensus'],all(v==native for v in teachers))
            close(r['student_correct'],{k:v==y for k,v in students.items()})
            close(r['full5_teacher_correct'],int(full_exact[i].argmax())==y)
            close(r['possible_wrong_teacher_match'],{k:native==y and v!=y and v in teachers for k,v in students.items()})
            expected={}
            if all(v==native for v in teachers) and native==y:
                for k,j in students.items():
                    if j!=native:
                        expected[k]={'native':float(logits['joint'][i,y])-float(logits['joint'][i,j]),
                                     'teacher_min':min(float(actual[f,i,y])-float(actual[f,i,j]) for f in range(5)),
                                     'student':float(logits[k][i,y])-float(logits[k][i,j])}
            close(r['departure_margins'],expected)
            if all(v==native for v in teachers):
                vectors=[np.array(logits['joint'][i],dtype=float)]+[actual[k,i].copy() for k in range(5)]
                centered=[v-v.mean() for v in vectors];combined=sum(v/np.linalg.norm(v) for v in centered)
                closure+=int(combined.argmax()!=native)
    close(summary(records),result['summary'])
    for d,val in result['by_dataset'].items():close(summary([r for r in records if r['dataset']==d]),val)
    for ep in result['episodes']:close(summary([r for r in records if r['task_id']==ep['task_id']]),ep['summary'])
    assert heads==432 and closure==result['closure_violations']==0
    audit={'status':'passed','command':sys.argv,'auditor_sha256':sha(Path(__file__)),'teacher_SVD_heads':heads,
           'teacher_score_max_error':maxerror,'all5400query_predictions_groups_counts_and_margins_verified':True,
           'shared_argmax_closure_violations':closure,'results_sha256':sha(run/'results.json'),
           'per_query_sha256':sha(run/'per_query.jsonl'),'GPU_seconds':0,'CPU_seconds':time.monotonic()-start}
    (run/'independent_audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit))


if __name__=='__main__':main()
