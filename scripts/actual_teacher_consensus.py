"""Actual4shot teacher-family audit of native/student decision discrepancies."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CFG=ROOT/'experiments/configs/actual_teacher_consensus.json'
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
write=lambda p,v:Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
METHODS=['NORM_full','NORM_flat','NORM_permuted','CLIP_KD','RAW_full','RAW_flat']
KINDS=['all_correct','mixed','all_wrong']


def cap(seconds):
    def fail(*_):raise TimeoutError('Registered CPU budget reached')
    signal.signal(signal.SIGALRM,fail);signal.setitimer(signal.ITIMER_REAL,seconds)


def normalize(z):
    a=np.asarray(z,dtype=float);a=a-a.mean(-1,keepdims=True);n=np.linalg.norm(a,axis=-1,keepdims=True)
    return np.divide(a,n,out=np.zeros_like(a),where=n>0)


def smoke():
    arrays=[np.array([[2.,2.,1.,0.,0.],[0.,1.,0.,0.,0.]]) for _ in range(6)]
    assert np.array_equal(np.sum(arrays,axis=0).argmax(-1),np.array([0,1]))
    rng=np.random.default_rng(20261021);z=rng.normal(size=(6,40,5));z[:,:,0]=z.max(2)+1
    assert np.all(np.sum(normalize(z),axis=0).argmax(-1)==0)
    return {'shared_argmax_closure':True,'exact_ties_retained':True,'random_case_seed':20261021}


def summarize(rows):
    out={'n':len(rows),'native_correct':sum(r['native_correct'] for r in rows),'groups':{},'methods':{}}
    for good in [True,False]:
        for kind in KINDS:
            rr=[r for r in rows if r['native_correct']==good and r['teacher_kind']==kind]
            out['groups'][('N_correct' if good else 'N_wrong')+'__T_'+kind]={'n':len(rr),'student_correct':{k:sum(r['student_correct'][k] for r in rr) for k in METHODS}}
    assert sum(g['n'] for g in out['groups'].values())==len(rows)
    for k in METHODS:
        correct=sum(r['student_correct'][k] for r in rows)
        breaks=sum(r['native_correct'] and not r['student_correct'][k] for r in rows)
        rescues=sum(not r['native_correct'] and r['student_correct'][k] for r in rows)
        assert correct-out['native_correct']==rescues-breaks
        cr=[r for r in rows if r['consensus'] and r['native_correct']]
        cw=[r for r in rows if r['consensus'] and not r['native_correct']]
        old=[r for r in rows if r['native_correct'] and r['full5_teacher_correct'] and not r['student_correct'][k]]
        margins=[r['departure_margins'][k] for r in cr if k in r['departure_margins']]
        out['methods'][k]={'correct':correct,'rescued':rescues,'broken':breaks,
            'right_consensus_n':len(cr),'right_consensus_departures':sum(r['students'][k]!=r['native'] for r in cr),
            'wrong_consensus_n':len(cw),'wrong_consensus_departures':sum(r['students'][k]!=r['native'] for r in cw),
            'wrong_consensus_corrected':sum(r['student_correct'][k] for r in cw),
            'possible_wrong_teacher_winner_matches':sum(r['possible_wrong_teacher_match'][k] for r in rows),
            'old_full5_both_correct_breaks':len(old),'old_breaks_actual_family_partition':{kind:sum(r['teacher_kind']==kind for r in old) for kind in KINDS},
            'right_consensus_margin_bounds':{'n':len(margins),
                'native_min':min((v['native'] for v in margins),default=None),
                'teacher_min':min((v['teacher_min'] for v in margins),default=None),
                'student_min':min((v['student'] for v in margins),default=None),
                'student_max':max((v['student'] for v in margins),default=None),
                'student_exact_zero':sum(v['student']==0 for v in margins)}}
    return out


def run():
    start=time.monotonic();cfg=read(CFG);cap(cfg['budget']['CPU_prepare_seconds']+cfg['budget']['CPU_analysis_seconds'])
    sm=smoke();teacher=ROOT/cfg['teacher_run'];student=ROOT/cfg['student_run']
    tm,km=read(teacher/'metadata.json'),read(student/'metadata.json')
    assert tm['status']==km['status']=='completed_audited'
    assert read(teacher/'audit.json')['status']==read(student/'audit.json')['status']=='passed'
    tasks=read(teacher/'tasks.json');other={t['task_id']:t for t in read(student/'tasks.json')};assert len(tasks)==72
    outputs={r['task_id']:r for r in read(student/'outputs.json')}
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_actual_teacher_consensus');run.mkdir()
    pins={}
    def pin(path,expected=None):
        path=Path(path).resolve();h=sha(path)
        if expected is not None:assert h==expected,str(path)
        pins[str(path)]=h
    for parent in [teacher,student]:
        for name in ['metadata.json','audit.json','tasks.json','summary.json']:pin(parent/name)
    pin(student/'outputs.json');pin(teacher/'inputs.json')
    files=['scripts/actual_teacher_consensus.py',str(CFG.relative_to(ROOT)),
           'docs/literature/native_consensus_transfer_20261021.json','docs/EXPERIMENT_RULES.md']
    for path in files:
        pin(ROOT/path);dest=run/'source'/path;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/path,dest)
    for t in tasks:
        assert t['assignments']==other[t['task_id']]['assignments'] and t['image_keys']==other[t['task_id']]['image_keys']
        tid=t['task_id'];pin(teacher/'scores'/(tid+'.npz'),tm['artifacts']['scores/'+tid+'.npz'])
        pin(student/outputs[tid]['path'],outputs[tid]['sha256'])
    write(run/'tasks.json',tasks)
    meta={'status':'prepared_before_new_consensus_counts','config':cfg,'pins':pins,'smoke':sm,'command':sys.argv,
          'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          'python':sys.version,'numpy':np.__version__,'GPU_seconds':0,'new_neural_fits':0,
          'environment':{k:__import__('os').environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
          'parent_data_provenance':tm['source_provenance'],'weights_sha256':tm['weights_sha256'],
          'teacher_revision':tm['teacher_revision'],'teacher_model_manifest_sha256':tm['teacher_model_manifest_sha256'],
          'CPU_prepare_seconds':time.monotonic()-start}
    (run/'git.diff').write_bytes(subprocess.check_output(['git','diff','HEAD'],cwd=ROOT))
    (run/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    write(run/'metadata.json',meta);began=time.monotonic();cap(cfg['budget']['CPU_analysis_seconds'])
    rows=[];closure=0;maximum_full5_error=0.
    for task in tasks:
        tid=task['task_id']
        with np.load(teacher/'scores'/(tid+'.npz'),allow_pickle=False) as z:tf=z['folds4'][:,25:].copy();full=z['full5'][25:].copy()
        with np.load(student/outputs[tid]['path'],allow_pickle=False) as z:logits={k:z[k].copy() for k in ['joint','teacher']+METHODS}
        assert tf.shape==(5,75,5) and all(x.shape==(75,5) for x in logits.values())
        err=float(abs(full-logits['teacher']).max());maximum_full5_error=max(maximum_full5_error,err);assert err<3e-12
        n=logits['joint'].argmax(-1);tp=tf.argmax(-1);lab=np.arange(75)//15
        shared=np.all(tp==n[None],axis=0)
        combined=(normalize(logits['joint'])+normalize(tf).sum(0))/6
        closure+=int(np.count_nonzero(combined.argmax(-1)[shared]!=n[shared]))
        for i in range(75):
            tc=tp[:,i]==lab[i];kind='all_correct' if tc.all() else 'all_wrong' if not tc.any() else 'mixed'
            students={k:int(logits[k][i].argmax()) for k in METHODS};wrong=set(int(v) for v in tp[:,i] if v!=lab[i])
            margins={}
            for k,v in students.items():
                if shared[i] and n[i]==lab[i] and v!=n[i]:
                    a=float(logits['joint'][i,int(n[i])])-float(logits['joint'][i,v])
                    b=float(np.min(tf[:,i,int(n[i])]-tf[:,i,v]));c=float(logits[k][i,int(n[i])])-float(logits[k][i,v])
                    assert a>=0 and b>=0 and c<=0
                    margins[k]={'native':a,'teacher_min':b,'student':c}
            rows.append({'task_id':tid,'dataset':task['dataset'],'episode_id':task['episode_id'],'query_position':i,
                         'image_key':task['image_keys'][25+i],'label':int(lab[i]),'native':int(n[i]),'native_correct':bool(n[i]==lab[i]),
                         'teachers':tp[:,i].tolist(),'teacher_kind':kind,'consensus':bool(shared[i]),
                         'full5_teacher_correct':bool(full[i].argmax()==lab[i]),'students':students,
                         'student_correct':{k:bool(v==lab[i]) for k,v in students.items()},
                         'possible_wrong_teacher_match':{k:bool(n[i]==lab[i] and v!=lab[i] and v in wrong) for k,v in students.items()},
                         'departure_margins':margins})
    assert len(rows)==5400 and closure==0
    episodes=[{'task_id':t['task_id'],'dataset':t['dataset'],'summary':summarize([r for r in rows if r['task_id']==t['task_id']])} for t in tasks]
    result={'status':'completed_pending_independent_audit','run':str(run.relative_to(ROOT)),'summary':summarize(rows),
            'by_dataset':{d:summarize([r for r in rows if r['dataset']==d]) for d in cfg['datasets']},'episodes':episodes,
            'unique_query_image_keys':len({r['image_key'] for r in rows}),'closure_violations':closure,
            'full5_reference_max_error':maximum_full5_error,'GPU_seconds':0}
    write(run/'results.json',result);(run/'per_query.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    meta.update(status='analyzed_pending_independent_audit',CPU_analysis_seconds=time.monotonic()-began);write(run/'metadata.json',meta)
    print(json.dumps({'run':str(run.relative_to(ROOT)),'status':meta['status'],'CPU_analysis_seconds':meta['CPU_analysis_seconds'],
                      'summary':{k:{v:result['summary']['methods'][k][v] for v in ['right_consensus_n','right_consensus_departures','wrong_consensus_n','wrong_consensus_corrected','old_full5_both_correct_breaks','old_breaks_actual_family_partition']} for k in METHODS}},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['run']);a=p.parse_args();run()
