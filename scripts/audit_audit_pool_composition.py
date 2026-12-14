"""Independent archived-prediction, source-identity and risk-count audit."""
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tally(p,y):
    hit=[int(a)==int(b) for a,b in zip(p,y)]
    return dict(n=len(y),correct=sum(hit),class_correct=[sum(v for v,c in zip(hit,y) if c==label) for label in range(5)])


def main():
    start=time.monotonic();run=ROOT/sys.argv[1];reg=read(run/'registration.json');cfg=reg['config'];s=read(run/'summary.json')
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('audit cap')))
    signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_wall_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert reg['input_hashes']=={p:sha(ROOT/p) for p in reg['input_hashes']}
    assert reg['source_hashes']=={p:sha(ROOT/p) for p in reg['source_hashes']}
    assert read(run/'predictions_frozen_before_truth_join.json')['predictions_sha256']==sha(run/'predictions.npz')
    role,full,bc,nq=[ROOT/cfg[k] for k in ['role_run','full_native_run','fold_BC_run','fold_query_run']]
    tasks={t['task_id']:t for t in read(role/'tasks.json')};imgs=read(role/'images.json')
    original={t['task_id']:t for t in read(full/'tasks.json')}
    bm=read(bc/'metadata.json');recs={(r['task_id'],r['fold']):r for stage in ['smoke','full'] for r in bm['stages'][stage]['outputs']}
    nrec={(r['task_id'],r['fold']):r for r in read(nq/'records.json')}
    sy=np.repeat(range(5),5);qy=np.repeat(range(5),15)
    cells=0;independent=0;classes=0;folds=0
    with np.load(run/'predictions.npz') as bank,np.load(nq/'native_score_bank.npz') as ns:
        for r in s['episodes']:
            tid=r['task_id'];t=tasks[tid];ot=original[t['old_task_id']]
            keys=[]
            for p in ['A','B','C']:
                assert ot['supports'][p]==t['reference_supports'][p]
                keys += [f"{t['disk']}:{i}" for cls in ot['supports'][p] for i in cls]
            keys += [f"{t['disk']}:{i}" for cls in ot['query'] for i in cls]
            assert keys==t['all_image_keys'] and len(set(keys))==150
            raw=[{imgs[k]['sha256'] for k in keys[a:b]} for a,b in [(0,25),(25,50),(50,75),(75,150)]]
            assert all(not raw[i]&raw[j] for i in range(4) for j in range(i))
            initial=None
            for p in ['A','B','C']:
                path=full/t['condition_rows'][p]['logits'];assert sha(path)==t['condition_rows'][p]['logits_sha256']
                with np.load(path) as z:
                    pred=np.array([int(np.argmax(v)) for v in z['adapted']])
                    if initial is None:initial=z['initial'].copy()
                    else:assert np.array_equal(initial,z['initial'])
                np.testing.assert_array_equal(pred,bank[tid+'__native5_'+p])
                for g,a,b in [('A',0,25),('B',25,50),('C',50,75),('Q',75,150)]:
                    yy=qy if g=='Q' else sy
                    assert tally(pred[a:b],yy)==r['native5_matrix'][p][g];cells+=1
                    if g!='Q' and g!=p:
                        cell=next(x for x in r['independent_audit_pairs'] if x['training_pool']==p and x['audit_pool']==g)
                        expected=100*(sum(pred[a:b]==sy)/25-sum(pred[75:]==qy)/75)
                        assert abs(cell['audit_minus_query_pp']-expected)<1e-12;independent+=1
            for g,a,b in [('A',0,25),('B',25,50),('C',50,75),('Q',75,150)]:
                assert tally(initial.argmax(-1)[a:b],qy if g=='Q' else sy)==r['initial_pool_counts'][g]
            bcp=[]
            for f in range(5):
                rec=recs[tid,f];assert rec['trained_parameter_hash']==nrec[tid,f]['trained_parameters_hash']
                assert sha(bc/rec['path'])==rec['sha256']
                with np.load(bc/rec['path']) as z:
                    assert np.array_equal(z['held_native'],ns[tid+'__native4_support'][np.arange(5)*5+f])
                    bcp.append(z['BC_native'].argmax(-1))
                folds+=1
            bcp=np.array(bcp);np.testing.assert_array_equal(bcp,bank[tid+'__native4_BC'])
            a4=ns[tid+'__native4_support'].argmax(-1);q4=ns[tid+'__native4_query'].argmax(-1)
            assert tally(a4,sy)==r['native4_pool_counts']['A_OOF']
            assert tally(q4.ravel(),np.tile(qy,5))==r['native4_pool_counts']['Q']
            for name,scores in [('B',bcp[:,:25]),('C',bcp[:,25:])]:assert tally(scores.ravel(),np.tile(sy,5))==r['native4_pool_counts'][name]
            m=r['native4_pool_counts'];qacc=m['Q']['correct']/375
            expected={f'native4_{name}_minus_query_pp':100*(m[name]['correct']/m[name]['n']-qacc) for name in ['A_OOF','B','C']}
            expected['independent_A_minus_query_Bfit_pp']=100*(r['native5_matrix']['B']['A']['correct']/25-r['native5_matrix']['B']['Q']['correct']/75)
            expected['independent_A_minus_query_Cfit_pp']=100*(r['native5_matrix']['C']['A']['correct']/25-r['native5_matrix']['C']['Q']['correct']/75)
            expected['initial_A_minus_query_pp']=100*(r['initial_pool_counts']['A']['correct']/25-r['initial_pool_counts']['Q']['correct']/75)
            for k,v in expected.items():assert abs(r['contrasts'][k]-v)<1e-12
            for cr in [x for x in s['class_records'] if x['task_id']==tid]:
                c=cr['class_position'];assert cr['class_name']==t['class_names'][c]
                assert cr['native4_A_OOF_correct']==int((a4[sy==c]==c).sum())
                assert cr['native4_query_correct']==int((q4[:,qy==c]==c).sum())
                assert cr['native5_independent_A_correct']=={p:r['native5_matrix'][p]['A']['class_correct'][c] for p in ['B','C']}
                assert cr['native5_query_correct']=={p:r['native5_matrix'][p]['Q']['class_correct'][c] for p in ['B','C']};classes+=1
    assert cells==96 and independent==48 and folds==40 and classes==40
    for k,v in s['aggregate_contrasts'].items():assert abs(v-np.mean([r['contrasts'][k] for r in s['episodes']]))<1e-12
    report=dict(status='passed',source_sha256=sha(Path(__file__)),summary_sha256=sha(run/'summary.json'),predictions_sha256=sha(run/'predictions.npz'),
        command=[sys.executable,*sys.argv],input_hashes_verified=len(reg['input_hashes']),native5_function_pool_cells=cells,
        independent_audit_pairs=independent,native4_restored_fold_parity=folds,class_records=classes,raw_SHA_and_key_disjointness_verified=True,
        teacher_fusion_evaluated=False,new_fits=0,GPU_seconds=0,CPU_wall_seconds=time.monotonic()-start,goal_complete=False)
    (run/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
