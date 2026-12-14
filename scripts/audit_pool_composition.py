"""Native risk under observed audit pools and independently fitted contexts."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from paired_risk_measurement import ROOT,read,write,sha

CONFIG=ROOT/'experiments/configs/audit_pool_composition.json'
POOLS=['A','B','C','Q']


def counts(pred,y):
    return dict(n=len(y),correct=int((pred==y).sum()),class_correct=[int((pred[y==c]==c).sum()) for c in range(5)])


def main():
    start=time.monotonic();cfg=read(CONFIG)
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('CPU cap')))
    signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_main_wall_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='2' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'])
    role,full,bc,nq=[ROOT/cfg[k] for k in ['role_run','full_native_run','fold_BC_run','fold_query_run']]
    tasks=read(role/'tasks.json');original={t['task_id']:t for t in read(full/'tasks.json')}
    native_records={(r['task_id'],r['fold']):r for r in read(nq/'records.json')}
    images=read(role/'images.json');fullimages=read(full/'images.json');bcm=read(bc/'metadata.json')
    records={(r['task_id'],r['fold']):r for stage in ['smoke','full'] for r in bcm['stages'][stage]['outputs']}
    assert len(records)==40
    files=[CONFIG,ROOT/cfg['literature'],role/'tasks.json',role/'images.json',role/'metadata.json',role/'independent_audit.json',
        full/'tasks.json',full/'images.json',full/'metadata.json',bc/'metadata.json',bc/'tasks.json',bc/'independent_audit.json',
        nq/'registration.json',nq/'records.json',nq/'audit.json',nq/'native_score_bank.npz']
    for t in tasks:
        files.extend(full/t['condition_rows'][p]['logits'] for p in POOLS[:3])
        files.extend(bc/records[t['task_id'],f]['path'] for f in range(5))
    pins={str(p.relative_to(ROOT)):sha(p) for p in files}
    # Identity and disjointness preflight before native outcomes are extracted.
    checks=[]
    for t in tasks:
        tid=t['task_id'];old=original[t['old_task_id']]
        assert old['class_ids']==t['assignments']['class_ids']
        expected=[]
        for p in POOLS[:3]:
            assert old['supports'][p]==t['reference_supports'][p]
            expected.extend(f"{t['disk']}:{i}" for group in old['supports'][p] for i in group)
        expected.extend(f"{t['disk']}:{i}" for group in old['query'] for i in group)
        assert expected==t['all_image_keys'] and len(set(expected))==150
        assert all(images[k]['sha256']==fullimages[k]['sha256'] for k in expected)
        sha_sets=[set(images[k]['sha256'] for k in expected[i:j]) for i,j in [(0,25),(25,50),(50,75),(75,150)]]
        assert all(not sha_sets[i]&sha_sets[j] for i in range(4) for j in range(i)),(tid,'raw duplicate across pools')
        for p in POOLS[:3]:assert sha(full/t['condition_rows'][p]['logits'])==t['condition_rows'][p]['logits_sha256']
        checks.append(dict(task_id=tid,keys_exact=True,raw_sha_disjoint=True,class_order_exact=True,
            fit_settings={p:{k:t['condition_rows'][p][k] for k in ['steps','initialization_seed','optimizer_seed','initial_adapters_sha256','trained_adapters_sha256']} for p in POOLS[:3]}))
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_audit_pool_composition')
    run.mkdir();(run/'source').mkdir()
    for p in [Path(__file__).resolve(),ROOT/'scripts/audit_audit_pool_composition.py',ROOT/'scripts/paired_risk_measurement.py',CONFIG,ROOT/cfg['literature']]:shutil.copy2(p,run/'source'/p.name)
    sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),ROOT/'scripts/audit_audit_pool_composition.py',ROOT/'scripts/paired_risk_measurement.py']}
    write(run/'registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),status='registered_before_risk_outcomes',config=cfg,input_hashes=pins,source_hashes=sources,
        command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        python=sys.version,numpy=np.__version__,environment={k:os.environ[k] for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        inherited_provenance=str((role/'metadata.json').relative_to(ROOT)),random_seed=None,preflight=checks,old_data_exposed=True,new_fits=0,GPU_seconds=0))
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--no-ext-diff'],cwd=ROOT))
    bank={}
    with np.load(nq/'native_score_bank.npz') as ns:
        for t in tasks:
            tid=t['task_id'];initial=None
            for p in POOLS[:3]:
                with np.load(full/t['condition_rows'][p]['logits']) as z:
                    assert z['adapted'].shape==(150,5)
                    bank[tid+'__native5_'+p]=z['adapted'].argmax(-1)
                    if initial is None:initial=z['initial'].copy()
                    else:np.testing.assert_array_equal(initial,z['initial'])
            bank[tid+'__initial']=initial.argmax(-1)
            bank[tid+'__native4_support']=ns[tid+'__native4_support'].argmax(-1)
            bank[tid+'__native4_query']=ns[tid+'__native4_query'].argmax(-1)
            bcs=[]
            for fold in range(5):
                r=records[tid,fold];assert sha(bc/r['path'])==r['sha256']
                assert r['trained_parameter_hash']==native_records[tid,fold]['trained_parameters_hash']
                with np.load(bc/r['path']) as z:
                    held=np.arange(5)*5+fold
                    np.testing.assert_array_equal(z['held_native'],ns[tid+'__native4_support'][held])
                    bcs.append(z['BC_native'].argmax(-1))
            bank[tid+'__native4_BC']=np.array(bcs)
    np.savez_compressed(run/'predictions.npz',**bank)
    write(run/'predictions_frozen_before_truth_join.json',dict(predictions_sha256=sha(run/'predictions.npz'),old_outcomes_exposed=True,new_fits=0,query_label_fitting=False))
    rows=[];classrows=[]
    sy=np.repeat(np.arange(5),5);qy=np.repeat(np.arange(5),15)
    for t in tasks:
        tid=t['task_id'];mat={}
        for p in POOLS[:3]:
            pred=bank[tid+'__native5_'+p]
            mat[p]={g:counts(pred[i:j],sy if g!='Q' else qy) for g,i,j in [('A',0,25),('B',25,50),('C',50,75),('Q',75,150)]}
        initial=bank[tid+'__initial'];ini={g:counts(initial[i:j],sy if g!='Q' else qy) for g,i,j in [('A',0,25),('B',25,50),('C',50,75),('Q',75,150)]}
        a4=bank[tid+'__native4_support'];q4=bank[tid+'__native4_query'];bc4=bank[tid+'__native4_BC']
        m4={'A_OOF':counts(a4,sy),'B':counts(bc4[:,:25].ravel(),np.tile(sy,5)),
            'C':counts(bc4[:,25:].ravel(),np.tile(sy,5)),'Q':counts(q4.ravel(),np.tile(qy,5))}
        independent=[]
        for p in POOLS[:3]:
            for g in POOLS[:3]:
                if p==g:continue
                independent.append(dict(training_pool=p,audit_pool=g,audit_correct=mat[p][g]['correct'],audit_n=25,
                    query_correct=mat[p]['Q']['correct'],query_n=75,audit_minus_query_pp=100*(mat[p][g]['correct']/25-mat[p]['Q']['correct']/75)))
        contrast=dict(native4_A_OOF_minus_query_pp=100*(m4['A_OOF']['correct']/25-m4['Q']['correct']/375),
            native4_B_minus_query_pp=100*(m4['B']['correct']/125-m4['Q']['correct']/375),
            native4_C_minus_query_pp=100*(m4['C']['correct']/125-m4['Q']['correct']/375),
            independent_A_minus_query_Bfit_pp=next(r['audit_minus_query_pp'] for r in independent if r['audit_pool']=='A' and r['training_pool']=='B'),
            independent_A_minus_query_Cfit_pp=next(r['audit_minus_query_pp'] for r in independent if r['audit_pool']=='A' and r['training_pool']=='C'),
            initial_A_minus_query_pp=100*(ini['A']['correct']/25-ini['Q']['correct']/75))
        rows.append(dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],native5_matrix=mat,initial_pool_counts=ini,
            native4_pool_counts=m4,independent_audit_pairs=independent,contrasts=contrast))
        for c in range(5):
            classrows.append(dict(task_id=tid,dataset=t['dataset'],class_position=c,class_name=t['class_names'][c],
                native4_A_OOF_correct=m4['A_OOF']['class_correct'][c],native4_A_OOF_n=5,
                native4_query_correct=m4['Q']['class_correct'][c],native4_query_head_assignments=75,
                native5_independent_A_correct={p:mat[p]['A']['class_correct'][c] for p in ['B','C']},
                native5_query_correct={p:mat[p]['Q']['class_correct'][c] for p in ['B','C']}))
    assert pins=={p:sha(ROOT/p) for p in pins}
    rss=int(next(s.split()[1] for s in Path('/proc/self/status').read_text().splitlines() if s.startswith('VmHWM:')))*1024
    assert rss<=cfg['budget']['host_memory_MiB']*1024**2
    summary=dict(status='completed_pending_independent_audit',episodes=rows,class_records=classrows,
        aggregate_contrasts={k:float(np.mean([r['contrasts'][k] for r in rows])) for k in rows[0]['contrasts']},
        resources=dict(CPU_wall_seconds=time.monotonic()-start,peak_host_RSS_bytes=rss,GPU_seconds=0,new_neural_fits=0,new_readout_fits=0),
        teacher_fusion_evaluated=False,query_label_fitting=False,independent_confirmation=False,new_method_claim=False,goal_complete=False)
    write(run/'summary.json',summary)
    print(str(run.relative_to(ROOT)),flush=True)
    for r in rows:print(r['task_id'],json.dumps(dict(contrasts=r['contrasts'],independent_A={p:r['native5_matrix'][p]['A']['correct'] for p in ['B','C']},query={p:r['native5_matrix'][p]['Q']['correct'] for p in ['B','C']})),flush=True)


if __name__=='__main__':main()
