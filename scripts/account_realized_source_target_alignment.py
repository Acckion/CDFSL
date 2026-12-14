"""Count loss components in archived source readouts; no fit or new readout."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT/'experiments/runs/20261025T040249_017306Z_source_independent_support_control'
PERMUTED=ROOT/'experiments/runs/20261025T054134_079082Z_source_non_target_identity_control'
X='raw_ce_kd_independent_crossed'
P='raw_ce_kd_independent_crossed_permuted_non_target'
N='ce_independent_labels'
NAMES=[X,P,N]


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,o):
    with Path(p).open('x') as f:json.dump(o,f,ensure_ascii=False,indent=2);f.write('\n')


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    a=read(PERMUTED/'analysis.json');reg=read(PERMUTED/'registration.json')
    assert sha(PERMUTED/'source_A_scores.npy')==a['source_A_scores_sha256']
    assert sha(PERMUTED/'non_target_assignments.npz')==reg['manifest_hashes']['non_target_assignments.npz']
    inputs=[PERMUTED/n for n in ['analysis.json','curation.json','source_A_scores.npy','non_target_assignments.npz']]+[PARENT/'seen_comparison_scores.npz',PARENT/'source_original_schedule.npz']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_target_alignment_accounting')
    run.mkdir();shutil.copy2(__file__,run/'source.py')
    write(run/'registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        input_hashes={str(p):sha(p) for p in inputs},script_sha256=sha(__file__),
        command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        scope='All12800previouslycached source-A query allocations,all512episodes,all64sourceclasses,allthreeX/P/Nbanks. Original/permuted/conditionalmean targets. No recomputed classifier or neural forward.',
        identity='KL(q_real||p)=KL(qbar||p)+H(qbar)-H(q_real)-dot(q_real-qbar,logp);sameforq_perm.',
        observed_metrics=['shared_mean_target_KL','original_class_assignment_alignment','realized_permutation_alignment','shared_entropy_gap','raw8_CE','source_correct_count'],
        boundaries=['Finaldeployedsourcefeatureswithcachedridgehead,notexactFP32trainingstates.','Raw8readoutforNisacommonprobe,notitsnormalized4trainingobjective.','CurrentPdependsonitsoriginalpermutations;zeroexpectationoverFRESHpermutationsdoesnotmakecurrentalignmentanunbiasedtest.','Alignmentdoesnotestablishmemorizationharm,gradientcause,ornovelimagebenefit.'],
        budget=dict(CPU_wall_seconds=60,host_RSS_MiB=128,GPU_seconds=0),
        posthoc=True,no_new_hypothesis_tests=True,no_CI_or_threshold_search=True,
        new_neural_fits=0,new_readouts=0,new_model_forwards=0,goal_complete=False))
    print(str(run.relative_to(ROOT)),flush=True)


def account(run):
    start=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('60sCPUcap')))
    signal.setitimer(signal.ITIMER_REAL,60)
    reg=read(run/'registration.json');assert sha(__file__)==reg['script_sha256']==sha(run/'source.py')
    for p,h in reg['input_hashes'].items():assert sha(p)==h,p
    with np.load(PERMUTED/'non_target_assignments.npz') as z:
        d=z['original_directions'].copy();dp=z['permuted_directions'].copy();idx=z['coordinate_indices'].copy();frames=z['frames'].copy()
    np.testing.assert_array_equal(np.take_along_axis(d,idx,2),dp)
    pos=2*np.arange(512)+(frames.reshape(512,2)!=0).argmin(1);assert np.all(frames[pos]==0)
    raw=4*d[pos].reshape(-1,5).astype(float);raw-=raw.max(1,keepdims=True);q=np.exp(raw);q/=q.sum(1,keepdims=True)
    qp=np.take_along_axis(q,idx[pos].reshape(-1,5),1)
    y=np.tile(np.repeat(np.arange(5),5),512);row=np.arange(12800);qy=q[row,y]
    bar=np.repeat(((1-qy)/4)[:,None],5,axis=1);bar[row,y]=qy
    np.testing.assert_array_equal(qp[row,y],qy)
    np.testing.assert_allclose(qp.sum(1),1,atol=1e-14,rtol=0)
    hq=-(q*np.log(q)).sum(1);hb=-(bar*np.log(bar)).sum(1);gap=hb-hq
    with np.load(PARENT/'seen_comparison_scores.npz') as z:banks={n:z[n].copy() for n in [X,N]}
    banks[P]=np.load(PERMUTED/'source_A_scores.npy')
    with np.load(PARENT/'source_original_schedule.npz') as z:
        query_ids=z['indices'][:,25:].copy();classes=z['classes'].copy()
    assert query_ids.shape==(512,25) and classes.shape==(512,5)
    global_class=np.repeat(classes,5,axis=1).reshape(-1)
    old=read(PERMUTED/'analysis.json')['source_A_acquisition'];summary={};episode_rows=[];class_rows=[];max_identity_error=0.;max_scalar_error=0.
    for n in NAMES:
        score=banks[n].reshape(-1,5);assert score.shape==(12800,5)
        z=8*score;z-=z.max(1,keepdims=True);lp=z-np.log(np.exp(z).sum(1,keepdims=True))
        kr=(q*(np.log(q)-lp)).sum(1);kp=(qp*(np.log(qp)-lp)).sum(1);ku=(bar*(np.log(bar)-lp)).sum(1)
        ar=((q-bar)*lp).sum(1);ap=((qp-bar)*lp).sum(1);ce=-lp[row,y]
        max_identity_error=max(max_identity_error,float(np.abs(kr-(ku+gap-ar)).max()),float(np.abs(kp-(ku+gap-ap)).max()))
        assert abs(kr.mean()-old[n]['references']['real_crossed_for_student_A']['full_KL'])<1e-12
        assert abs(kp.mean()-old[n]['references']['permuted_crossed_for_student_A']['full_KL'])<1e-12
        good=score.argmax(1)==y;assert int(good.sum())==old[n]['source_A_correct']
        values={'shared_mean_target_KL':ku,'original_KL':kr,'permuted_KL':kp,'original_alignment':ar,'permuted_alignment':ap,'raw8_CE':ce,'correct':good.astype(int)}
        result={k:float(v.mean()) for k,v in values.items() if k!='correct'};result['source_correct']=int(good.sum());summary[n]=result
        # Independently sum the terms as scalar Python arithmetic.
        scalar_real=math.fsum(math.fsum(float(q[i,j])*(math.log(float(q[i,j]))-float(lp[i,j])) for j in range(5)) for i in range(12800))/12800
        scalar_perm_alignment=math.fsum(math.fsum((float(qp[i,j])-float(bar[i,j]))*float(lp[i,j]) for j in range(5)) for i in range(12800))/12800
        max_scalar_error=max(max_scalar_error,abs(scalar_real-result['original_KL']),abs(scalar_perm_alignment-result['permuted_alignment']))
        for i in range(512):
            sl=slice(25*i,25*(i+1));episode_rows.append([i,n,*[float(values[k][sl].mean()) for k in values]])
        for cl in sorted(set(global_class.tolist())):
            ix=global_class==cl;class_rows.append([cl,n,int(ix.sum()),*[float(values[k][ix].mean()) for k in values]])
    assert max_identity_error<1e-12 and max_scalar_error<1e-12
    artifacts={};keys=list(values)
    for name,header,rows in [('per_episode.tsv',['episode','condition',*keys],episode_rows),('per_class.tsv',['class_id','condition','query_allocations',*keys],class_rows)]:
        with (run/name).open('x',newline='') as f:w=csv.writer(f,delimiter='\t');w.writerow(header);w.writerows(rows)
        artifacts[name]=dict(rows=len(rows),sha256=sha(run/name))
    peak=int(next(x for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmHWM:')).split()[1])/1024
    elapsed=time.monotonic()-start;assert elapsed<=60 and peak<=128 and 'torch' not in sys.modules
    result=dict(status='completed_scalar_replayed_existing_source_alignment_accounting',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)),query_allocations=12800,unique_source_query_images=int(len(np.unique(query_ids))),
        source_episodes=512,source_classes=int(len(np.unique(global_class))),shared_entropy_gap_nats=float(gap.mean()),
        summary=summary,max_loss_identity_error=max_identity_error,max_independent_scalar_error=max_scalar_error,
        artifacts=artifacts,input_hashes=reg['input_hashes'],script_sha256=sha(__file__),
        environment=dict(Python=sys.version,numpy=np.__version__,CUDA_VISIBLE_DEVICES='',torch_imported=False),
        CPU_wall_seconds=elapsed,peak_host_RSS_MiB=peak,boundaries=reg['boundaries'],posthoc=True,
        new_neural_fits=0,new_model_forwards=0,new_readouts=0,GPU_seconds=0,
        independent_confirmation=False,new_method_claim=False,causal_mechanism_identified=False,goal_complete=False)
    write(run/'accounting.json',result);write(ROOT/'experiments/results/realized_source_target_alignment_20261026.json',result)
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','account']);p.add_argument('--run');a=p.parse_args()
    if a.stage=='prepare':prepare()
    else:account(ROOT/a.run)
