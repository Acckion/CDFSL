"""Audit response-prediction skill and polar errors from cached outputs only."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import time

import numpy as np
from curate_evidence_response_replication import arrays, probability, read, sha

ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT/'experiments/runs/20261020T235315_646862Z_evidence_response_replication'


def write(p,v):
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run=ROOT/'experiments/runs'/(stamp+'_response_zero_reference');run.mkdir()
    meta=read(PARENT/'metadata.json');assert meta['status']=='completed_audited'
    assert sha(PARENT/'audit.json')==meta['audit_sha256']
    cfg=dict(specific_condition='Measured query response MSE improved versus RAW but single-model classification didnot. The metric still lacks a zero-change reference and a magnitude/direction decomposition.',
        mechanisms=['Responses carry predictive signal beyond an always-zero response.','MSE improves mainly by reducing response magnitude; remaining amplitude or directional mismatch is large.','Response improvements andclassification utility remain different questions.'],
        targeted_action='No method intervention: compare unchanged cached native/RAW/response outputs with zero response under exactly the same targets anddenominator;decompose squared error into nonnegative polar amplitude/direction terms.',
        falsifiers='If response beats zero with adequate precision,the claim that all measured improvement is shrinkage toward nochange is weakened. If zero is better,RAW-relative MSE improvement alone cannot establish calibrated response prediction. This doesnot reject directional information,the broad idea,orimply a realizable invariant student improvesclassification. Wide intervals mean uncertainty.',
        data_role='Posthoc descriptive analysis ofthe same64developmenttasks;original primary accuracy contrasts unchanged. No labels orquery predictions select a method.',
        datasets=['CropDiseases','EuroSAT RGB','ISIC 2018 Task 3','ChestX'],episode_ids=list(range(4,20)),
        statistics=dict(seed=84342,draws=8000,episodes_per_dataset=16,interval=.95,method='Paired episode bootstrap within eachdomain,equalfour-domainmacro;descriptive.'),
        algebra='MSE=teacher_energy+student_energy-2dot; also MSE=mean((norm(s)-norm(r_f))^2+2*(norm(s)*norm(r_f)-dot(s,r_f)))/(10D). Zero response has no defined direction;its angular term vanishes because its magnitude iszero.',
        scope='Zero is an evaluation null predictor,not a trained modeloraccuracy competitor. No query-image adaptation,calibration fit,new teacher/student forwardortraining.',
        budget=dict(CPU_seconds=90,CPU_threads=2,host_GiB=2,GPU_seconds=0,new_fits=0))
    paths=[PARENT/n for n in ['metadata.json','audit.json','tasks.json','summary.json','inputs.json','targets.json','baseline_outputs.json','full_conditions.jsonl']]
    paths += [ROOT/'scripts/curate_evidence_response_replication.py',ROOT/'docs/EXPERIMENT_RULES.md']
    shutil.copyfile(__file__,run/'source.py')
    write(run/'registration.json',dict(status='registered',config=cfg,parent_hashes={str(p):sha(p) for p in paths},source_sha256=sha(Path(__file__)),command=[sys.executable,*sys.argv]))
    print(str(run.relative_to(ROOT)),flush=True)


def analyze(run):
    started=time.monotonic();reg=read(run/'registration.json');cfg=reg['config'];assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('fixed CPU wall cap')))
    signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_seconds'])
    assert sha(Path(__file__))==sha(run/'source.py')==reg['source_sha256']
    for p,h in reg['parent_hashes'].items():assert sha(Path(p))==h
    inputs={x['task_id']:x for x in read(PARENT/'inputs.json')};den=read(PARENT/'targets.json');old=read(PARENT/'summary.json')
    outputs={(x['task_id'],x['condition']):x for x in read(PARENT/'baseline_outputs.json')+[json.loads(l) for l in (PARENT/'full_conditions.jsonl').read_text().splitlines()]}
    scalar_checked=0;max_error=0.;episodes=[]
    for e in old['episodes']:
        tid=e['task_id'];item=inputs[tid];assert sha(PARENT/item['teacher_path'])==item['teacher_sha256']
        t=arrays(PARENT/item['teacher_path']);r=.5*(probability(t['changed'])-probability(t['original'])[:,:,None])
        D=den[tid]['denominator'];metrics={}
        for c in ['native','RAW_full','response']:
            row=outputs[tid,c];assert sha(PARENT/row['output'])==row['output_sha256']
            z=arrays(PARENT/row['output']);s=probability(z['changed'])-probability(z['original'])[:,None]
            metrics[c]={}
            for split in ['support','query']:
                target=r[np.arange(25)%5,np.arange(25)][None] if split=='support' else r[:,25:]
                student=s[:25] if split=='support' else s[25:]
                a=student.reshape(len(student),10);b=target.reshape(len(target),len(student),10)
                ns=np.linalg.norm(a,axis=-1);nt=np.linalg.norm(b,axis=-1)
                dot=np.sum(a[None]*b,axis=-1)
                zero=float(np.mean(b*b)/D);energy=float(np.mean(a*a)/D);cross=float(2*np.mean(a[None]*b)/D)
                error=float(np.mean((a[None]-b)**2)/D)
                amp=float(np.mean((ns[None]-nt)**2)/(10*D))
                angle=float(2*np.mean(ns[None]*nt-dot)/(10*D))
                assert amp>=0 and angle>=-1e-12
                max_error=max(max_error,abs(error-zero-energy+cross),abs(error-amp-angle))
                assert max_error<1e-10
                assert abs(error-e['metrics'][c][split+'_response_MSE'])<1e-10
                # Independent scalar sums,including each actualteacher separately.
                sum_error=sum_amp=sum_angle=0.;count=0
                for f in range(len(b)):
                    for i in range(len(a)):
                        aa=[float(x) for x in a[i]];bb=[float(x) for x in b[f,i]]
                        nn=math.sqrt(sum(x*x for x in aa));mm=math.sqrt(sum(x*x for x in bb));ab=sum(x*y for x,y in zip(aa,bb))
                        sum_error+=sum((x-y)**2 for x,y in zip(aa,bb));sum_amp+=(nn-mm)**2;sum_angle+=2*(nn*mm-ab)
                        count+=1;scalar_checked+=1
                for x,y in [(sum_error/(count*10*D),error),(sum_amp/(count*10*D),amp),(sum_angle/(count*10*D),angle)]:
                    assert abs(x-y)<1e-10
                metrics[c][split]=dict(MSE=error,zero_MSE=zero,student_energy=energy,twice_dot=cross,
                    gain_over_zero=zero-error,amplitude_error=amp,direction_error=angle,
                    RMS_student_over_teacher=math.sqrt(energy/zero) if zero>0 else None)
        episodes.append(dict(task_id=tid,dataset=e['dataset'],episode_id=e['episode_id'],metrics=metrics))
    assert len(episodes)==64
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(16,size=(8000,4,16))
    def matrix(c,split,key):return np.array([[e['metrics'][c][split][key] for e in episodes if e['dataset']==d] for d in cfg['datasets']])
    def stats(v):
        bs=np.stack([v[i,draws[:,i]].mean(1) for i in range(4)]).mean(0)
        domain={d:dict(mean=float(v[i].mean()),CI95=(float(v[i].mean())+np.array([-1,1])*1.96*v[i].std(ddof=1)/4).tolist()) for i,d in enumerate(cfg['datasets'])}
        return dict(mean=float(v.mean()),CI95=np.quantile(bs,[.025,.975]).tolist(),by_dataset=domain)
    result={c:{split:{k:stats(matrix(c,split,k)) for k in episodes[0]['metrics'][c][split]} for split in ['support','query']} for c in ['native','RAW_full','response']}
    contrasts={k:stats(matrix('response','query',k)-matrix('RAW_full','query',k)) for k in ['MSE','amplitude_error','direction_error','student_energy','twice_dot']}
    for p,h in reg['parent_hashes'].items():assert sha(Path(p))==h
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;assert rss<=cfg['budget']['host_GiB']*1024**3
    write(run/'episodes.json',episodes)
    out=dict(status='completed_arithmetic_audited',metrics=result,response_minus_RAW_query=contrasts,config=cfg,parent_hashes=reg['parent_hashes'],
        registration_sha256=sha(run/'registration.json'),source_sha256=reg['source_sha256'],
        audit=dict(status='passed',tasks=64,scalar_image_teacher_cases=scalar_checked,max_identity_error=max_error,old_MSE_reproduced=True,scope='Independent scalar/polar arithmetic;no newencoder/backwardexecution.'),
        resources=dict(CPU_seconds=time.monotonic()-started,peak_host_RSS_bytes=rss,GPU_seconds=0,new_fits=0),
        per_episode_results=dict(path=str((run/'episodes.json').relative_to(ROOT)),sha256=sha(run/'episodes.json')),command=[sys.executable,*sys.argv])
    write(run/'summary.json',out);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({'status':out['status'],'query':{c:{k:v['mean'] for k,v in result[c]['query'].items()} for c in result},'support':{c:{k:v['mean'] for k,v in result[c]['support'].items()} for c in result},'response_minus_RAW_query':contrasts,'audit':out['audit'],'resources':out['resources']},ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    if a.prepare:prepare()
    else:
        assert a.run is not None
        analyze(a.run.resolve())
