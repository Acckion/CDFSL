"""Reconcile a missed existing seed control; cached scores only, no model execution."""
import argparse
import datetime
import hashlib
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

ROOT = Path(__file__).resolve().parents[1]
CURRENT = ROOT/'experiments/runs/20261020T235315_646862Z_evidence_response_replication'
SEED = ROOT/'experiments/runs/20261020T075310_328379Z_kd_seed_ensemble_control'


def read(p):
    return json.loads(p.read_text())


def write(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2)+'\n')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def arrays(p):
    with np.load(p) as z:
        return {k:z[k] for k in z.files}


def rows(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run = ROOT/'experiments/runs'/(stamp+'_response_seed_cache64')
    run.mkdir()
    paths = [CURRENT/n for n in ['metadata.json','audit.json','tasks.json','summary.json','inputs.json','full_conditions.jsonl','baseline_outputs.json']]
    paths += [SEED/n for n in ['metadata.json','audit.json','tasks.json','episodes.json','score_inputs.json','full_conditions.jsonl','fusion_records.json']]
    paths += [ROOT/'experiments/results/evidence_response_replication_20261021.json',ROOT/'docs/EXPERIMENT_RULES.md']
    for p in [CURRENT, SEED]:
        m = read(p/'metadata.json')
        assert m['status']=='completed_audited' and read(p/'audit.json')['status']=='passed'
        assert sha(p/'audit.json')==m['audit_sha256']
    cfg = dict(question='On the identical64tasks,does native+response add classification utility beyond the existing fixed seed ensemble,andhowdo corrections/regressions differ?',
               specific_failure='Partial response transfer withno single-model native gain;ordinary seed-control availability was overlooked in the prior report.',
               competing_explanations=['Extra-function diversity can explain the observed fusion gain.','Teacher-conditioned training supplies complementary decisions beyond the one fixed native seed control.','Negative flips neednot be teacher-specific;compare with ordinary seed variability.'],
               targeted_action='Reuse previously trained seed+104729 models andtheexact fixedcenteredL2equal fusion. Verify all64assignments,original native andRAW scores bitexact;no reruns,seed/weightselection ornewloss.',
               falsifiers='A precise practically small difference weakens uniqueutility versus thiscontrol;awideinterval is insufficient. Additional rescues accompaniedbyadditional breaks do notidentify acquisitionorforgetting asunique causes. Neither outcome adjudicates allseeds orallKD.',
               data_role='Posthoc development-cache reconciliation. Old72task aggregate,oneCropDiseasesep04 countandcurrent64outcomes already inspected. This isnot fresh preregistration orindependentconfirmation.',
               datasets=['CropDiseases','EuroSAT RGB','ISIC 2018 Task 3','ChestX'],episode_ids=list(range(4,20)),
               seed_shift=104729,bootstrap_seed=84342,bootstrap_samples=8000,interval_level=.95,
               statistics_scope='Allcontrast intervals descriptive paired episodebootstraps within4domains,16episodes/domain,equalmacro. Original response primary contrasts remain unchanged.',
               CPU_wall_cap_seconds=120,CPU_threads=2,host_memory_GiB=2,GPU_seconds=0,new_fits=0)
    shutil.copyfile(__file__,run/'source.py')
    write(run/'registration.json',dict(status='registered',UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),config=cfg,
          parent_hashes={str(p):sha(p) for p in paths},source_sha256=sha(Path(__file__)),prepare_command=[sys.executable,*sys.argv]))
    print(str(run.relative_to(ROOT)),flush=True)


def analyze(run):
    started=time.monotonic();reg=read(run/'registration.json');cfg=reg['config']
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('fixed CPU analysis cap')))
    signal.setitimer(signal.ITIMER_REAL,cfg['CPU_wall_cap_seconds'])
    assert sha(Path(__file__))==sha(run/'source.py')==reg['source_sha256']
    for p,h in reg['parent_hashes'].items():assert sha(Path(p))==h
    oldmeta=read(SEED/'metadata.json');assert oldmeta['config']['seed_shift']==cfg['seed_shift']
    tasks=read(CURRENT/'tasks.json');oldtasks={t['task_id']:t for t in read(SEED/'tasks.json')}
    inp={t['task_id']:t for t in read(CURRENT/'inputs.json')}
    oldinput=read(SEED/'score_inputs.json');oldresult={e['task_id']:e for e in read(SEED/'episodes.json')}
    seedrows={r['task_id']:r for r in rows(SEED/'full_conditions.jsonl')}
    currentrows={(r['task_id'],r['condition']):r for r in rows(CURRENT/'full_conditions.jsonl')+read(CURRENT/'baseline_outputs.json')}
    truth=np.repeat(np.arange(5),15);episodes=[];predictions_checked=0;max_score_error=0.
    def unit(z):
        a=z.astype(float)-z.astype(float).mean(axis=-1,keepdims=True)
        norm=np.linalg.norm(a,axis=-1,keepdims=True);assert np.all(norm>1e-12)
        return a/norm
    def scalar_unit(z):
        mean=sum(float(x) for x in z)/5
        a=[float(x)-mean for x in z];norm=math.sqrt(sum(x*x for x in a))
        assert norm>1e-12
        return [x/norm for x in a]
    for task in tasks:
        tid=task['task_id'];other=oldtasks[tid]
        for k in ['dataset','episode_id','assignments','class_names','initialization_seed','optimizer_seed','image_keys']:
            assert task[k]==other[k],(tid,k)
        for k in ['initial_adapters_sha256','trained_adapters_sha256']:
            assert task['cached'][k]==other['cached'][k],(tid,k)
        native={}
        for c in ['native','RAW_full','response']:
            row=currentrows[tid,c];assert sha(CURRENT/row['output'])==row['output_sha256']
            z=arrays(CURRENT/row['output'])['original'];assert z.shape==(100,5)
            native[c]=z[25:].astype(float)
        oldpath=ROOT/oldmeta['config']['score_run']/oldinput[tid]['path']
        assert sha(oldpath)==oldinput[tid]['sha256'];old=arrays(oldpath)
        np.testing.assert_array_equal(native['native'],old['joint'])
        np.testing.assert_array_equal(native['RAW_full'],old['RAW_full'])
        row=seedrows[tid]
        for k in ['initialization_seed','optimizer_seed']:assert row[k]==task[k]+cfg['seed_shift']
        assert row['steps']==100 and row['options']==task['cached']['options']
        assert row['training_support_indices']==list(range(25)) and row['frozen_parameters_exact']
        assert not any(row[k] for k in ['query_labels_passed_to_model','query_images_used_for_training','teacher_used'])
        assert sha(SEED/row['output'])==row['output_sha256']
        sz=arrays(SEED/row['output'])['logits'];assert sz.shape==(100,5)
        native['new_seed']=sz[25:].astype(float)
        scores=dict(native)
        for c in ['RAW_full','response','new_seed']:scores['native_plus_'+c]=.5*unit(native['native'])+.5*unit(native[c])
        correct={c:z.argmax(1)==truth for c,z in scores.items()}
        for c,z in scores.items():
            for i,a in enumerate(z):
                if c.startswith('native_plus_'):
                    otherc=c[len('native_plus_'):]
                    aa=scalar_unit(native['native'][i]);bb=scalar_unit(native[otherc][i]);a2=[(x+y)/2 for x,y in zip(aa,bb)]
                else:a2=[float(x) for x in native[c][i]]
                max_score_error=max(max_score_error,max(abs(float(x)-y) for x,y in zip(a,a2)))
                assert int(np.argmax(a))==max(range(5),key=lambda j:a2[j]);predictions_checked+=1
        for oldc,c in [('native','native'),('new_seed','new_seed'),('J_plus_new_seed','native_plus_new_seed'),('J_plus_RAW_full','native_plus_RAW_full')]:
            assert int(correct[c].sum())==oldresult[tid]['correct'][oldc]
        teacher=arrays(CURRENT/inp[tid]['teacher_path']);assert sha(CURRENT/inp[tid]['teacher_path'])==inp[tid]['teacher_sha256']
        preferred=np.where(teacher['direction'][25:]>0,teacher['pair'][25:,0],teacher['pair'][25:,1])
        masks={'teacher_preferred_correct':preferred==truth,'teacher_preferred_wrong':preferred!=truth,
               'native_and_allteacher_correct':correct['native']&(teacher['original'][:,25:].argmax(2)==truth).all(axis=0)}
        episodes.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],
             accuracy_pp={c:float(v.mean()*100) for c,v in correct.items()},
             changes={c:dict(breaks=int((correct['native']&~v).sum()),rescues=int((~correct['native']&v).sum())) for c,v in correct.items()},
             strata={n:dict(n=int(mask.sum()),correct={c:int((v&mask).sum()) for c,v in correct.items()}) for n,mask in masks.items()}))
    assert len(episodes)==64
    for d in cfg['datasets']:assert sorted(e['episode_id'] for e in episodes if e['dataset']==d)==cfg['episode_ids']
    draw=np.random.default_rng(cfg['bootstrap_seed']).integers(16,size=(cfg['bootstrap_samples'],4,16))
    def matrix(get):return np.array([[get(e) for e in episodes if e['dataset']==d] for d in cfg['datasets']])
    def stat(v):
        boot=np.stack([v[i,draw[:,i]].mean(1) for i in range(4)]).mean(0)
        check=sum(v[i,draw[:,i,j]]/64 for i in range(4) for j in range(16))
        np.testing.assert_allclose(boot,check,atol=1e-10,rtol=0)
        return dict(mean=float(v.mean()),CI95=np.quantile(boot,[.025,.975]).tolist(),by_dataset={d:float(v[i].mean()) for i,d in enumerate(cfg['datasets'])})
    metrics={c:matrix(lambda e:e['accuracy_pp'][c]) for c in scores}
    contrasts={a+'_minus_'+b:stat(metrics[a]-metrics[b]) for a,b in [
        ('native_plus_response','native_plus_new_seed'),('native_plus_RAW_full','native_plus_new_seed'),
        ('native_plus_new_seed','native'),('new_seed','native'),('response','new_seed')]}
    changes={c:{k:sum(e['changes'][c][k] for e in episodes) for k in ['breaks','rescues']} for c in scores}
    strata={n:dict(n=sum(e['strata'][n]['n'] for e in episodes),correct={c:sum(e['strata'][n]['correct'][c] for e in episodes) for c in scores}) for n in masks}
    for p,h in reg['parent_hashes'].items():assert sha(Path(p))==h
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;assert peak<=cfg['host_memory_GiB']*1024**3
    write(run/'episodes.json',episodes)
    result=dict(status='completed_arithmetic_audited',accuracy={c:stat(v) for c,v in metrics.items()},contrasts=contrasts,native_changes=changes,strata=strata,
         data_role=cfg['data_role'],config=cfg,registration_sha256=sha(run/'registration.json'),parent_hashes=reg['parent_hashes'],
         audit=dict(status='passed',matched_tasks=64,original_native_and_RAW_bitexact=True,scalar_predictions_checked=predictions_checked,
                    max_fusion_score_error=max_score_error,scalar_bootstrap_recalculated=True,parent_hashes_rechecked=True,
                    scope='Cached predictions/assignments/seeds and independent scalar arithmetic checked;old model-training audit reused,no new encoder orbackward execution.'),
         CPU_seconds=time.monotonic()-started,peak_host_RSS_bytes=peak,GPU_seconds=0,new_fits=0,command=[sys.executable,*sys.argv],
         per_episode_results=dict(path=str((run/'episodes.json').relative_to(ROOT)),sha256=sha(run/'episodes.json')))
    write(run/'summary.json',result)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({k:result[k] for k in ['status','accuracy','contrasts','native_changes','strata','audit','CPU_seconds','peak_host_RSS_bytes']},ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    if a.prepare:prepare()
    else:
        assert a.run is not None
        analyze(a.run.resolve())
