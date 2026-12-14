"""Measure existing models in the proposed reference coordinates; no new training."""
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


def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')


def center(a):return a-a.mean(axis=-1,keepdims=True)


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run=ROOT/'experiments/runs'/(stamp+'_response_reference_measurement');run.mkdir()
    cfg=dict(specific_condition='Existing responsequeryerror isworsethanzero inrawprobabilitycoordinates;differentoriginalstates changefiniteconversiongain. Proposedcommonreferenceconstraintmightbeunnecessary ifexistingmodelalreadyacquires relativeevidence.',
       competing_explanations=['Someapparentacquisitionfailurecomesfromcomparingincrementsatdifferentoriginalstates.','Existingmodelstilldoesnotpredictrelativeevidencewellonquery.','Resultsdependonmeasurementcoordinate;nonealoneprovesclassificationutility.'],
       targeted_action='Measure unchangednative/RAW/responsemodels inthreefixedcoordinates:originalprobabilitydifference,commonuniformreference,andcenteredrelative-logodds. Sameoriginalteacherendpoints;no methodintervention.',
       mixed_endpoints='m0=.5onehot(y)+.5teacher_q0;mv=.5onehot(y)+.5teacher_qv. Originalincrementmv-m0=.5(qv-q0). Commonreference=softmax(log(mv)-log(m0))-.2;logodds=center(log(mv)-log(m0)).',
       label_scope='Supportlabelsformtheoriginaltrainingprior. QuerytruthisusedONLYinnewdiagnosticreferenceconstruction,neverforwardinputs,adaptation,calibration,checkpointselectionorrouting. Newreferencesarelabel-conditioned,notpurefrozen-teacherfunctions. Originalmetrics/accuracyresultsremainunchanged.',
       normalization='Eachcoordinateusesitsownsame25supportteacher-fold targetenergy,flooredat1e-4. No queryfitting. RawabsoluteMSEacrosscoordinateshasdifferentunits;compareagainstthezeroreferencewithineachcoordinate.',
       decision='Ifbothnewcoordinatesbeatzero,donotlaunchanewlossmerelytofixanassumedlackofrelativeevidenceacquisition. Ifbothremainworsethanzero,thecoordinateexplanationaloneisinsufficient;retainsupport-to-querygap. Ifdisagree,reportmeasurementdependencewithoutpromotingafavorablemetric. Wideintervalsremainuncertain;noneoftheserejectsthebroadideaorestablishesclassificationgain.',
       datasets=['CropDiseases','EuroSAT RGB','ISIC 2018 Task 3','ChestX'],episode_ids=list(range(4,20)),
       statistics=dict(seed=84342,draws=8000,episodes_per_dataset=16,level=.95),
       data_role='Posthocsame64developmenttasks;newreferenceoutcomesnotinspectedbeforethisregistration. Noindependentconfirmation.',
       budget=dict(CPU_seconds=90,CPU_threads=2,host_GiB=2,GPU_seconds=0,new_fits=0))
    # Synthetic target equivalence and class-bias invariance before real measurements.
    q0=np.array([.4,.3,.15,.1,.05]);qv=np.array([.35,.31,.17,.12,.05]);y=np.eye(5)[1]
    m0=.5*y+.5*q0;mv=.5*y+.5*qv;z0=np.log(m0);zv=np.log(mv);bias=np.array([.3,-.5,.1,.2,-.1])
    a=probability(zv-z0);b=probability(np.log(mv)-np.log(m0))
    assert np.max(abs(a-b))<1e-14
    assert np.max(abs(probability(z0+np.log(mv)-np.log(m0))-mv))<1e-14
    invariant=float(np.max(abs(probability((zv+bias)-(z0+bias))-a)));assert invariant<1e-14
    changed=float(np.max(abs((probability(zv+bias)-probability(z0+bias))-(mv-m0))));assert changed>1e-5
    files=[PARENT/n for n in ['metadata.json','audit.json','tasks.json','summary.json','inputs.json','targets.json','baseline_outputs.json','full_conditions.jsonl']]
    files += [ROOT/'experiments/results/response_link_audit_20261021.json',ROOT/'scripts/curate_evidence_response_replication.py',ROOT/'docs/EXPERIMENT_RULES.md']
    assert read(PARENT/'metadata.json')['status']=='completed_audited'
    shutil.copyfile(__file__,run/'source.py')
    write(run/'registration.json',dict(config=cfg,parent_hashes={str(p):sha(p) for p in files},source_sha256=sha(Path(__file__)),
          synthetic_algebra_smoke=dict(passed=True,commonreference_bias_error=invariant,probabilityincrement_bias_change=changed),command=[sys.executable,*sys.argv]))
    print(str(run.relative_to(ROOT)),flush=True)


def analyze(run):
    started=time.monotonic();reg=read(run/'registration.json');cfg=reg['config'];assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('fixedCPUcap')))
    signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_seconds'])
    assert sha(Path(__file__))==sha(run/'source.py')==reg['source_sha256']
    for p,h in reg['parent_hashes'].items():assert sha(Path(p))==h
    inputs={x['task_id']:x for x in read(PARENT/'inputs.json')};old=read(PARENT/'summary.json');oldD=read(PARENT/'targets.json')
    rows=read(PARENT/'baseline_outputs.json')+[json.loads(l) for l in (PARENT/'full_conditions.jsonl').read_text().splitlines()]
    outputs={(r['task_id'],r['condition']):r for r in rows}
    labels=np.concatenate([np.arange(25)//5,np.arange(75)//15]);onehot=np.eye(5)[labels]
    episodes=[];scalar_cases=0;max_error=0.
    for e in old['episodes']:
        tid=e['task_id'];item=inputs[tid];assert sha(PARENT/item['teacher_path'])==item['teacher_sha256']
        teacher=arrays(PARENT/item['teacher_path']);q0=probability(teacher['original']);qv=probability(teacher['changed'])
        m0=.5*onehot[None]+.5*q0;mv=.5*onehot[None,:,None]+.5*qv
        trp=mv-m0[:,:,None];trl=center(np.log(mv)-np.log(m0)[:,:,None]);trc=probability(trl)-.2
        assert np.max(abs(trp-.5*(qv-q0[:,:,None])))<1e-15
        np.testing.assert_allclose(teacher['own_RAW_full'],m0[np.arange(25)%5,np.arange(25)],atol=1e-14,rtol=0)
        targets={'original_probability':trp,'common_reference':trc,'centered_logodds':trl}
        denominators={k:max(float(np.mean(v[np.arange(25)%5,np.arange(25)]**2)),1e-4) for k,v in targets.items()}
        assert abs(denominators['original_probability']-oldD[tid]['denominator'])<1e-14
        measured={}
        for c in ['native','RAW_full','response']:
            out=outputs[tid,c];assert sha(PARENT/out['output'])==out['output_sha256']
            z=arrays(PARENT/out['output']);ds=center(z['changed'].astype(float)-z['original'].astype(float)[:,None])
            student={'original_probability':probability(z['changed'])-probability(z['original'])[:,None],
                     'common_reference':probability(ds)-.2,'centered_logodds':ds}
            measured[c]={}
            for space,target in targets.items():
                measured[c][space]={};D=denominators[space]
                for split,idx,rr in [('support',slice(0,25),target[np.arange(25)%5,np.arange(25)][None]),('query',slice(25,100),target[:,25:])]:
                    a=student[space][idx].reshape(-1,10);b=rr.reshape(len(rr),len(a),10)
                    mse=float(np.mean((a[None]-b)**2)/D);zero=float(np.mean(b*b)/D)
                    floor=float(np.mean((b-b.mean(0,keepdims=True))**2)/D)
                    ns=np.linalg.norm(a,axis=-1);nt=np.linalg.norm(b,axis=-1);dot=np.sum(a[None]*b,axis=-1)
                    cos=np.divide(dot,ns[None]*nt,out=np.zeros_like(dot),where=ns[None]*nt>1e-24)
                    scalar=0.;count=0
                    for f in range(len(b)):
                        for i in range(len(a)):
                            scalar+=sum((float(x)-float(y))**2 for x,y in zip(a[i],b[f,i]));count+=10;scalar_cases+=1
                    err=abs(scalar/count/D-mse);max_error=max(max_error,err);assert err<1e-9
                    if space=='original_probability':assert abs(mse-e['metrics'][c][split+'_response_MSE'])<1e-10
                    measured[c][space][split]=dict(MSE=mse,zero_MSE=zero,gain_over_zero=zero-mse,
                        mean_direction_cosine=float(cos.mean()),teacher_variance_floor=floor)
        episodes.append(dict(task_id=tid,dataset=e['dataset'],episode_id=e['episode_id'],denominators=denominators,metrics=measured))
    assert len(episodes)==64
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(16,size=(8000,4,16))
    def matrix(get):return np.array([[get(e) for e in episodes if e['dataset']==d] for d in cfg['datasets']])
    def bs(v):return np.stack([v[i,draws[:,i]].mean(1) for i in range(4)]).mean(0)
    def stats(v):
        bootstrap=bs(v);check=sum(v[i,draws[:,i,j]]/64 for i in range(4) for j in range(16))
        np.testing.assert_allclose(bootstrap,check,atol=1e-9,rtol=0)
        return dict(mean=float(v.mean()),CI95=np.quantile(bootstrap,[.025,.975]).tolist(),
                    by_dataset={d:dict(mean=float(v[i].mean()),CI95=(v[i].mean()+np.array([-1,1])*1.96*v[i].std(ddof=1)/4).tolist()) for i,d in enumerate(cfg['datasets'])})
    result={}
    for c in ['native','RAW_full','response']:
        result[c]={}
        for space in targets:
            result[c][space]={}
            for split in ['support','query']:
                val={k:stats(matrix(lambda e:e['metrics'][c][space][split][k])) for k in episodes[0]['metrics'][c][space][split]}
                a=matrix(lambda e:e['metrics'][c][space][split]['MSE']);b=matrix(lambda e:e['metrics'][c][space][split]['zero_MSE'])
                val['ratio_of_mean_MSE_to_zero']=dict(mean=float(a.mean()/b.mean()),CI95=np.quantile(bs(a)/bs(b),[.025,.975]).tolist())
                result[c][space][split]=val
    for p,h in reg['parent_hashes'].items():assert sha(Path(p))==h
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;assert rss<=cfg['budget']['host_GiB']*1024**3
    write(run/'episodes.json',episodes)
    out=dict(status='completed_arithmetic_audited',config=cfg,metrics=result,parent_hashes=reg['parent_hashes'],source_sha256=reg['source_sha256'],
         audit=dict(status='passed',tasks=64,scalar_image_teacher_coordinate_cases=scalar_cases,max_scalar_MSE_error=max_error,old_MSE_reproduced=True,
                    synthetic_algebra_smoke=reg['synthetic_algebra_smoke'],independent_scalar_bootstraps=True,
                    scope='Label-conditioned measurement auditonly;no newteacher/studentforwardorclassificationmethod.'),
         resources=dict(CPU_seconds=time.monotonic()-started,peak_host_RSS_bytes=rss,GPU_seconds=0,new_fits=0),
         per_episode_results=dict(path=str((run/'episodes.json').relative_to(ROOT)),sha256=sha(run/'episodes.json')),command=[sys.executable,*sys.argv])
    write(run/'summary.json',out);signal.setitimer(signal.ITIMER_REAL,0)
    compact={c:{space:{split:{k:val[k]['mean'] for k in ['MSE','zero_MSE','gain_over_zero','ratio_of_mean_MSE_to_zero']} for split,val in splits.items()} for space,splits in spaces.items()} for c,spaces in result.items()}
    print(json.dumps({'status':out['status'],'metrics':compact,'response_query_gain':{space:result['response'][space]['query']['gain_over_zero'] for space in targets},'audit':out['audit'],'resources':out['resources']},ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    if a.prepare:prepare()
    else:
        assert a.run is not None
        analyze(a.run.resolve())
