"""Cached finite logit/probability gain and fixed-basepoint feasibility audit."""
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
ZERO=ROOT/'experiments/runs/20261021T040151_475286Z_response_zero_reference'


def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run=ROOT/'experiments/runs'/(stamp+'_response_link_audit');run.mkdir()
    cfg=dict(specific_failure='Support responseMSE.0168butquery2.667exceedszero1.027;student responseenergy.973to2.843whileteacher1to1.027.',
        competing_mechanisms=['Centeredlogit responseenergy itself expands onquery.','Finite softmax conversion gain expands;this can reflect basepointandresponsegeometry,not confidencealone.','The prescribed additive probability increments are infeasible atactualquerybasepoints.'],
        targeted_action='Cached diagnostic only: exact factorization Ep=Ez*(Ep/Ez),fixeduniformbasepoint replay for the samelogit increments,andconvex simplex projection atactualp0. No newloss,model,teacherforwardorqueryadaptation.',
        falsifiers='If conditional output-space floor isfarbelowerror,itcannotaccountfor most error asanunavoidablefixed-p0constraint. Thisdoesnot reject allbasepointmismatch oroptimizerdifficulty. If logitgrowthdominates,softmaxgainalone isinsufficient;converse similarly. Uniformbasepoint replay isanalytic,not anewclassificationmodel. Uncertain estimates donot reject the broadroute.',
        data_role='Posthoc same64developmenttasks;no classification labels read,no hyperparameter selected,original primary comparisons unchanged.',
        datasets=['CropDiseases','EuroSAT RGB','ISIC 2018 Task 3','ChestX'],episode_ids=list(range(4,20)),
        statistics=dict(seed=84342,draws=8000,episodes_per_dataset=16,level=.95),
        definitions={'centered_logits':'Subtractclassmeanfromeachchanged-minus-original5vector,removingsoftmaxgauge.',
         'finite_gain':'Ep/Ez isenergy-weightedsquaredfiniteprobability/logitgain,not aninfinitesimalJacobianorconfidencealone.',
         'teacher_scale':'Scale bothteacherprobabilityandcenteredlogit increments by.5;gain unchanged.',
         'growth':'Per-episode log(EpQ/EpS)=log(EzQ/EzS)+log(GQ/GS);reportgeometricmeanfactors.',
         'conditional_floor':'var(r_f)+mean||Proj_simplex(p0+mean_f r_f)-(p0+mean_f r_f)||^2/(5D),averagedoverviews/images.',
         'floor_scope':'Fixes observedoriginalprobabilities;studentcouldchange them. Output-space feasibility isnotneural attainabilityorcausal optimizationexplanation.'},
        budget=dict(CPU_seconds=90,CPU_threads=2,host_GiB=2,GPU_seconds=0,new_fits=0))
    files=[PARENT/n for n in ['metadata.json','audit.json','tasks.json','summary.json','inputs.json','targets.json','full_conditions.jsonl','baseline_outputs.json']]
    files += [ZERO/'summary.json',ROOT/'scripts/curate_evidence_response_replication.py',ROOT/'docs/EXPERIMENT_RULES.md']
    assert read(PARENT/'metadata.json')['status']=='completed_audited' and read(ZERO/'summary.json')['audit']['status']=='passed'
    shutil.copyfile(__file__,run/'source.py')
    write(run/'registration.json',dict(config=cfg,parent_hashes={str(p):sha(p) for p in files},source_sha256=sha(Path(__file__)),command=[sys.executable,*sys.argv]))
    print(str(run.relative_to(ROOT)),flush=True)


def project(a):
    u=np.sort(a,axis=-1)[...,::-1];cs=np.cumsum(u,axis=-1)-1
    active=u-cs/np.arange(1,6)>0
    rho=active.sum(axis=-1)-1
    tau=np.take_along_axis(cs,rho[...,None],axis=-1)[...,0]/(rho+1)
    return np.maximum(a-tau[...,None],0)


def analyze(run):
    start=time.monotonic();reg=read(run/'registration.json');cfg=reg['config'];assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('fixedCPUcap')))
    signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_seconds'])
    assert sha(Path(__file__))==sha(run/'source.py')==reg['source_sha256']
    for p,h in reg['parent_hashes'].items():assert sha(Path(p))==h
    inp={x['task_id']:x for x in read(PARENT/'inputs.json')};den=read(PARENT/'targets.json');old=read(PARENT/'summary.json')
    rows=read(PARENT/'baseline_outputs.json')+[json.loads(x) for x in (PARENT/'full_conditions.jsonl').read_text().splitlines()]
    outputs={(r['task_id'],r['condition']):r for r in rows}
    episodes=[];kkt_checked=0;max_identity=0.
    def energy(p,z,D):
        ep=float(np.mean(p*p)/D);ez=float(np.mean(z*z)/D)
        assert ep>0 and ez>0
        gain=ep/ez
        # Independent scalar mean-square calculations,ignoringno dimensions.
        ap=sum(float(x)**2 for x in p.flat)/p.size/D
        az=sum(float(x)**2 for x in z.flat)/z.size/D
        assert abs(ep-ap)<1e-9 and abs(ez-az)<1e-9
        return dict(probability_energy=ep,centered_logit_energy=ez,finite_squared_gain=gain)
    def growth(s,q):
        p=math.log(q['probability_energy']/s['probability_energy'])
        z=math.log(q['centered_logit_energy']/s['centered_logit_energy'])
        g=math.log(q['finite_squared_gain']/s['finite_squared_gain'])
        assert abs(p-z-g)<1e-12
        return dict(log_probability_energy_growth=p,log_centered_logit_energy_growth=z,log_finite_gain_growth=g)
    for e in old['episodes']:
        tid=e['task_id'];item=inp[tid];assert sha(PARENT/item['teacher_path'])==item['teacher_sha256']
        teacher=arrays(PARENT/item['teacher_path']);tp=probability(teacher['original']);tv=probability(teacher['changed']);r=.5*(tv-tp[:,:,None])
        tz=.5*(teacher['changed']-teacher['original'][:,:,None]);tz-=tz.mean(axis=-1,keepdims=True)
        D=den[tid]['denominator'];ms={}
        rt_support=r[np.arange(25)%5,np.arange(25)]
        tz_support=tz[np.arange(25)%5,np.arange(25)]
        ts=energy(rt_support,tz_support,D);tq=energy(r[:,25:],tz[:,25:],D)
        for c in ['native','RAW_full','response']:
            out=outputs[tid,c];assert sha(PARENT/out['output'])==out['output_sha256']
            z=arrays(PARENT/out['output']);p=probability(z['original']);v=probability(z['changed']);delta=v-p[:,None]
            dz=z['changed'].astype(float)-z['original'].astype(float)[:,None];dz-=dz.mean(axis=-1,keepdims=True)
            # Same finiteincrement with a fixeduniform startingpoint;no fittedbasepoint.
            unif=probability(dz)-.2
            splits={};uniform={}
            for split,idx,rr in [('support',slice(0,25),rt_support[None]),('query',slice(25,100),r[:,25:])]:
                original=p[idx];changed=v[idx];ss=delta[idx]
                measured=energy(ss,dz[idx],D);uniform[split]=energy(unif[idx],dz[idx],D)
                center=rr.mean(axis=0);var=float(np.mean((rr-center[None])**2)/D)
                target=original[:,None]+center;proj=project(target)
                extra=float(np.mean((proj-target)**2)/D);floor=var+extra
                actual=float(np.mean((ss[None]-rr)**2)/D)
                assert abs(actual-e['metrics'][c][split+'_response_MSE'])<1e-10 and actual>=floor-1e-10
                for a,q in zip(target.reshape(-1,5),proj.reshape(-1,5)):
                    active=[j for j in range(5) if q[j]>1e-12]
                    threshold=(sum(float(a[j]) for j in active)-1)/len(active)
                    assert abs(sum(float(x) for x in q)-1)<1e-12
                    for j in range(5):assert abs(float(q[j])-max(float(a[j])-threshold,0))<1e-12
                    kkt_checked+=1
                # Pythagorean inequality for this feasible observedchanged endpoint.
                assert np.mean((changed-proj)**2)/D<=actual-floor+1e-10
                measured.update(actual_MSE=actual,teacher_variance_floor=var,additional_simplex_floor=extra,
                    conditional_floor=floor,invalid_target_view_fraction=float(np.mean(np.min(target,axis=-1)<-1e-12)),
                    original_mean_max_probability=float(original.max(axis=-1).mean()),
                    original_mean_entropy=float(-(original*np.log(original)).sum(axis=-1).mean()))
                splits[split]=measured
            g=growth(splits['support'],splits['query']);ug=growth(uniform['support'],uniform['query'])
            g['log_gain_growth_minus_uniform_reference']=g['log_finite_gain_growth']-ug['log_finite_gain_growth']
            ms[c]=dict(splits=splits,growth=g,uniform_growth=ug)
        episodes.append(dict(task_id=tid,dataset=e['dataset'],episode_id=e['episode_id'],metrics=ms,
                             teacher=dict(support=ts,query=tq,growth=growth(ts,tq))))
    assert len(episodes)==64
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(16,size=(8000,4,16))
    def matrix(get):return np.array([[get(e) for e in episodes if e['dataset']==d] for d in cfg['datasets']])
    def stats(v,exponential=False):
        b=np.stack([v[i,draws[:,i]].mean(axis=1) for i in range(4)]).mean(axis=0)
        f=np.exp if exponential else lambda x:x
        d={name:dict(mean=float(f(v[i].mean())),CI95=f(v[i].mean()+np.array([-1,1])*1.96*v[i].std(ddof=1)/4).tolist()) for i,name in enumerate(cfg['datasets'])}
        return dict(mean=float(f(v.mean())),CI95=f(np.quantile(b,[.025,.975])).tolist(),by_dataset=d)
    result={}
    for c in ['native','RAW_full','response']:
        g={k:stats(matrix(lambda e:e['metrics'][c]['growth'][k]),True) for k in episodes[0]['metrics'][c]['growth']}
        u={k:stats(matrix(lambda e:e['metrics'][c]['uniform_growth'][k]),True) for k in episodes[0]['metrics'][c]['uniform_growth']}
        q={k:stats(matrix(lambda e:e['metrics'][c]['splits']['query'][k])) for k in episodes[0]['metrics'][c]['splits']['query']}
        floor=matrix(lambda e:e['metrics'][c]['splits']['query']['conditional_floor']);err=matrix(lambda e:e['metrics'][c]['splits']['query']['actual_MSE'])
        bs=lambda a:np.stack([a[i,draws[:,i]].mean(axis=1) for i in range(4)]).mean(axis=0)
        result[c]=dict(geometric_growth=g,uniform_geometric_growth=u,query=q,mean_floor_fraction=float(floor.mean()/err.mean()),floor_fraction_CI95=np.quantile(bs(floor)/bs(err),[.025,.975]).tolist())
    for p,h in reg['parent_hashes'].items():assert sha(Path(p))==h
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;assert peak<=cfg['budget']['host_GiB']*1024**3
    write(run/'episodes.json',episodes)
    out=dict(status='completed_arithmetic_audited',config=cfg,metrics=result,
         teacher_geometric_growth={k:stats(matrix(lambda e:e['teacher']['growth'][k]),True) for k in episodes[0]['teacher']['growth']},
         audit=dict(status='passed',tasks=64,simplex_KKT_endpoints=kkt_checked,old_MSE_reproduced=True,scalar_energies_checked=True,exact_growth_identity=True,
              scope='Conditional output-space andfinitecachedarithmetic;not neuralattainability,causaloptimizeridentification orclassificationintervention.'),
         resources=dict(CPU_seconds=time.monotonic()-start,peak_host_RSS_bytes=peak,GPU_seconds=0,new_fits=0),source_sha256=reg['source_sha256'],parent_hashes=reg['parent_hashes'],
         per_episode_results=dict(path=str((run/'episodes.json').relative_to(ROOT)),sha256=sha(run/'episodes.json')),command=[sys.executable,*sys.argv])
    write(run/'summary.json',out);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({'status':out['status'],'metrics':{c:{'growth':{k:v['mean'] for k,v in a['geometric_growth'].items()},'uniform_growth':{k:v['mean'] for k,v in a['uniform_geometric_growth'].items()},'conditional_floor':a['query']['conditional_floor'],'additional_simplex_floor':a['query']['additional_simplex_floor'],'mean_floor_fraction':a['mean_floor_fraction'],'floor_fraction_CI95':a['floor_fraction_CI95']} for c,a in result.items()},'teacher_geometric_growth':out['teacher_geometric_growth'],'audit':out['audit'],'resources':out['resources']},ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    if a.prepare:prepare()
    else:
        assert a.run is not None
        analyze(a.run.resolve())
