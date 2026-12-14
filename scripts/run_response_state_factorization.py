"""Class-conditioned factorization of existing finite softmax conversion gains."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/response_state_factorization.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def prob(z):
    a=np.asarray(z,float);v=np.exp(a-a.max(-1,keepdims=True));return v/v.sum(-1,keepdims=True)
def arrays(p):
    with np.load(p) as z:return {k:z[k] for k in z.files}
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]
def scalar_prob(z):
    m=max(z);p=[math.exp(float(v)-m) for v in z];d=sum(p);return [v/d for v in p]


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    cfg=read(CONFIG);parent=ROOT/cfg['parent'];previous=ROOT/cfg['previous_gain_audit']
    assert read(parent/'metadata.json')['status']=='completed_audited' and read(previous/'summary.json')['audit']['status']=='passed'
    tasks=read(parent/'tasks.json');assert len(tasks)==64
    assert all(sorted(t['episode_id'] for t in tasks if t['dataset']==d)==cfg['episode_ids'] for d in cfg['datasets'])
    rr=read(parent/'baseline_outputs.json')+rows(parent/'full_conditions.jsonl');out=[]
    for t in tasks:
        for c in cfg['conditions']:
            r=next(r for r in rr if r['task_id']==t['task_id'] and r['condition']==c)
            path=parent/r['output'];assert sha(path)==r['output_sha256']
            out.append(dict(task_id=t['task_id'],condition=c,path=str(path),sha256=r['output_sha256']))
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_response_state_factorization');run.mkdir()
    pinned=[parent/n for n in ['metadata.json','audit.json','tasks.json','baseline_outputs.json','full_conditions.jsonl']]
    pinned+=[previous/n for n in ['summary.json','episodes.json']]
    shutil.copyfile(__file__,run/'source.py');shutil.copyfile(CONFIG,run/'config.json')
    write(run/'inputs.json',out)
    reg=dict(status='registered',registered_UTC=datetime.now(timezone.utc).isoformat(),config=cfg,source_sha256=sha(__file__),config_sha256=sha(CONFIG),
        input_registry_sha256=sha(run/'inputs.json'),parent_hashes={str(p):sha(p) for p in pinned},command=[sys.executable,*sys.argv],
        python=sys.version,numpy=np.__version__,git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    write(run/'registration.json',reg);print(str(run.relative_to(ROOT)),flush=True)


def vectorized(z):
    original=z['original'].astype(float);dz=z['changed'].astype(float)-original[:,None];dz-=dz.mean(-1,keepdims=True)
    splits={'S':[np.arange(5*c,5*c+5) for c in range(5)],'Q':[np.arange(25+15*c,25+15*c+15) for c in range(5)]}
    out={}
    for a in ['S','Q']:
        for b in ['S','Q']:
            ep=[];ez=[]
            for ai,bi in zip(splits[a],splits[b]):
                delta=prob(original[ai,None,None,:]+dz[None,bi])-prob(original[ai])[:,None,None,:]
                ep.append(float(np.mean(delta**2)));ez.append(float(np.mean(dz[bi]**2)))
            out[a+b]=dict(probability_energy=float(np.mean(ep)),logit_energy=float(np.mean(ez)))
    for s,k in [('S',slice(0,25)),('Q',slice(25,100))]:
        delta=prob(z['changed'][k])-prob(original[k])[:,None]
        out['actual'+s]=dict(probability_energy=float(np.mean(delta**2)),logit_energy=float(np.mean(dz[k]**2)))
    for v in out.values():
        assert v['probability_energy']>0 and v['logit_energy']>0
        v['gain']=v['probability_energy']/v['logit_energy']
    g=lambda k:out[k]['gain']
    logs=dict(base=.5*(math.log(g('QS')/g('SS'))+math.log(g('QQ')/g('SQ'))),
         increment=.5*(math.log(g('SQ')/g('SS'))+math.log(g('QQ')/g('QS'))),
         association=math.log((g('actualQ')/g('actualS'))/(g('QQ')/g('SS'))),
         actual=math.log(g('actualQ')/g('actualS')))
    assert abs(logs['actual']-logs['base']-logs['increment']-logs['association'])<1e-12
    return out,logs


def scalar_audit(z,cells):
    original=z['original'];changed=z['changed'];increments=[]
    for a,b in zip(original,changed):
        views=[]
        for v in b:
            d=[float(t)-float(s) for t,s in zip(v,a)];m=sum(d)/5;views.append([t-m for t in d])
        increments.append(views)
    groups={'S':[list(range(c*5,c*5+5)) for c in range(5)],'Q':[list(range(25+c*15,25+c*15+15)) for c in range(5)]}
    pairs=0;maximum=0.
    for sa in ['S','Q']:
        for sb in ['S','Q']:
            ep=0.;ez=0.;count=0
            for aa,bb in zip(groups[sa],groups[sb]):
                for i in aa:
                    p0=scalar_prob(original[i])
                    for j in bb:
                        for d in increments[j]:
                            pv=scalar_prob([float(x)+v for x,v in zip(original[i],d)])
                            ep+=sum((a-b)**2 for a,b in zip(pv,p0));ez+=sum(v*v for v in d);count+=10//2
                        pairs+=1
            for k,v in [('probability_energy',ep/count),('logit_energy',ez/count)]:
                error=abs(v-cells[sa+sb][k]);maximum=max(maximum,error);assert error<2e-14*max(1,abs(v))
    for split,idx in [('S',range(25)),('Q',range(25,100))]:
        ep=0.;ez=0.;n=0
        for i in idx:
            p=scalar_prob(original[i])
            for v,d in zip(changed[i],increments[i]):
                pv=scalar_prob(v);ep+=sum((x-y)**2 for x,y in zip(pv,p));ez+=sum(t*t for t in d);n+=5
        assert abs(ep/n-cells['actual'+split]['probability_energy'])<2e-14 and abs(ez/n-cells['actual'+split]['logit_energy'])<2e-14
    return pairs,maximum


def analyze(run):
    start=time.monotonic();reg=read(run/'registration.json');cfg=reg['config'];assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('registered CPU cap')))
    signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_seconds'])
    assert sha(__file__)==sha(run/'source.py')==reg['source_sha256'] and sha(CONFIG)==sha(run/'config.json')==reg['config_sha256']
    assert sha(run/'inputs.json')==reg['input_registry_sha256']
    for p,h in reg['parent_hashes'].items():assert sha(p)==h
    previous={e['task_id']:e for e in read(ROOT/cfg['previous_gain_audit']/'episodes.json')}
    tasks=read(ROOT/cfg['parent']/'tasks.json');inputs={(x['task_id'],x['condition']):x for x in read(run/'inputs.json')}
    episodes=[];pairs=0;maximum=0.
    for t in tasks:
        metrics={}
        for c in cfg['conditions']:
            r=inputs[t['task_id'],c];assert sha(r['path'])==r['sha256'];z=arrays(r['path']);cells,logs=vectorized(z)
            n,e=scalar_audit(z,cells);pairs+=n;maximum=max(maximum,e)
            assert abs(logs['actual']-previous[t['task_id']]['metrics'][c]['growth']['log_finite_gain_growth'])<1e-12
            metrics[c]=dict(cells=cells,log_factors=logs)
        episodes.append(dict(task_id=t['task_id'],dataset=t['dataset'],episode_id=t['episode_id'],metrics=metrics))
    assert pairs==384000
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(16,size=(8000,4,16))
    def stats(v):
        b=np.stack([v[i,draws[:,i]].mean(1) for i in range(4)]).mean(0)
        independent=sum(sum(v[i,draws[:,i,j]] for j in range(16)) for i in range(4))/64
        np.testing.assert_allclose(b,independent,atol=1e-12,rtol=0)
        return dict(mean=float(np.exp(v.mean())),CI95=np.exp(np.quantile(b,[.025,.975])).tolist(),by_dataset={d:dict(mean=float(np.exp(v[i].mean())),CI95=np.exp(v[i].mean()+np.array([-1,1])*1.96*v[i].std(ddof=1)/4).tolist()) for i,d in enumerate(cfg['datasets'])})
    metrics={c:{k:stats(np.array([[e['metrics'][c]['log_factors'][k] for e in episodes if e['dataset']==d] for d in cfg['datasets']])) for k in ['base','increment','association','actual']} for c in cfg['conditions']}
    for v in metrics.values():assert abs(math.log(v['actual']['mean'])-sum(math.log(v[k]['mean']) for k in ['base','increment','association']))<1e-12
    for p,h in reg['parent_hashes'].items():assert sha(p)==h
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;assert peak<=cfg['budget']['host_GiB']*1024**3
    write(run/'episodes.json',episodes)
    out=dict(status='completed_arithmetic_audited',config=cfg,metrics=metrics,registration_sha256=sha(run/'registration.json'),
        episodes_sha256=sha(run/'episodes.json'),audit=dict(status='passed',crossed_image_pairs=pairs,scalar_view_cases=pairs*2,
             previous_gain_growth_values_verified=192,max_energy_absolute_error=maximum,exact_factor_identity=True,scalar_bootstrap_verified=True,
             scope='Independent scalar reconstruction of saved synthetic logits; no full neural rerun or causal identification.'),
        resources=dict(CPU_seconds=time.monotonic()-start,peak_host_RSS_bytes=peak,GPU_seconds=0,new_fits=0),command=[sys.executable,*sys.argv])
    write(run/'summary.json',out);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(status=out['status'],metrics=metrics,audit=out['audit'],resources=out['resources']),ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    if a.prepare:prepare()
    else:analyze(a.run.resolve())
