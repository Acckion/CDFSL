"""Saved-view contract reconstruction and fixed correctness-role diagnostics."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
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
CONFIG=ROOT/'experiments/configs/response_contract_audit.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def arrays(p):
    with np.load(p) as z:return {k:z[k] for k in z.files}
def prob(x):
    x=np.asarray(x,float);p=np.exp(x-x.max(-1,keepdims=True));return p/p.sum(-1,keepdims=True)
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]
def timer(t):
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('registered CPU-only cap')))
    signal.setitimer(signal.ITIMER_REAL,t)


def prepare():
    begin=time.monotonic();cfg=read(CONFIG);assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';timer(cfg['budget']['CPU_prepare_seconds'])
    old=ROOT/cfg['replication64'];finite=ROOT/cfg['finite16'];probe=ROOT/cfg['probe'];measurement=ROOT/cfg['measurement']
    for p in [old,finite,probe]:
        m=read(p/'metadata.json');assert m['status']=='completed_audited' and read(p/'audit.json')['status']=='passed' and sha(p/'audit.json')==m['audit_sha256']
    tasks=read(old/'tasks.json');oldinputs={x['task_id']:x for x in read(old/'inputs.json')}
    archived={(r['task_id'],r['condition']):r for r in read(old/'baseline_outputs.json')+rows(old/'full_conditions.jsonl')}
    new={(r['task_id'],r['condition']):r for r in rows(finite/'full_conditions.jsonl')}
    fi={t['task_id']:t for t in read(finite/'tasks.json')};po={x['task_id']:x for x in read(probe/'outputs.json')};heads={x['task_id']:x for x in read(probe/'inputs.json')}
    registry=[];pinned=[CONFIG,ROOT/'docs/EXPERIMENT_RULES.md']
    for parent in [old,finite,probe]:pinned += [parent/n for n in ['metadata.json','audit.json','tasks.json','inputs.json']]
    pinned += [old/n for n in ['summary.json','baseline_outputs.json','full_conditions.jsonl']]+[finite/n for n in ['summary.json','full_conditions.jsonl']]+[measurement/'episodes.json',probe/'outputs.json']
    for t in tasks:
        tid=t['task_id'];inp=oldinputs[tid];tp=old/inp['teacher_path'];assert sha(tp)==inp['teacher_sha256'];pinned.append(tp)
        if tid in fi:assert fi[tid]==t
        v=po[tid];pp=probe/v['path'];hp=probe/heads[tid]['head_path'];ip=Path(inp['probe_input_path'])
        for p,h in [(pp,v['sha256']),(hp,heads[tid]['head_sha256']),(ip,inp['probe_input_sha256'])]:assert sha(p)==h;pinned.append(p)
        outputs={}
        for c in ['native','RAW_full','response']:
            row=archived[tid,c];p=old/row['output'];assert sha(p)==row['output_sha256'];pinned.append(p);outputs[c]=str(p)
        if tid in fi:
            for c in ['common_reference','probability_normmatched']:
                row=new[tid,c];p=finite/row['output'];assert sha(p)==row['output_sha256'];pinned.append(p);outputs[c]=str(p)
        registry.append(dict(task=t,teacher=str(tp),probe=str(pp),head=str(hp),interventions=str(ip),outputs=outputs,in_finite16=tid in fi))
    assert len(registry)==64 and sum(x['in_finite16'] for x in registry)==16
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_response_contract_audit');run.mkdir()
    shutil.copyfile(__file__,run/'source.py');shutil.copyfile(CONFIG,run/'config.json');write(run/'inputs.json',registry)
    reg=dict(status='registered',config=cfg,registered_UTC=datetime.now(timezone.utc).isoformat(),source_sha256=sha(__file__),config_sha256=sha(CONFIG),
        inputs_sha256=sha(run/'inputs.json'),parent_hashes={str(p):sha(p) for p in dict.fromkeys(pinned)},
        CPU_prepare_seconds=time.monotonic()-begin,python=sys.version,numpy=np.__version__,command=[sys.executable,*sys.argv],
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    write(run/'registration.json',reg);signal.setitimer(signal.ITIMER_REAL,0);print(str(run.relative_to(ROOT)),flush=True)


def endpoints(z,t):
    q=prob(t['original']);qv=prob(t['changed']);y=np.eye(5)[np.r_[np.arange(25)//5,np.arange(75)//15]]
    m0=.5*y[None]+.5*q;mv=.5*y[None,:,None]+.5*qv
    rp=.5*(qv-q[:,:,None]);np.testing.assert_allclose(rp,mv-m0[:,:,None],atol=1e-15,rtol=0)
    lr=np.log(mv)-np.log(m0)[:,:,None];lr-=lr.mean(-1,keepdims=True)
    p=prob(z['original']);pv=prob(z['changed']);dz=z['changed'].astype(float)-z['original'].astype(float)[:,None];dz-=dz.mean(-1,keepdims=True)
    ts={'probability':rp,'common':prob(lr)-.2,'logodds':lr};ss={'probability':pv-p[:,None],'common':prob(dz)-.2,'logodds':dz};out={}
    for k,target in ts.items():
        den=max(float(np.mean(target[np.arange(25)%5,np.arange(25)]**2)),1e-4)
        e=((ss[k][None]-target)**2).mean((2,3))/den;zero=(target**2).mean((2,3))/den
        a=[];b=[]
        for i in range(100):
            folds=[i%5] if i<25 else range(5)
            # Explicit image/fold reconstruction checks the vectorized per-image quantities.
            ve=sum(float(np.sum((ss[k][i]-target[f,i])**2))/(10*den) for f in folds)/len(folds)
            vz=sum(float(np.sum(target[f,i]**2))/(10*den) for f in folds)/len(folds)
            assert abs(ve-float(e[list(folds),i].mean()))<1e-10 and abs(vz-float(zero[list(folds),i].mean()))<1e-10
            a.append(ve);b.append(vz)
        out[k]=dict(error=np.array(a),zero=np.array(b))
    return out


def analyze(run):
    begin=time.monotonic();reg=read(run/'registration.json');cfg=reg['config'];assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';timer(cfg['budget']['CPU_analysis_seconds'])
    assert sha(__file__)==sha(run/'source.py')==reg['source_sha256'] and sha(CONFIG)==sha(run/'config.json')==reg['config_sha256'] and sha(run/'inputs.json')==reg['inputs_sha256']
    for p,h in reg['parent_hashes'].items():assert sha(p)==h
    finite=read(ROOT/cfg['finite16']/'summary.json');old=read(ROOT/cfg['replication64']/'summary.json')
    oldby={e['task_id']:e for e in old['episodes']};newby={e['task_id']:e for e in finite['episodes']}
    measured={e['task_id']:e for e in read(ROOT/cfg['measurement']/'episodes.json')}
    episodes=[];maps_checked=0;sample_maps=0;max_map_error=0.;student_image_coordinates=0
    for item in read(run/'inputs.json'):
        task=item['task'];tid=task['task_id'];teacher=arrays(item['teacher']);records=read(item['interventions'])['interventions']
        native=arrays(item['outputs']['native']);pred=native['original'].argmax(1);truth=np.r_[np.arange(25)//5,np.arange(75)//15]
        active=teacher['original'].mean(0);active[:25]=teacher['original'][np.arange(25)%5,np.arange(25)]
        alternative=active.copy();alternative[np.arange(100),pred]=-np.inf;b=alternative.argmax(1)
        np.testing.assert_array_equal(np.stack([pred,b],1),teacher['pair'])
        direction=np.where(active[np.arange(100),pred]>=active[np.arange(100),b],1.,-1.);np.testing.assert_array_equal(direction,teacher['direction'])
        with np.load(item['probe']) as pr:
            maps=pr['maps'];np.testing.assert_allclose(4*maps.sum(1),direction*(active[np.arange(100),pred]-active[np.arange(100),b]),atol=1e-10,rtol=0)
            if tid in ['CropDiseases_ep04','ChestX_ep04']:
                h=arrays(item['head']);tokens=pr['tokens'];v=pr['V'];reconstructed=[]
                for i in range(100):
                    folds=[i%5] if i<25 else range(5);coefficient=sum((h['w'][f,:,pred[i]]-h['w'][f,:,b[i]])/h['scale'][f] for f in folds)/len(folds)
                    values=tokens[i].astype(float)@coefficient*direction[i]/(49*np.linalg.norm(v[i].astype(float)))
                    target=direction[i]*(active[i,pred[i]]-active[i,b[i]])/4;values+=(target-values.sum())/49
                    reconstructed.append(values)
                error=float(np.max(abs(np.array(reconstructed)-maps)));max_map_error=max(max_map_error,error);assert error<1e-11;sample_maps+=100
        seen={(int(a),int(b),int(d)) for (a,b),d in zip(teacher['pair'][:25],direction[:25])}
        for i,r in enumerate(records):
            assert r['high']==np.argsort(-maps[i],kind='stable')[:4].tolist() and r['low']==np.argsort(maps[i],kind='stable')[:4].tolist()
            assert all(0<=a<=1 for a in r['alphas']) and r['overlap_blocks']==len(set(r['high'])&set(r['low']));maps_checked+=1
        allteacher=(teacher['original'].argmax(2)==truth).all(0)
        groups={'all':np.ones(75,bool),'native_correct':pred[25:]==truth[25:],'native_wrong':pred[25:]!=truth[25:],
                'native_and_allteacher_correct':(pred[25:]==truth[25:])&allteacher[25:]}
        values={}
        for c,path in item['outputs'].items():
            z=arrays(path);m=endpoints(z,teacher);student_image_coordinates+=300
            for k,v in m.items():
                for split,idx in [('support',slice(0,25)),('query',slice(25,100))]:
                    if c in ['native','RAW_full','response']:
                        name={'probability':'original_probability','common':'common_reference','logodds':'centered_logodds'}[k]
                        claimed=measured[tid]['metrics'][c][name][split]['MSE'];assert abs(v['error'][idx].mean()-claimed)<1e-10
                    if item['in_finite16']:
                        claimed=newby[tid]['metrics'][c][split+'_'+k+'_MSE'];assert abs(v['error'][idx].mean()-claimed)<1e-10
            values[c]={}
            for name,mask in groups.items():
                values[c][name]={k:dict(error_sum=float(v['error'][25:][mask].sum()),zero_sum=float(v['zero'][25:][mask].sum())) for k,v in m.items()}
        episodes.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],in_finite16=item['in_finite16'],
             support_native_correct=int(np.sum(pred[:25]==truth[:25])),query_native_correct=int(np.sum(pred[25:]==truth[25:])),
             query_trueclass_in_pair=int(np.sum((teacher['pair'][25:]==truth[25:,None]).any(1))),
             query_unseen_oriented_pair=sum((int(a),int(b),int(d)) not in seen for (a,b),d in zip(teacher['pair'][25:],direction[25:])),
             group_counts={k:int(v.sum()) for k,v in groups.items()},metrics=values))
    result={}
    for cohort,n,cs in [('replication64',16,['native','RAW_full','response']),('finite16',4,['native','RAW_full','response','common_reference','probability_normmatched'])]:
        ep=[e for e in episodes if cohort=='replication64' or e['in_finite16']];assert len(ep)==4*n
        draws=np.random.default_rng(cfg['statistics']['seed']).integers(n,size=(8000,4,n))
        matrix=lambda get:np.array([[get(e) for e in ep if e['dataset']==d] for d in cfg['datasets']])
        groups={}
        for g in cfg['groups']:
            counts=matrix(lambda e:e['group_counts'][g]);total=counts.sum(1);bd=np.stack([counts[i,draws[:,i]].sum(1) for i in range(4)])
            invalid=int(np.sum(np.any(bd==0,axis=0)))
            def stats(sums):
                points=[float(sums[i].sum()/total[i]) if total[i]>0 else None for i in range(4)]
                mean=float(np.mean(points)) if all(p is not None for p in points) else None;ci=None
                if invalid==0:
                    boot=np.stack([sums[i,draws[:,i]].sum(1)/bd[i] for i in range(4)]).mean(0)
                    scalar=sum(sum(sums[i,draws[:,i,j]] for j in range(n))/bd[i] for i in range(4))/4
                    np.testing.assert_allclose(boot,scalar,atol=1e-12,rtol=0);ci=np.quantile(boot,[.025,.975]).tolist()
                return dict(mean=mean,CI95=ci,by_dataset={d:points[i] for i,d in enumerate(cfg['datasets'])},invalid_bootstrap_draws=invalid)
            ms={}
            for c in cs:
                ms[c]={}
                for k in ['probability','common','logodds']:
                    error=matrix(lambda e:e['metrics'][c][g][k]['error_sum']);zero=matrix(lambda e:e['metrics'][c][g][k]['zero_sum'])
                    ms[c][k]=dict(MSE=stats(error),zero=stats(zero),gain=stats(zero-error))
            groups[g]=dict(n=int(counts.sum()),by_dataset_counts={d:int(total[i]) for i,d in enumerate(cfg['datasets'])},metrics=ms)
        result[cohort]=dict(episodes=4*n,support_native_correct=sum(e['support_native_correct'] for e in ep),support_n=4*n*25,
            query_native_correct=sum(e['query_native_correct'] for e in ep),query_n=4*n*75,
            query_trueclass_in_pair=sum(e['query_trueclass_in_pair'] for e in ep),query_unseen_oriented_pair=sum(e['query_unseen_oriented_pair'] for e in ep),groups=groups)
    assert result['finite16']['groups']['native_and_allteacher_correct']['n']==575 and result['replication64']['groups']['native_and_allteacher_correct']['n']==2242
    for p,h in reg['parent_hashes'].items():assert sha(p)==h
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;assert peak<cfg['budget']['host_GiB']*1024**3
    write(run/'episodes.json',episodes)
    out=dict(status='completed_arithmetic_audited',config=cfg,cohorts=result,source_sha256=reg['source_sha256'],registration_sha256=sha(run/'registration.json'),episodes_sha256=sha(run/'episodes.json'),
        audit=dict(status='passed',cached_pairs_masks_and_margins_reconstructed=maps_checked,token_maps_reconstructed=sample_maps,max_token_map_error=max_map_error,
            student_image_coordinates_recalculated=student_image_coordinates,all_original_metrics_reproduced=True,scalar_errors_and_bootstraps_checked=True,
            scope='Cache arithmetic and executed-source contract; not a fresh neural forward, full dataflow proof, clinical role validation or causal comparison.'),
        resources=dict(CPU_analysis_seconds=time.monotonic()-begin,CPU_prepare_seconds=reg['CPU_prepare_seconds'],peak_host_RSS_bytes=peak,GPU_seconds=0,new_fits=0),command=[sys.executable,*sys.argv])
    write(run/'summary.json',out);signal.setitimer(signal.ITIMER_REAL,0)
    small={name:{k:v for k,v in c.items() if k!='groups'}|{'groups':{g:{'n':v['n'],'common_gain':{k:m['common']['gain'] for k,m in v['metrics'].items()},'probability_gain':{k:m['probability']['gain'] for k,m in v['metrics'].items()}} for g,v in c['groups'].items()}} for name,c in result.items()}
    print(json.dumps(dict(status=out['status'],cohorts=small,audit=out['audit'],resources=out['resources']),ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    if a.prepare:prepare()
    else:analyze(a.run.resolve())
