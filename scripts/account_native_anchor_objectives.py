"""Account for saved training losses, without inference, fitting or query evaluation."""
from datetime import datetime, timezone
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
CONFIG=ROOT/'experiments/configs/native_anchor_objective_accounting.json'
LITERATURE=ROOT/'docs/literature/native_anchor_objective_accounting_20261022.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]
def logp(z):
    x=np.asarray(z,dtype=float);x=x-x.max(-1,keepdims=True)
    return x-np.log(np.exp(x).sum(-1,keepdims=True))
def scalar_losses(z,zv,t,q,den):
    rr=[];aa=[]
    for i,(a,b,target) in enumerate(zip(z,zv,t)):
        d=[float(y-x) for x,y in zip(a,b)];maximum=max(d)
        e=[math.exp(x-maximum) for x in d];s=math.fsum(e)
        rr.extend((e[j]/s-.2-float(target[j]))**2 for j in range(5))
        if i>=10:
            maximum=max(a);lse=maximum+math.log(math.fsum(math.exp(float(x)-maximum) for x in a))
            aa.append(math.fsum(float(q[i-10,j])*(math.log(float(q[i-10,j]))-float(a[j])+lse) for j in range(5)))
    return math.fsum(rr)/(125*den),math.fsum(aa)/15

def main():
    start=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    cfg=read(CONFIG);signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU accounting budget')))
    signal.alarm(cfg['budget']['CPU_total_seconds'])
    parent=ROOT/cfg['parent_run'];m=read(parent/'metadata.json');assert m['status']=='completed_audited'
    old=ROOT/m['config']['parent_run'];assert read(old/'metadata.json')['status']=='completed_audited'
    inputs=read(parent/'inputs.json');splits=read(parent/'splits.json')
    current={(x['task_id'],x['condition']):x for x in rows(parent/'full_conditions.jsonl')}
    previous={(x['task_id'],x['condition']):x for x in rows(old/'full_conditions.jsonl')}
    entries=[]
    for item in inputs:
        tid=item['task_id']
        for c in cfg['conditions']:
            folder=old if c in ['real_response','shuffled_response'] else parent
            name={'real_response':'U40','shuffled_response':'U40_shuffled'}.get(c,c)
            row=(previous if folder==old else current)[tid,name]
            if folder==old:assert (folder/row['adapters']).resolve()==Path(item['controls'][c]['checkpoint']).resolve()
            path=folder/row['trajectory'];assert sha(path)==row['trajectory_sha256'] and row['steps']==100
            entries.append(dict(task_id=tid,dataset=row['dataset'],condition=c,path=str(path),sha256=sha(path)))
    assert len(entries)==80
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_native_anchor_objective_accounting');run.mkdir()
    for p in [Path(__file__),CONFIG,LITERATURE]:
        dest=run/'source'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    targets_path=parent/'targets.npz'
    meta=dict(status='registered_before_selected_accounting_summaries',registered_UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),CONFIG,LITERATURE,ROOT/'docs/EXPERIMENT_RULES.md']},
        inputs=entries,parent_hashes={str(p):sha(p) for p in [parent/'metadata.json',parent/'audit.json',parent/'inputs.json',parent/'splits.json',targets_path,old/'metadata.json',old/'audit.json']},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        python=sys.version,numpy=np.__version__,environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        command=[sys.executable,*sys.argv],new_GPU_seconds=0,new_fits=0,post_outcome=True,failures=[])
    write(run/'metadata.json',meta);write(run/'registered_metadata.json',meta)
    try:
        bank=np.load(targets_path);perfit=[];arrays=[];maximum=dict(response=0.,anchor=0.,actual_total=0.,independent_response=0.,independent_anchor=0.)
        schedules={};count=0
        for entry in entries:
            tid,c=entry['task_id'],entry['condition'];trace=read(entry['path']);steps=trace['trajectory'];assert len(steps)==100
            split=splits[tid];den=split['denominator'];assert trace['denominator']==den
            packet={key:bank[tid+'__'+key].astype(np.float32) for key in ['real','shuffled','native_anchor']}
            use_target=packet['shuffled' if c.startswith('shuffled') else 'real']
            allowed=set(range(25))|set(split['U40']);E=set(split['E']);values=[]
            rw=float(trace['response_weight']);aw=float(trace.get('anchor_weight',0.))
            assert rw==(0. if c=='anchor_only' else .05) and aw==(1. if c.endswith('anchor') or c=='anchor_only' else 0.)
            identity=[(x['support_permutation'],x['view'],x['auxiliary_indices']) for x in steps]
            if tid not in schedules:schedules[tid]=identity
            else:assert schedules[tid]==identity
            for n,s in enumerate(steps):
                assert s['step']==n and s['view']==n%2
                ids=s['auxiliary_indices'];assert ids==split['schedules']['U40'][n] and set(ids)<=allowed and not set(ids)&E
                assert all(x<25 for x in ids[:10]) and all(x in split['U40'] for x in ids[10:])
                z=np.asarray(s['auxiliary_logits'],dtype=float);assert z.shape==(25,2,5) and np.isfinite(z).all()
                rt=use_target[ids,s['view']];q=packet['native_anchor'][ids[10:]];assert np.all(q>0)
                rr=float(np.mean((np.exp(logp(z[:,1]-z[:,0]))-.2-rt)**2)/den)
                aa=float(np.mean(np.sum(q*(np.log(q.astype(float))-logp(z[10:,0])),axis=1)))
                maximum['response']=max(maximum['response'],abs(rr-s['response_loss']));assert abs(rr-s['response_loss'])<3e-5+1e-3*abs(rr)
                if aw:maximum['anchor']=max(maximum['anchor'],abs(aa-s['anchor_loss']));assert abs(aa-s['anchor_loss'])<3e-6+1e-5*abs(aa)
                actual=s['point_loss']+rw*s['response_loss']+aw*s.get('anchor_loss',0.)
                maximum['actual_total']=max(maximum['actual_total'],abs(actual-s['total_loss']));assert abs(actual-s['total_loss'])<1e-10
                values.append([s['point_loss'],rr,.05*rr,aa,s['point_loss']+.05*rr+aa,s['total_loss']])
                if n>=90:
                    r2,a2=scalar_losses(z[:,0],z[:,1],rt,q,den)
                    maximum['independent_response']=max(maximum['independent_response'],abs(r2-rr));maximum['independent_anchor']=max(maximum['independent_anchor'],abs(a2-aa))
                    assert max(abs(r2-rr),abs(a2-aa))<1e-10
                count+=1
            a=np.asarray(values);arrays.append(a)
            perfit.append(dict(**entry,windows={f'{lo}:{hi}':dict(zip(['point','response','weighted_response','anchor','common','actual_total'],a[lo:hi].mean(0).tolist())) for lo,hi in cfg['analysis']['windows']}))
        assert count==8000 and len(schedules)==16
        np.savez_compressed(run/'per_step_losses.npz',values=np.asarray(arrays),columns=np.array(['point','response','weighted_response','anchor','common','actual_total']))
        write(run/'per_fit_windows.json',perfit)
        def report(items):
            by={d:np.mean(items[d],axis=0).tolist() for d in cfg['datasets']}
            return dict(macro=np.mean(list(by.values()),axis=0).tolist(),by_dataset=by)
        columns=['point','response','weighted_response','anchor','common','actual_total']
        lookup={(x['task_id'],x['condition']):x for x in perfit};macros={};late={};paired={}
        for c in cfg['conditions']:
            macros[c]={}
            for lo,hi in cfg['analysis']['windows']:
                w=f'{lo}:{hi}';groups={d:[list(x['windows'][w].values()) for x in perfit if x['condition']==c and x['dataset']==d] for d in cfg['datasets']}
                macros[c][w]=report(groups)
            groups={d:[np.subtract(list(x['windows']['90:100'].values()),list(x['windows']['70:80'].values())).tolist() for x in perfit if x['condition']==c and x['dataset']==d] for d in cfg['datasets']}
            late[c]=report(groups)
        for on,off in [('real_response_anchor','real_response'),('shuffled_response_anchor','shuffled_response')]:
            groups={d:[] for d in cfg['datasets']};deltas=[]
            for x in perfit:
                if x['condition']!=on:continue
                a=x['windows']['90:100'];b=lookup[x['task_id'],off]['windows']['90:100'];v=np.subtract(list(a.values()),list(b.values()))
                assert abs(v[4]-v[0]-v[2]-v[3])<1e-10
                groups[x['dataset']].append(v.tolist());deltas.append(float(v[4]))
            paired[on+'_minus_'+off]=dict(**report(groups),tasks_lower_common_objective=sum(v<0 for v in deltas),tasks=16)
        # Check a borrowed theoretical guarantee without treating it as a model result.
        g1=np.array([1.,0.]);g2=np.array([-.5,math.sqrt(3)/2]);g=.5*(g1+g2)
        assert abs(float(np.linalg.norm(g))-.5)<1e-14 and np.linalg.norm(g)<1/math.sqrt(2)
        analytic=dict(lower_bound_counterexample=dict(g1=g1.tolist(),g2=g2.tolist(),weights=[.5,.5],actual_norm=float(np.linalg.norm(g)),claimed_general_lower_bound=1/math.sqrt(2)),
                      affine_vs_simplex=dict(g1=[1,0],g2=[2,0],affine_weights=[2,-1],simplex_feasible=False))
        result=dict(status='completed_audited',columns=columns,macros=macros,late_window_change=late,paired_final_window=paired,audit=dict(trace_hashes=80,steps=count,common_schedules=16,max_errors=maximum,independent_final_window_step_checks=800,independent_response_rows=20000,independent_anchor_rows=12000,weighted_objective_decomposition_passed=True),
                    analytic_applicability_checks=analytic,scope=cfg['scope'],limits=cfg['limits'],new_GPU_seconds=0,new_fits=0,new_method_claim=False,goal_complete=False)
        write(run/'summary.json',result);meta.update(status='completed_audited_pending_interpretation',CPU_seconds=time.monotonic()-start,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,summary_sha256=sha(run/'summary.json'))
        assert meta['peak_host_RSS_bytes']<cfg['budget']['host_memory_GiB']*2**30
        write(run/'metadata.json',meta);signal.alarm(0)
        print(json.dumps(dict(run=str(run.relative_to(ROOT)),status=meta['status'],paired_final_window=paired,late_window_change=late,columns=columns,CPU_seconds=meta['CPU_seconds'],audit=result['audit']),ensure_ascii=False),flush=True)
    except BaseException as e:
        meta.update(status='technical_failure',CPU_seconds=time.monotonic()-start);meta['failures'].append(dict(type=type(e).__name__,message=str(e)));write(run/'metadata.json',meta);raise

if __name__=='__main__':main()
