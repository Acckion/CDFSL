"""Source-only matched-marginal refit; no target labels or target predictions."""
from datetime import datetime,timezone
import os,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer
from reference_conditional_value import roles
from teacher_reference_span import probability,hwm
from source_context_value import weighted_fit,sig

CONFIG=ROOT/'experiments/configs/source_population_coupling.json';RUN_PATH=None
CELLS=['T1R1','T1R4','T4R1','T4R4'];ARMS=['C_class','X_class','C_prior','X_prior']


def make_data(fr):
    cfg=read(fr/'registration.json')['config'];pp=read(ROOT/cfg['parent_result']);pc=read(ROOT/pp['run']/'registration.json')['config']
    tasks=read(ROOT/pc['paired_tasks_run']/'tasks.json')
    with np.load(fr/'scores_and_predictions.npz',allow_pickle=False) as z:bank={k:z[k] for k in z.files}
    train=[];val=[];descs=[];case=0
    for t in tasks:
        for mode in ['uniform','similar']:
            key=t['task_id']+'__'+mode;common=np.ones((5,25),bool)
            for cell in CELLS:common&=bank[key+'__'+cell+'__A']!=bank[key+'__'+cell+'__B']
            context={}
            for ts in [1,4]:
                q=bank[key+f'__T{ts}'];j=np.arange(25);hit=q[j%5,j].argmax(-1)==j//5
                context[ts]=(hit.mean(),hit.reshape(5,5).sum(1))
            rec_ctx={}
            for rs in [1,4]:
                r=bank[key+f'__R{rs}'];j=np.arange(25);rec_ctx[rs]=(r[j%5,j].argmax(-1)==j//5).mean()
            cache={}
            for ci,cell in enumerate(CELLS):
                ts,rs=int(cell[1]),int(cell[3]);g,acc=context[ts]
                for fold in range(5):
                    x,a,b=roles(bank[key+f'__R{rs}'][fold],probability(bank[key+f'__T{ts}'][fold]))
                    x=np.column_stack([x,np.full(50,g),np.log((acc[b]+.5)/(5-acc[a]+.5))])
                    cache[(ci,fold)]=(x[25:],a[25:],b[25:])
            if t['split']=='train':
                for fold,i in zip(*np.nonzero(np.ones((5,25),bool))):
                    for ci,cell in enumerate(CELLS):
                        x,a,b=cache[(ci,int(fold))];ts,rs=int(cell[1]),int(cell[3])
                        train.append((x[i],int(a[i]),int(b[i]),int(i//5),case,ci,context[ts][0],rec_ctx[rs],int(t[mode]['rows'][25+i])))
                    case+=1
            else:
                descs.append(dict(task_id=t['task_id'],mode=mode,focal_class=t['focal_class']))
                taskindex=len(descs)-1
                for ci,cell in enumerate(CELLS):
                    for fold in range(5):
                        x,a,b=cache[(ci,fold)]
                        for i in np.flatnonzero(a!=b):val.append((x[i],int(a[i]),int(b[i]),int(i//5),taskindex,ci,fold,int(i),bool(common[fold,i])))
    def arrays(rows):
        return dict(X=np.stack([r[0] for r in rows]),A=np.array([r[1] for r in rows]),B=np.array([r[2] for r in rows]),Y=np.array([r[3] for r in rows]),
            metadata=np.array([r[4:] for r in rows]))
    return arrays(train),arrays(val),descs


def evaluate(data,pred,descs,parent):
    rows=[];parents={(r['task_id'],r['mode']):r for r in parent['episodes']}
    for gi,d in enumerate(descs):
        for ci,cell in enumerate(CELLS):
            use=(data['metadata'][:,0]==gi)&(data['metadata'][:,1]==ci);a=data['A'][use];b=data['B'][use];y=data['Y'][use]
            h=b==y;bad=a==y;outtype=np.where(bad,0,np.where(h,1,2));base=parents[(d['task_id'],d['mode'])]['full'][cell]
            rec=dict(**d,cell=cell,n=125,changes=len(a),base_correct=base['base_correct'],point_correct=base['fusion_correct'],methods={})
            assert len(a)==base['changes']
            for name in ARMS:
                r,c=pred[name][use].T;gain=r*c-(1-r);sel=gain>0;hh=int((sel&h).sum());bb=int((sel&bad).sum());accepted=int(sel.sum())
                p=np.column_stack([1-r,r*c,r*(1-c)]);random=accepted/len(a)*int(h.sum()-bad.sum()) if len(a) else 0.
                rec['methods'][name]=dict(correct=base['base_correct']+hh-bb,rescues=hh,breaks=bb,accepted=accepted,
                    Brier_sum=float(((p-np.eye(3)[outtype])**2).sum()),NLL_sum=float(-np.log(np.clip(p[np.arange(len(a)),outtype],1e-12,1)).sum()),
                    selection_excess=float(hh-bb-random))
            rows.append(rec)
    aggregate={}
    for mode in ['uniform','similar']:
        aggregate[mode]={}
        for cell in CELLS:
            rr=[r for r in rows if r['mode']==mode and r['cell']==cell];nc=sum(r['changes'] for r in rr)
            a=dict(n=sum(r['n'] for r in rr),changes=nc,base_correct=sum(r['base_correct'] for r in rr),point_correct=sum(r['point_correct'] for r in rr),methods={})
            for name in ARMS:
                z={k:sum(r['methods'][name][k] for r in rr) for k in rr[0]['methods'][name]};z['mean_Brier']=z['Brier_sum']/nc;z['mean_NLL']=z['NLL_sum']/nc;a['methods'][name]=z
            aggregate[mode][cell]=a
    return aggregate,rows


def contrasts(rows):
    draw=np.random.default_rng(20261023).integers(0,16,(4000,16));out={}
    for mode in ['uniform','similar']:
        out[mode]={}
        for cell in CELLS:
            rr=[r for r in rows if r['mode']==mode and r['cell']==cell];z=np.array([[sum(r['methods']['X_class'][f]-r['methods']['C_class'][f] for r in rr if r['focal_class']==c) for f in ['correct','Brier_sum']] for c in range(16)])
            den=np.array([sum(r['changes'] for r in rr if r['focal_class']==c) for c in range(16)]);boot=z[draw].sum(1);bd=den[draw].sum(1)
            out[mode][cell]=dict(accuracy_delta_pp=float(z[:,0].sum()*100/12000),accuracy_descriptive_CI95_pp=np.quantile(boot[:,0]*100/12000,[.025,.975]).tolist(),
                Brier_delta=float(z[:,1].sum()/den.sum()),Brier_descriptive_CI95=np.quantile(boot[:,1]/bd,[.025,.975]).tolist())
    return out


def main():
    global RUN_PATH
    start=time.monotonic();cfg=read(CONFIG);timer(120);assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    fr=ROOT/cfg['factorial_run'];assert read(fr/'audit.json')['status']=='passed'
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_population_coupling');run.mkdir();RUN_PATH=run;(run/'source').mkdir()
    sources=[Path(__file__),CONFIG,ROOT/cfg['literature'],ROOT/'scripts/source_context_value.py',ROOT/'scripts/reference_conditional_value.py',
        ROOT/'scripts/teacher_reference_span.py',ROOT/'scripts/run_kd_readout_replication.py',ROOT/'scripts/audit_source_population_coupling.py',ROOT/'docs/EXPERIMENT_RULES.md']
    for p in sources:shutil.copy2(p,run/'source'/p.name)
    pins={str(fr/f):sha(fr/f) for f in ['registration.json','summary.json','audit.json','scores_and_predictions.npz','common_crossed_case_availability.json']}
    write(run/'registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),config=cfg,input_hashes=pins,source_hashes={str(p):sha(p) for p in sources},
        command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,
        threads={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},source_train_query_labels_for_risk_fit=True,target_outcomes_read=False))
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    train,val,descs=make_data(fr);assert len(train['A'])==32000*4
    ci=train['metadata'][:,1].astype(int);case=train['metadata'][:,0].astype(int)
    cweight=np.where((ci==0)|(ci==3),.5,0.)/32000;xweight=np.full(len(ci),.25/32000)
    np.testing.assert_allclose(np.bincount(case,weights=cweight),np.bincount(case,weights=xweight),atol=1e-15,rtol=0)
    for marginal in [[0,1],[0,2]]:
        mask=np.isin(ci,marginal);assert abs(cweight[mask].sum()-.5)<1e-12 and abs(xweight[mask].sum()-.5)<1e-12
    eligible=train['A']!=train['B'];cw0=cweight*eligible
    mu=np.average(train['X'],axis=0,weights=cw0);sd=np.sqrt(np.average((train['X']-mu)**2,axis=0,weights=cw0));sd[sd<1e-12]=1
    aw=train['A']!=train['Y'];bc=train['B']==train['Y'];models={};saved=dict(mean=mu,std=sd);fits={}
    for name in ARMS:
        cols=np.arange(13) if name.endswith('class') else np.array([],int);weight=cweight if name.startswith('C') else xweight
        use=(weight>0)&eligible;z=(train['X'][:,cols]-mu[cols])/sd[cols]
        rw=weight[use]*82/weight[use].sum();cw=weight[use&aw]*65/weight[use&aw].sum()
        b0,r0=weighted_fit(z[use],aw[use],rw);b1,r1=weighted_fit(z[use&aw],bc[use&aw],cw);fits[name]=[r0,r1]
        models[name]=(cols,b0,b1)
        for k,v in [('columns',cols),('beta0',b0),('beta1',b1)]:saved[name+'__'+k]=v
    np.savez_compressed(run/'training.npz',**train,C_weight=cweight,X_weight=xweight);np.savez_compressed(run/'validation.npz',**val)
    np.savez_compressed(run/'models.npz',**saved);write(run/'descriptors.json',descs)
    write(run/'models_frozen_before_validation_outcomes.json',dict(model_sha256=sha(run/'models.npz'),training_sha256=sha(run/'training.npz'),real_heads=8,target_labels_used=False))
    pred={}
    for name,(cols,b0,b1) in models.items():
        z=np.column_stack([np.ones(len(val['A'])),(val['X'][:,cols]-mu[cols])/sd[cols]])
        pred[name]=np.column_stack([sig(z@b0),sig(z@b1)])
    np.savez_compressed(run/'predictions.npz',**pred);write(run/'predictions_frozen_before_validation_recount.json',dict(predictions_sha256=sha(run/'predictions.npz'),model_sha256=sha(run/'models.npz'),target_outcomes_read=False))
    agg,rows=evaluate(val,pred,descs,read(fr/'summary.json'))
    coeff={name:dict(global_r=float(b0[12]),global_c=float(b1[12])) for name,(cols,b0,b1) in models.items() if len(cols)}
    assert pins=={p:sha(p) for p in pins};assert hwm()<512*1024**2
    result=dict(status='completed_checked',aggregate=agg,episodes=rows,contrasts=contrasts(rows),global_coefficients=coeff,fit_records=fits,
        marginal_control=dict(train_casefolds=32000,unique_source_images=len(set(train['metadata'][:,4])),all_state_rows=128000,raw_case_weights_identical=True,raw_teacher_state_marginals_identical=True,raw_receiver_state_marginals_identical=True,
            eligible_event_marginals_matched=False,eligible_events=int(eligible.sum()),coupling_correlation_C=1.,coupling_correlation_X=0.),models_sha256=sha(run/'models.npz'),predictions_sha256=sha(run/'predictions.npz'),
        resources=dict(CPU_wall_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm(),real_risk_heads=8,new_image_heads=0,GPU_seconds=0,new_neural_fits=0),
        target_outcomes_read=False,confirmation=False,new_method_claim=False,goal_complete=False)
    write(run/'summary.json',result);print(str(run.relative_to(ROOT)));print(coeff);print({mode:{cell:{m:z['correct'] for m,z in a['methods'].items()} for cell,a in group.items()} for mode,group in agg.items()})


if __name__=='__main__':
    try:main()
    except BaseException as e:
        if RUN_PATH is not None:write(RUN_PATH/'technical_failure.json',dict(type=type(e).__name__,message=str(e)))
        raise
