"""Independent edge-space projection derivative of archived train-mode kernels."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def metric(a,b):
    an=np.linalg.norm(a);bn=np.linalg.norm(b)
    return dict(contrast=float(np.linalg.norm(a-b)/(an+bn)),plus_norm=float(an),minus_norm=float(bn),cosine=float(np.sum(a*b)/(an*bn)))
def calculus(raw,target):
    n=len(raw);ii,jj=np.triu_indices(n,1);design=np.eye(n)[ii]+np.eye(n)[jj]
    def center(m):
        edge=m[ii,jj];res=edge-design@np.linalg.lstsq(design,edge,rcond=None)[0];a=np.zeros((n,n));a[ii,jj]=res;a[jj,ii]=res;return a
    raw=np.array(raw,dtype=np.float64);norm=np.linalg.norm(raw,axis=1,keepdims=True);f=raw/norm;h=center(f@f.T);hn=np.linalg.norm(h);k=h/hn;e=k-target;dk=center((e-np.sum(e*k)*k)/hn);df=(dk+dk.T)@f;g=df-np.sum(df*f,axis=1,keepdims=True)*f
    return float(.5*np.sum(e*e)),g,k
def close(x,y):
    if isinstance(x,dict):
        assert set(x)==set(y)
        for k in x:close(x[k],y[k])
    elif isinstance(x,(list,tuple)):np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-10)
    elif isinstance(x,(bool,int,str)) or x is None:assert x==y
    else:assert abs(x-y)<1e-10*max(1,abs(x))
def stats(cfg,tasks,values):
    a=np.array([[values[t['task_id']] for t in tasks if t['dataset']==d] for d in cfg['datasets']]);draw=np.random.default_rng(83780).integers(2,size=(4000,4,2));b=sum(a[j][draw[:,j]].mean(1) for j in range(4))/4
    return dict(mean=float(a.mean()),CI95=np.quantile(b,[.025,.975]).tolist(),by_dataset={d:float(a[j].mean()) for j,d in enumerate(cfg['datasets'])})
def audit(run):
    start=time.monotonic()
    def stop(*_):raise TimeoutError('Fixed60secondauditbudget')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,60);m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='computed_pending_audit'
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(ROOT/m['weights'])==m['weights_sha256'];source=ROOT/cfg['source_run'];target=ROOT/cfg['target_run'];tasks=read(run/'tasks.json');tt=read(run/'target_records.json');summary=read(run/'summary.json');lookup={(r['task_id'],r['condition']):r for r in summary['episodes']};records=[];replays=0;max_loss_error=0.;max_metric_error=0.;first={}
    with np.load(source/'teacher_kernels.npz') as kernels:
        for r in read(run/'input_records.json'):
            tid=r['task_id'];condition=r['condition'];out=lookup[tid,condition];assert out['dataset']==r['dataset'];tr=read(source/r['trajectory'])['trajectory'];assert len(tr)==100;assert not r['query_labels_passed_to_model'] and not r['query_images_used_for_training'] and not r['teacher_query_features_used']
            with np.load(source/r['vectors']) as z:raw=z['student_raw_visual'].copy()
            assert raw.shape==(100,25,512) and raw.dtype==np.float32 and np.isfinite(raw).all()
            with np.load(target/tt[tid]['path']) as z:plus=z['plus'].copy();minus=z['minus'].copy()
            computed=[];assert [v['step'] for v in out['steps']]==cfg['steps']
            for s in out['steps']:
                step=s['step'];row=tr[step];order=np.array(row['support_permutation']);assert sorted(order.tolist())==list(range(25));x=raw[step][np.argsort(order)]
                if step==0:
                    if tid in first:np.testing.assert_array_equal(x,first[tid])
                    else:first[tid]=x.copy()
                lp,gp,k=calculus(x,plus);lm,gm,_=calculus(x,minus);mm=metric(gp,gm);max_metric_error=max(max_metric_error,abs(mm['contrast']-s['unit_feature_metric']['contrast']));close(mm,s['unit_feature_metric']);close(dict(plus=lp,minus=lm),s['counterfactual_losses']);f=x.astype(np.float64);f/=np.linalg.norm(f,axis=1,keepdims=True);means=np.array([f[5*c:5*c+5].mean(0) for c in range(5)]);w=sum(np.square(f[5*c:5*c+5]-means[c]).sum() for c in range(5));b=5*np.square(means-means.mean(0)).sum();close(float(w/b),s['within_between_energy_ratio']);actual=.5*np.square(k-kernels[tid+'__'+condition].astype(np.float32)).sum();error=abs(actual-row['relation_loss']);assert error<1e-5 and abs(actual-s['replayed_relation_loss'])<1e-5;close(row['relation_loss'],s['actual_relation_loss']);assert s['replay_error']<=1e-5;max_loss_error=max(max_loss_error,float(error));computed.append((step,mm['contrast']));replays+=1
            initial=computed[0][1];late=float(np.mean([v for step,v in computed if step in cfg['late_steps']]));close(initial,out['initial']);close(late,out['late']);close(late/initial,out['late_over_initial']);records.append(dict(task_id=tid,condition=condition,initial=initial,late=late))
    for c in cfg['conditions']:
        rr={r['task_id']:r for r in records if r['condition']==c};initial={k:r['initial'] for k,r in rr.items()};late={k:r['late'] for k,r in rr.items()};gap={k:initial[k]-late[k] for k in rr};gg=stats(cfg,tasks,gap);count=sum(late[k]<=.5*initial[k] for k in rr);gates=dict(six_attenuated=count>=6,three_positive_domains=sum(v>0 for v in gg['by_dataset'].values())>=3,gap_CI_positive=gg['CI95'][0]>0);ref=dict(initial=stats(cfg,tasks,initial),late=stats(cfg,tasks,late),initial_minus_late=gg,attenuated_episodes=count,gates=gates,passed=all(gates.values()));close(ref,summary['conditions'][c])
    assert summary['primary_gate_passed']==summary['conditions']['Qwen_raw']['passed'];elapsed=time.monotonic()-start;total=m['CPU_prepare_seconds']+m['CPU_compute_seconds']+elapsed;assert total<=180
    report=dict(status='passed',tasks=8,conditions=4,training_feature_states_replayed=replays,analytic_gradient_pairs_replayed=replays,max_unit_feature_contrast_error=max_metric_error,max_independent_FP64_vs_saved_FP32_loss_error=max_loss_error,permutation_and_initial_cross_arm_identity_verified=True,statistics_and_gates_replayed=True,GPU_seconds=0,new_training=0,query_images_features_labels_used=False,CPU_audit_seconds=elapsed,CPU_total_stage_wall_seconds=total,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],limits='Independentarchivedfeaturecalculusandloss/permutation/statisticsreplay.Nooriginalneuralforward,parameterbackward,AdamWfunctionalupdateorclassificationreproduction.CE-onlynativetrajectorynotavailableandnotsubstituted.')
    write(run/'audit.json',report);m['status']='completed_audited';m['audit_sha256']=sha(run/'audit.json');write(run/'metadata.json',m);summary['status']='completed_audited';write(run/'summary.json',summary);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
