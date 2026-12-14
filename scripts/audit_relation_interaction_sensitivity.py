"""Independent block ANOVA least squares and analytic feature derivative."""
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
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
I,J=np.triu_indices(25,1);Z=np.eye(25)[I]+np.eye(25)[J];EDGE_PROJ=Z@np.linalg.solve(Z.T@Z,Z.T)
def centered(a):
    v=a[I,J];v=v-EDGE_PROJ@v;b=np.zeros((25,25));b[I,J]=v;b[J,I]=v;return b
def loss_gradient(x,target):
    norms=np.linalg.norm(x,axis=1)[:,None];f=x/norms;h=centered(f@f.T);hn=np.linalg.norm(h);k=h/hn;e=k-target;dg=centered((e-(e*k).sum()*k)/hn);df=(dg+dg.T)@f;g=(df-(df*f).sum(1)[:,None]*f)/norms;return .5*(e*e).sum(),g
def block_interactions(k):
    b=np.zeros_like(k)
    for c in range(5):
        for d in range(5):
            a=k[5*c:5*c+5,5*d:5*d+5]
            if c==d:
                ii,jj=np.triu_indices(5,1);design=np.eye(5)[ii]+np.eye(5)[jj];v=a[ii,jj];v-=design@np.linalg.lstsq(design,v,rcond=None)[0];r=np.zeros((5,5));r[ii,jj]=v;r[jj,ii]=v
            else:
                ii,jj=np.indices((5,5));design=np.concatenate([np.eye(5)[ii.ravel()],np.eye(5)[jj.ravel()]],axis=1);v=a.ravel().copy();r=(v-design@np.linalg.lstsq(design,v,rcond=None)[0]).reshape(5,5)
            b[5*c:5*c+5,5*d:5*d+5]=r
    return b
def unit(x):return x/np.sqrt((x*x).sum(axis=1,keepdims=True))

def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='computed_pending_audit'
    def timeout(*_):raise TimeoutError('FixedCPUauditbudget')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,75)
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(ROOT/m['weights'])==m['weights_sha256'];assert read(run/'smoke.json')['status']=='passed';assert m['stages']['compute']['completed_tasks']==8
    summary=read(run/'summary.json');tasks={t['task_id']:t for t in read(run/'tasks.json')};rr={r['task_id']:r for r in summary['episodes']};kernels=np.load(ROOT/cfg['teacher_kernel_run']/'teacher_kernels.npz');values=[];maxb=0.;maxg=0.;maxs=0.;maxinv=0.
    for rec in read(run/'output_records.json'):
        assert sha(run/rec['path'])==rec['sha256'];t=tasks[rec['task_id']];r=rr[rec['task_id']];assert r['query_rows_used']==[] and r['query_labels_used'] is False;k=kernels[t['task_id']+'__Qwen_raw'];b=block_interactions(k);c=k-b;plus=c+b;minus=c-b;p=np.kron(np.eye(5),np.ones((5,5))/5)
        assert np.linalg.norm(b@p)<1e-12 and np.linalg.norm(p@b)<1e-12;assert abs(np.sum(c*b))<1e-12;assert np.max(abs(np.diag(b)))<1e-12;np.testing.assert_allclose(plus@p,minus@p,atol=1e-12,rtol=0);assert abs(np.linalg.norm(plus)-1)<1e-12 and abs(np.linalg.norm(minus)-1)<1e-12
        with np.load(t['cached']['output']) as z:f=unit(z['frozen_F'][:25].astype(np.float64));native=unit(z['adapted_F'][:25].astype(np.float64))
        fm=p@f;fw=f-fm;am=p@native;aw=native-am;fr=np.sum(fw*fw)/np.sum((fm-f.mean(0))**2);ar=np.sum(aw*aw)/np.sum((am-native.mean(0))**2);gamma=np.sqrt(fr/ar);ss=dict(frozen=f,native=native,frozen_collapsed=unit(fm),native_residual_restored=unit(am+gamma*aw));out={}
        for name,val in [('frozen_within_between_ratio',fr),('native_within_between_ratio',ar),('restoration_gamma',gamma)]:assert abs(r[name]-val)<1e-9
        with np.load(run/rec['path']) as z:
            for name,v in [('K',k),('B',b),('C',c),('plus',plus),('minus',minus)]:err=float(np.max(abs(v-z[name])));maxb=max(maxb,err);assert err<1e-12
            for state,x in ss.items():
                err=float(np.max(abs(x-z[state+'_features'])));maxs=max(maxs,err);assert err<1e-12;lp,gp=loss_gradient(x,plus);lm,gm=loss_gradient(x,minus);error=max(float(np.max(abs(gp-z[state+'_plus_gradient']))),float(np.max(abs(gm-z[state+'_minus_gradient']))));maxg=max(maxg,error);assert error<1e-10
                np_=np.linalg.norm(gp);nm=np.linalg.norm(gm);contrast=np.linalg.norm(gp-gm)/(np_+nm);cos=np.sum(gp*gm)/(np_*nm);out[state]=float(contrast);ref=r['states'][state]
                for key,v in [('contrast',contrast),('cosine',cos),('plus_loss',lp),('minus_loss',lm),('plus_gradient_norm',np_),('minus_gradient_norm',nm)]:assert abs(ref[key]-v)<1e-10
                if state=='frozen_collapsed':maxinv=max(maxinv,float(contrast));assert contrast<1e-10
            assert abs(r['B_energy']-np.sum(b*b))<1e-12;assert abs(r['native_over_frozen']-out['native']/out['frozen'])<1e-10;assert abs(r['restored_over_native']-out['native_residual_restored']/out['native'])<1e-8
            values.append(dict(task_id=t['task_id'],dataset=t['dataset'],B_energy=float(np.sum(b*b)),contrasts=out,native_over_frozen=out['native']/out['frozen'],restored_over_native=out['native_residual_restored']/out['native']))
    draws=np.random.default_rng(83751).integers(2,size=(4000,4,2));ds=cfg['datasets']
    metrics=[(name,lambda r,n=name:r['contrasts'][n]) for name in ['frozen','native','frozen_collapsed','native_residual_restored']]+[('gap',lambda r:r['contrasts']['frozen']-r['contrasts']['native']),('B',lambda r:r['B_energy'])]
    for name,fn in metrics:
        a=np.array([[fn(r) for r in values if r['dataset']==d] for d in ds]);boots=np.stack([a[j][draws[:,j]].mean(1) for j in range(4)]).mean(0);ref=summary['frozen_minus_native'] if name=='gap' else summary['B_energy'] if name=='B' else summary['contrast'][name];assert abs(a.mean()-ref['mean'])<1e-12;np.testing.assert_allclose(np.quantile(boots,[.025,.975]),ref['CI95'],atol=1e-12,rtol=0)
        for j,d in enumerate(ds):assert abs(a[j].mean()-ref['by_dataset'][d])<1e-12
    be=sum(r['B_energy']>=.05 for r in values);atten=sum(r['native_over_frozen']<=.5 for r in values);rest=sum(r['restored_over_native']>=2 for r in values);gap=summary['frozen_minus_native'];checks=[be>=6,atten>=6,rest>=6,sum(v>0 for v in gap['by_dataset'].values())>=3,gap['CI95'][0]>0,maxinv<1e-10];assert list(summary['gates'].values())==checks and summary['mechanism_gate_passed']==all(checks);assert be==summary['eligible_B_episodes'] and atten==summary['attenuated_episodes'] and rest==summary['restored_episodes']
    elapsed=time.monotonic()-start;cpu=m['CPU_prepare_seconds']+m['stages']['compute']['elapsed_seconds']+elapsed;assert cpu<=180
    report=dict(status='passed',block_ANOVA_projections=200,independent_analytic_gradients=64,states=32,max_block_projection_error=maxb,max_feature_state_error=maxs,max_gradient_error=maxg,max_collapsed_gradient_contrast=maxinv,metrics_intervals_gates_replayed=True,query_features_or_labels_used=False,new_neural_training=0,GPU_seconds=0,CPU_audit_seconds=elapsed,CPU_total_stage_wall_seconds=cpu,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],limits='Support-onlylocalfeaturegradientmechanismandcounterfactuals;notparameterJacobianorAdamWproof,noclassificationimprovementclaim. KnownmatrixcalculusandANOVA,notnewgeneraltheorem.')
    write(run/'audit.json',report);m['status']='completed_audited';m['audit_sha256']=sha(run/'audit.json');write(run/'metadata.json',m);summary['status']='completed_audited';write(run/'summary.json',summary);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
