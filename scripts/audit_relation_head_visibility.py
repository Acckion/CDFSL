"""Independent analytic kernel derivative, least-squares projection and gate replay."""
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
II,JJ=np.triu_indices(25,1);Z=np.eye(25)[II]+np.eye(25)[JJ];PROJ=Z@np.linalg.solve(Z.T@Z,Z.T)
def center(a):
    edge=a[II,JJ];res=edge-PROJ@edge;out=np.zeros((25,25));out[II,JJ]=res;out[JJ,II]=res;return out
def kernel_and_gradient(x,target):
    norms=np.linalg.norm(x,axis=1,keepdims=True);f=x/norms;h=center(f@f.T);norm=np.linalg.norm(h);k=h/norm;e=k-target;dh=(e-np.sum(e*k)*k)/norm;dg=center(dh);df=(dg+dg.T)@f;gradient=(df-np.sum(df*f,axis=1,keepdims=True)*f)/norms
    return .5*np.square(e).sum(),gradient
def direction(x,t):
    a=x@t.T;a-=a.mean(axis=1,keepdims=True);return a/np.linalg.norm(a,axis=1,keepdims=True)

def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='computed_pending_audit'
    def timeout(*_):raise TimeoutError('FixedCPUauditlimit')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_max_seconds'])
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(ROOT/m['weights'])==m['weights_sha256'];assert read(run/'smoke.json')['status']=='passed'
    assert m['stages']['compute']['completed_conditions']==32;summary=read(run/'summary.json');assert len(summary['episodes'])==32;records={(r['task_id'],r['condition']):r for r in summary['episodes']};inputs={r['task_id']:r for r in read(run/'inputs.json')};teachers=np.load(ROOT/cfg['teacher_kernel_run']/'teacher_kernels.npz');recomputed=[];maxgrad=0.;maxprojection=0.;maxloss=0.;maxnull=0.
    for row in read(run/'output_records.json'):
        assert sha(run/row['path'])==row['sha256'];r=records[row['task_id'],row['condition']];source=inputs[row['task_id']];assert r['query_rows_used']==[] and r['query_labels_used'] is False
        with np.load(source['path']) as a:x=a['F'][:25].astype(np.float64);t=a['Tnative'].astype(np.float64);native=a['logits'][:25].copy()
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        # The measurement helper canonicalizes its already normalized input again.
        # Reproduce those input bytes before independently deriving the gradient.
        x/=np.linalg.norm(x,axis=1,keepdims=True);target=teachers[row['task_id']+'__'+row['condition']]
        with np.load(run/row['path']) as a:
            for name,v in [('x',x),('t',t),('target',target)]:np.testing.assert_array_equal(v,a[name])
            loss,g=kernel_and_gradient(x,target);gradienterror=float(np.max(abs(g-a['gradient'])));maxgrad=max(maxgrad,gradienterror);assert gradienterror<1e-10
            tc=t-t.mean(0);v=[]
            for i,f in enumerate(x):
                j=tc-(tc@f)[:,None]*f[None,:];weights,_,rank,_=np.linalg.lstsq(j.T,g[i],rcond=1e-10);assert rank==4;v.append(j.T@weights)
            visible=np.stack(v);null=g-visible;error=float(np.max(abs(visible-a['visible'])));maxprojection=max(maxprojection,error);assert error<1e-10;np.testing.assert_allclose(null,a['null'],atol=1e-10,rtol=0)
            assert np.max(abs(np.sum(null*x,axis=1)))<1e-10;assert np.max(abs(null@tc.T))<1e-10;assert abs(loss-r['loss_before'])<1e-12;energy=float(np.sum(visible*visible)/np.sum(g*g));assert abs(energy-r['visible_energy_fraction'])<1e-12
            assert r['rank_per_image']==[4]*25;assert r['expected_random_rank4_energy']==4/511;assert abs(r['visible_enrichment_over_random']-energy/(4/511))<1e-10
            reductions={}
            for name,d in [('full',g),('visible',visible),('null',null)]:
                step=.05*d/np.linalg.norm(d);new=x-step;new/=np.linalg.norm(new,axis=1,keepdims=True);np.testing.assert_allclose(new,a[name+'_features'],atol=1e-12,rtol=0);after,_=kernel_and_gradient(new,target);delta=loss-after;change=float(np.max(abs(direction(new,t)-direction(x,t))));flips=int(np.sum((new@t.T).argmax(1)!=(x@t.T).argmax(1)));ref=r['perturbations'][name]
                err=abs(after-ref['loss_after']);maxloss=max(maxloss,err);assert err<1e-12;assert abs(delta-ref['loss_reduction'])<1e-12;assert abs(change-ref['max_normalized_centered_score_change'])<1e-12;assert flips==ref['support_prediction_flips'];assert abs(ref['pre_normalization_step_norm']-.05)<1e-12;reductions[name]=delta
                if name=='null':maxnull=max(maxnull,change);assert change<1e-10 and flips==0
            ratio=reductions['null']/reductions['full'] if reductions['full']>1e-12 else None
            assert (ratio is None)==(r['null_loss_reduction_fraction_of_full'] is None)
            if ratio is not None:assert abs(ratio-r['null_loss_reduction_fraction_of_full'])<1e-10
            analytic=4*x@t.T;assert int(np.sum(analytic.argmax(1)!=native.argmax(1)))==r['analytic_vs_native_support_prediction_mismatches'];assert abs(np.max(abs(analytic-native))-r['analytic_vs_native_support_logit_max_error'])<1e-12
            recomputed.append(dict(task_id=row['task_id'],dataset=r['dataset'],condition=row['condition'],visible_energy_fraction=energy,ratio=ratio))
    ds=cfg['datasets'];values={c:np.array([[r['visible_energy_fraction'] for r in recomputed if r['condition']==c and r['dataset']==d] for d in ds]) for c in cfg['conditions']};draw=np.random.default_rng(83740).integers(2,size=(4000,4,2))
    for group,v in list(values.items())+[('gap',values['Qwen_scores']-values['Qwen_raw'])]:
        bootstrap=np.stack([v[j][draw[:,j]].mean(1) for j in range(4)]).mean(0);ref=summary['scores_minus_raw_energy'] if group=='gap' else summary['visible_energy'][group];assert abs(v.mean()-ref['mean'])<1e-12;np.testing.assert_allclose(np.quantile(bootstrap,[.025,.975]),ref['CI95'],atol=1e-12,rtol=0)
        for j,d in enumerate(ds):assert abs(v[j].mean()-ref['by_dataset'][d])<1e-12
    gate=cfg['mechanism_gate'];gap=summary['scores_minus_raw_energy'];eligible=sum(r['ratio'] is not None and r['ratio']>=.5 for r in recomputed if r['condition']=='Qwen_raw');checks=[gap['mean']>=.10,gap['CI95'][0]>0,sum(v>0 for v in gap['by_dataset'].values())>=3,eligible>=6,maxnull<1e-10];assert eligible==summary['raw_null_fraction_eligible_episodes'];assert list(summary['gates'].values())==checks and summary['mechanism_gate_passed']==all(checks)
    elapsed=time.monotonic()-start;cpu=m['CPU_prepare_seconds']+m['stages']['compute']['elapsed_seconds']+elapsed;assert cpu<=180
    report=dict(status='passed',conditions=32,independent_analytic_gradients=32,independent_rowwise_least_squares_projections=800,feature_perturbations_replayed=96,max_gradient_error=maxgrad,max_projection_error=maxprojection,max_loss_error=maxloss,max_null_scoredirection_error=maxnull,metrics_intervals_gates_replayed=True,query_features_or_labels_used=False,new_neural_fits=0,GPU_seconds=0,CPU_audit_seconds=elapsed,CPU_total_stage_wall_seconds=cpu,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],limits='Exactfloat64analyticlocalfeaturespacedirectionchecks,notnewneuraltrainingorparameterJacobian/AdamWpathverification. Noqueryclassificationgainclaimed. Haar4/511referenceisdimensionalexpectation,notrandomclassifierperformance.')
    write(run/'audit.json',report);m['status']='completed_audited';m['audit_sha256']=sha(run/'audit.json');write(run/'metadata.json',m);summary['status']='completed_audited';write(run/'summary.json',summary);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
