"""Independent feature, objective and outcome audit for cached context-risk control."""
from pathlib import Path
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer
from teacher_reference_span import hwm


def softmax(x):
    e=np.exp(x-x.max(-1,keepdims=True));return e/e.sum(-1,keepdims=True)


def norm(x):
    c=x-x.mean(-1,keepdims=True);return c/np.linalg.norm(c,axis=-1,keepdims=True)


def raw_features(base,q):
    n=norm(base);tp=softmax(q).mean(0);a=n.argmax(1);b=(n+norm(np.log(tp))).argmax(1);top=tp.argmax(1)
    bp=softmax(4*n);i=np.arange(len(a));bs=np.sort(bp,axis=1);ts=np.sort(tp,axis=1)
    old=np.column_stack([bp[i,a],bp[i,b],tp[i,a],tp[i,b],tp[i,top],bp[i,top],bs[:,-1]-bs[:,-2],ts[:,-1]-ts[:,-2],
        -(bp*np.log(bp)).sum(1)/np.log(5),-(tp*np.log(tp)).sum(1)/np.log(5),top==b])
    held=np.stack([q[j%5,j] for j in range(25)]);hit=held.argmax(1)==np.arange(25)//5
    cl=np.array([hit[5*c:5*c+5].sum() for c in range(5)]);lr=np.zeros((5,5))
    for x in range(5):
        for y in range(5):
            if x!=y:
                v=held[:,y]>held[:,x]
                lr[x,y]=np.log((v[5*y:5*y+5].sum()+.5)/(v[5*x:5*x+5].sum()+.5))
    ctx=np.column_stack([np.full(len(a),hit.mean()),np.log((cl[b]+.5)/(5-cl[a]+.5)),lr[a,b]])
    return np.column_stack([old,ctx]),a,b


def main():
    begin=time.monotonic();run=Path(sys.argv[1]).resolve();reg=read(run/'registration.json');cfg=reg['config'];timer(cfg['budget']['CPU_audit_seconds'])
    summary=read(run/'summary.json');desc=read(run/'prediction_descriptors.json')
    write(run/'audit_registration.json',dict(command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__),summary_sha256=sha(run/'summary.json'),
        scope='all608source/target featurepaths,16riskobjectivegradients,352queryfunctions,allpropermetricsandprimaryintervals'))
    for p,h in reg['source_hashes'].items():
        assert sha(run/'source'/Path(p).name)==h
        if sha(p)!=h:
            revision=read(run/'audit_revision.json')
            assert Path(p).resolve()==Path(__file__).resolve()
            assert revision['original_sha256']==h and revision['revised_sha256']==sha(p)==sha(run/'audit_revised_source.py')
    for p,h in reg['input_hashes'].items():assert sha(p)==h
    freeze=read(run/'predictions_frozen_before_truth_join.json');assert not freeze['target_query_labels_used']
    assert freeze['predictions_sha256']==summary['predictions_sha256']==sha(run/'predictions.npz')
    assert freeze['models_sha256']==summary['models_sha256']==sha(run/'models.npz')
    with np.load(run/'models.npz',allow_pickle=False) as z:models={k:z[k] for k in z.files}
    with np.load(run/'training.npz',allow_pickle=False) as z:train={k:z[k] for k in z.files}
    with np.load(run/'predictions.npz',allow_pickle=False) as z:bank={k:z[k] for k in z.files}
    sp=read(ROOT/cfg['source_result']);sr=ROOT/sp['run'];scfg=read(sr/'registration.json')['config']
    tasks=read(ROOT/scfg['paired_tasks_run']/'tasks.json')
    with np.load(sr/'scores.npz',allow_pickle=False) as z:sb={k:z[k] for k in z.files if k.endswith('__teacher') or k.endswith('__full')}
    tp=read(ROOT/cfg['target_result']);tr=ROOT/tp['run']
    with np.load(tr/'profiles_and_scores.npz',allow_pickle=False) as z:tb={k:z[k] for k in z.files if any(k.endswith('__'+s) for s in ['teacher_logits','native_logits','frozen_full_logits'])}
    training=[];functions={}
    for t in tasks:
        for mode in ['uniform','similar']:
            key=t['task_id']+'__'+mode;x,a,b=raw_features(sb[key+'__full'],sb[key+'__teacher'])
            if t['split']=='train':
                ch=a[25:]!=b[25:];y=np.repeat(np.arange(5),5)
                training.append((x[25:][ch],a[25:][ch],b[25:][ch],y[ch],np.full(ch.sum(),mode=='similar',bool)))
            else:functions[key]=(x[25:],a[25:],b[25:])
    for d in desc:
        if d['cohort'].startswith('target_'):
            tid=d['task_id'];col='native_logits' if d['cohort']=='target_joint' else 'frozen_full_logits'
            x,a,b=raw_features(tb[tid+'__'+col],tb[tid+'__teacher_logits']);functions[d['key']]=(x[25:],a[25:],b[25:])
    for col,name in enumerate(['X','A','B','Y','similar']):
        expected=np.concatenate([r[col] for r in training]);np.testing.assert_allclose(train[name],expected,atol=1e-12,rtol=0)
    u=~train['similar'];mu=train['X'][u].mean(0);sd=train['X'][u].std(0);sd[sd<1e-12]=1
    np.testing.assert_allclose(models['mean'],mu,atol=1e-12,rtol=0);np.testing.assert_allclose(models['std'],sd,atol=1e-12,rtol=0)
    heads=0;maxgrad=0.
    for dataarm in ['U','M']:
        weight=u.astype(float) if dataarm=='U' else np.where(u,.5,.5*82/241);eligible=weight>0
        wrong=train['A']!=train['Y'];resc=train['B']==train['Y']
        for variant,cols in [('role',np.arange(11)),('class',np.arange(13)),('pair',np.arange(14)),('prior',np.array([],int))]:
            name=dataarm+'_'+variant;np.testing.assert_array_equal(cols,models[name+'__columns'])
            x=(train['X'][:,cols]-mu[cols])/sd[cols]
            for channel,sel,y,mass in [('r',eligible,wrong,82),('c',eligible&wrong,resc,65)]:
                w=weight[sel]*mass/weight[sel].sum();np.testing.assert_allclose(train[name+'__weights_'+channel],w,rtol=0,atol=1e-12)
                z=np.column_stack([np.ones(sel.sum()),x[sel]]);beta=models[name+'__beta'+('0' if channel=='r' else '1')]
                p=1/(1+np.exp(-(z@beta)));pen=beta.copy();pen[0]=0
                grad=z.T@(w*(p-y[sel]))+pen;err=float(np.max(np.abs(grad)));assert err<1e-5
                maxgrad=max(maxgrad,err);heads+=1
    assert heads==16
    records={r['key']:r for r in summary['episodes']};names=['native','point_fusion',*[f'{d}_{v}' for d in ['U','M'] for v in ['role','class','pair','prior']]]
    for d in desc:
        key=d['key'];x,a,b=functions[key];np.testing.assert_allclose(x,bank[key+'__X'],rtol=0,atol=1e-12)
        np.testing.assert_array_equal(a,bank[key+'__A']);np.testing.assert_array_equal(b,bank[key+'__B'])
        y=np.repeat(np.arange(5),d['n']//5);ch=a!=b;h=ch&(b==y);bad=ch&(a==y);r=records[key]
        assert r['changes']==int(ch.sum()) and r['helpful']==int(h.sum()) and r['harmful']==int(bad.sum())
        assert r['both_wrong']==int((ch&~h&~bad).sum())
        for name in names:
            saved=r['methods'][name]
            if name=='native':sel=np.zeros(len(a),bool)
            elif name=='point_fusion':sel=ch
            else:
                cols=models[name+'__columns'];z=np.column_stack([np.ones(len(a)),(x[:,cols]-mu[cols])/sd[cols]])
                rr=1/(1+np.exp(-(z@models[name+'__beta0'])));cc=1/(1+np.exp(-(z@models[name+'__beta1'])))
                g=rr*cc-(1-rr);p=np.column_stack([1-rr,rr*cc,rr*(1-cc)])
                np.testing.assert_allclose(bank[key+'__'+name+'_rc'],np.column_stack([rr,cc]),rtol=0,atol=1e-12)
                np.testing.assert_allclose(bank[key+'__'+name+'_outcomes'],p,rtol=0,atol=1e-12)
                np.testing.assert_allclose(bank[key+'__'+name+'_gain'],g,rtol=0,atol=1e-12)
                sel=ch&(g>0);typ=np.where(a[ch]==y[ch],0,np.where(b[ch]==y[ch],1,2));expected=np.eye(3)[typ]
                brier=float(((p[ch]-expected)**2).sum());nll=float(-np.log(np.clip(p[ch][np.arange(ch.sum()),typ],1e-12,1)).sum())
                # Independent sigmoid formulas differ by ulps; log(1-r) amplifies
                # this near r=1. Raw probabilities must still agree to1e-12.
                assert abs(saved['Brier_sum']-brier)<1e-10 and abs(saved['NLL_sum']-nll)<1e-6
                assert abs(saved['predicted_gain_sum']-g[ch].sum())<1e-10
                aw=ch&(a!=y);assert saved['A_wrong_count']==aw.sum()
                assert abs(saved['rescue_given_Awrong_prediction_sum']-cc[aw].sum())<1e-10
                gh=g[h];gb=g[bad];wins=float(((gh[:,None]>gb[None])+.5*(gh[:,None]==gb[None])).sum())
                assert saved['within_task_AUC_wins']==wins and saved['within_task_AUC_pairs']==len(gh)*len(gb)
            pred=np.where(sel,b,a);hh=int((sel&h).sum());bb=int((sel&bad).sum());ac=int(sel.sum())
            random=ac/ch.sum()*int(h.sum()-bad.sum()) if ch.any() else 0.
            for field,val in [('correct',int((pred==y).sum())),('accepted',ac),('rescues',hh),('breaks',bb),('outside_pair_accepted',int((sel&ch&~h&~bad).sum()))]:assert saved[field]==val
            assert abs(saved['random_same_count_net']-random)<1e-10 and abs(saved['selection_excess']-(hh-bb-random))<1e-10
    for cohort,agg in summary['aggregate'].items():
        rs=[r for r in records.values() if r['cohort']==cohort]
        assert agg['n']==sum(r['n'] for r in rs)
        for name in names:
            for field in rs[0]['methods'][name]:assert abs(agg['methods'][name][field]-sum(r['methods'][name][field] for r in rs))<1e-8
    draws=np.random.default_rng(20261023).integers(0,20,(4000,4,20))
    for cohort,contrasts in summary['contrasts'].items():
        rs=sorted([r for r in records.values() if r['cohort']==cohort],key=lambda r:(cfg['datasets'].index(r['dataset']),r['episode_id']))
        denom=np.array([r['changes'] for r in rs]).reshape(4,20)
        bd=np.stack([np.take(denom[i],draws[:,i]) for i in range(4)],1).sum((1,2))
        for title,metrics in contrasts.items():
            arm,ctrl=title.split(' minus ')
            for metric,saved in metrics.items():
                field={'accuracy_pp':'correct','Brier':'Brier_sum','selection_excess_pp':'selection_excess'}[metric]
                aa=np.array([r['methods'][arm][field] for r in rs]).reshape(4,20);bb=np.array([r['methods'][ctrl][field] for r in rs]).reshape(4,20)
                ba=np.stack([np.take(aa[i],draws[:,i]) for i in range(4)],1).sum((1,2));bc=np.stack([np.take(bb[i],draws[:,i]) for i in range(4)],1).sum((1,2))
                boot=(ba-bc)/bd if metric=='Brier' else (ba-bc)*100/6000
                np.testing.assert_allclose(saved['descriptive_CI95'],np.quantile(boot,[.025,.975]),rtol=0,atol=1e-10)
                actual=(aa.sum()-bb.sum())/denom.sum() if metric=='Brier' else (aa.sum()-bb.sum())*100/6000
                assert abs(saved['difference']-actual)<1e-10
    # Exact old fitted control is checked independently at its parameter level.
    op=read(ROOT/cfg['old_value_result']);vr=ROOT/op['run']
    with np.load(vr/'models.npz',allow_pickle=False) as z:
        for new,old in [('mean','reference_conditional__mean'),('std','reference_conditional__std'),('U_role__beta0','reference_conditional__beta0'),('U_role__beta1','reference_conditional__beta1')]:
            actual=models[new][:11] if new in ['mean','std'] else models[new]
            np.testing.assert_allclose(actual,z[old],rtol=0,atol=1e-8)
    assert reg['input_hashes']=={p:sha(p) for p in reg['input_hashes']}
    write(run/'audit.json',dict(status='passed',risk_objective_heads_checked=heads,max_objective_gradient=maxgrad,
        source_feature_functions=448,target_feature_functions=160,outcome_functions_replayed=len(desc),
        primary_contrasts_replayed=8,proper_probability_outcomes=3,source_U_role_parameter_replay=True,
        CPU_wall_seconds=time.monotonic()-begin,peak_host_RSS_bytes=hwm(),new_fits=0,GPU_seconds=0))
    print(read(run/'audit.json'))


if __name__=='__main__':main()
