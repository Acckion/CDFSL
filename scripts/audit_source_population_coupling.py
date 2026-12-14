"""Check matched marginals, source labels, risk objectives and held-source decisions."""
from pathlib import Path
import sys,time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer


def norm(x):
    x=x-x.mean(-1,keepdims=True);return x/np.linalg.norm(x,axis=-1,keepdims=True)


def softmax(x):
    x=np.exp(x-x.max(-1,keepdims=True));return x/x.sum(-1,keepdims=True)


def main():
    start=time.monotonic();run=Path(sys.argv[1]).resolve();reg=read(run/'registration.json');cfg=reg['config'];timer(120)
    result=read(run/'summary.json');write(run/'audit_registration.json',dict(command=[sys.executable,*sys.argv],source_sha256=sha(__file__),summary_sha256=sha(run/'summary.json')))
    for p,h in reg['source_hashes'].items():assert sha(p)==sha(run/'source'/Path(p).name)==h
    for p,h in reg['input_hashes'].items():assert sha(p)==h
    with np.load(run/'training.npz') as z:tr={k:z[k] for k in z.files}
    with np.load(run/'validation.npz') as z:va={k:z[k] for k in z.files}
    with np.load(run/'models.npz') as z:m={k:z[k] for k in z.files}
    with np.load(run/'predictions.npz') as z:pred={k:z[k] for k in z.files}
    desc=read(run/'descriptors.json');fr=ROOT/cfg['factorial_run'];fc=read(fr/'registration.json')['config'];pp=read(ROOT/fc['parent_result']);pc=read(ROOT/pp['run']/'registration.json')['config']
    tasks=read(ROOT/pc['paired_tasks_run']/'tasks.json')
    with np.load(fr/'scores_and_predictions.npz') as z:b={k:z[k] for k in z.files}
    cells=['T1R1','T1R4','T4R1','T4R4'];trow=0;vrow=0;case=0;di=0;maxfeature=0.
    for t in tasks:
        for mode in ['uniform','similar']:
            key=t['task_id']+'__'+mode;common=np.ones((5,25),bool)
            for cell in cells:common&=b[key+'__'+cell+'__A']!=b[key+'__'+cell+'__B']
            features={}
            for ci,cell in enumerate(cells):
                ts,rs=int(cell[1]),int(cell[3]);q=b[key+f'__T{ts}'];j=np.arange(25)
                held=np.array([q[k%5,k] for k in j]);hit=held.argmax(1)==j//5;acc=hit.reshape(5,5).sum(1);g=hit.mean()
                r=b[key+f'__R{rs}'];rg=(r[j%5,j].argmax(-1)==j//5).mean()
                for fold in range(5):
                    base=norm(r[fold]);tp=softmax(q[fold]);a=base.argmax(1);bb=(base+norm(q[fold])).argmax(1);top=tp.argmax(1);bp=softmax(4*base)
                    ii=np.arange(50);bs=np.sort(bp,1);tt=np.sort(tp,1)
                    x=np.column_stack([bp[ii,a],bp[ii,bb],tp[ii,a],tp[ii,bb],tp[ii,top],bp[ii,top],bs[:,-1]-bs[:,-2],tt[:,-1]-tt[:,-2],
                        -(bp*np.log(bp)).sum(1)/np.log(5),-(tp*np.log(tp)).sum(1)/np.log(5),top==bb,np.full(50,g),np.log((acc[bb]+.5)/(5-acc[a]+.5))])
                    features[(ci,fold)]=(x[25:],a[25:],bb[25:],g,rg)
            if t['split']=='train':
                for fold,i in zip(*np.nonzero(np.ones((5,25),bool))):
                    for ci in range(4):
                        x,a,bb,g,rg=features[(ci,fold)]
                        error=float(np.max(abs(x[i]-tr['X'][trow])));maxfeature=max(maxfeature,error);assert error<1e-12
                        assert [int(tr[k][trow]) for k in ['A','B','Y']]==[int(a[i]),int(bb[i]),int(i//5)]
                        np.testing.assert_allclose(tr['metadata'][trow],[case,ci,g,rg,t[mode]['rows'][25+i]],rtol=0,atol=1e-12);trow+=1
                    case+=1
            else:
                assert desc[di]['task_id']==t['task_id'] and desc[di]['mode']==mode
                for ci in range(4):
                    for fold in range(5):
                        x,a,bb,g,rg=features[(ci,fold)]
                        for i in np.flatnonzero(a!=bb):
                            np.testing.assert_allclose(va['X'][vrow],x[i],rtol=0,atol=1e-12)
                            assert [int(va[k][vrow]) for k in ['A','B','Y']]==[int(a[i]),int(bb[i]),int(i//5)]
                            np.testing.assert_array_equal(va['metadata'][vrow],[di,ci,fold,i,int(common[fold,i])]);vrow+=1
                di+=1
    assert trow==128000 and case==32000 and vrow==len(va['A']) and di==192
    caseid=tr['metadata'][:,0].astype(int);ci=tr['metadata'][:,1].astype(int);wc=tr['C_weight'];wx=tr['X_weight']
    expected=np.where((ci==0)|(ci==3),.5,0.)/32000;np.testing.assert_allclose(wc,expected,rtol=0,atol=1e-15);np.testing.assert_allclose(wx,np.full(len(ci),.25/32000),rtol=0,atol=1e-15)
    np.testing.assert_allclose(np.bincount(caseid,weights=wc),np.bincount(caseid,weights=wx),rtol=0,atol=1e-15)
    ts=np.array([1,1,4,4])[ci];rs=np.array([1,4,1,4])[ci];correlations={}
    for tag,w in [('C',wc),('X',wx)]:
        cov=np.average((ts-np.average(ts,weights=w))*(rs-np.average(rs,weights=w)),weights=w)
        correlations[tag]=float(cov/np.sqrt(np.average((ts-np.average(ts,weights=w))**2,weights=w)*np.average((rs-np.average(rs,weights=w))**2,weights=w)))
    assert abs(correlations['C']-1)<1e-12 and abs(correlations['X'])<1e-12
    eligible=tr['A']!=tr['B'];mu=np.average(tr['X'],axis=0,weights=wc*eligible);sd=np.sqrt(np.average((tr['X']-mu)**2,axis=0,weights=wc*eligible));sd[sd<1e-12]=1
    np.testing.assert_allclose(m['mean'],mu,rtol=0,atol=1e-12);np.testing.assert_allclose(m['std'],sd,rtol=0,atol=1e-12)
    maxgrad=0.;heads=0;names=['C_class','X_class','C_prior','X_prior']
    for name in names:
        cols=m[name+'__columns'];w=wc if name.startswith('C') else wx;sel=(w>0)&eligible;aw=tr['A']!=tr['Y'];bc=tr['B']==tr['Y'];x=(tr['X'][:,cols]-mu[cols])/sd[cols]
        for ch,use,y,mass in [('0',sel,aw,82),('1',sel&aw,bc,65)]:
            z=np.column_stack([np.ones(use.sum()),x[use]]);beta=m[name+'__beta'+ch];weight=w[use]*mass/w[use].sum();p=1/(1+np.exp(-(z@beta)));pen=beta.copy();pen[0]=0
            error=float(np.max(abs(z.T@(weight*(p-y[use]))+pen)));assert error<1e-5;maxgrad=max(maxgrad,error);heads+=1
        z=np.column_stack([np.ones(len(va['A'])),(va['X'][:,cols]-mu[cols])/sd[cols]])
        pp=np.column_stack([1/(1+np.exp(-(z@m[name+'__beta0']))),1/(1+np.exp(-(z@m[name+'__beta1'])))])
        np.testing.assert_allclose(pp,pred[name],rtol=0,atol=1e-12)
    for row in result['episodes']:
        gi=next(i for i,d in enumerate(desc) if d['task_id']==row['task_id'] and d['mode']==row['mode']);ci=cells.index(row['cell']);use=(va['metadata'][:,0]==gi)&(va['metadata'][:,1]==ci)
        a=va['A'][use];bb=va['B'][use];y=va['Y'][use];h=bb==y;bad=a==y;typ=np.where(bad,0,np.where(h,1,2))
        for name in names:
            r,c=pred[name][use].T;sel=r*c>(1-r);p=np.column_stack([1-r,r*c,r*(1-c)]);saved=row['methods'][name];hh=int((sel&h).sum());ww=int((sel&bad).sum())
            assert saved['correct']==row['base_correct']+hh-ww and saved['rescues']==hh and saved['breaks']==ww and saved['accepted']==sel.sum()
            assert abs(saved['Brier_sum']-((p-np.eye(3)[typ])**2).sum())<1e-10
            assert abs(saved['NLL_sum']+np.log(np.clip(p[np.arange(len(a)),typ],1e-12,1)).sum())<1e-9
    draw=np.random.default_rng(20261023).integers(0,16,(4000,16))
    for mode,group in result['contrasts'].items():
        for cell,saved in group.items():
            rr=[r for r in result['episodes'] if r['mode']==mode and r['cell']==cell]
            z=np.array([[sum(r['methods']['X_class'][k]-r['methods']['C_class'][k] for r in rr if r['focal_class']==c) for k in ['correct','Brier_sum']] for c in range(16)])
            den=np.array([sum(r['changes'] for r in rr if r['focal_class']==c) for c in range(16)]);boot=z[draw].sum(1);bd=den[draw].sum(1)
            np.testing.assert_allclose(saved['accuracy_descriptive_CI95_pp'],np.quantile(boot[:,0]*100/12000,[.025,.975]),rtol=0,atol=1e-10)
            np.testing.assert_allclose(saved['Brier_descriptive_CI95'],np.quantile(boot[:,1]/bd,[.025,.975]),rtol=0,atol=1e-10)
    assert heads==8 and reg['input_hashes']=={p:sha(p) for p in reg['input_hashes']}
    write(run/'audit.json',dict(status='passed',training_rows_replayed=trow,validation_changed_rows_replayed=vrow,source_feature_max_error=maxfeature,risk_heads_checked=heads,
        objective_gradient_max=maxgrad,state_correlations=correlations,held_source_outcome_functions_replayed=len(result['episodes']),all8planned_intervals_replayed=True,
        CPU_wall_seconds=time.monotonic()-start,new_fits=0,GPU_seconds=0,target_outcomes_read=False))
    print(read(run/'audit.json'))


if __name__=='__main__':main()
