"""Independently replay score permutations, integer counts, bootstrap and gates."""
import argparse
import hashlib
import itertools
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
def normalize(x):
    x=np.array(x,dtype=np.float64);x-=np.mean(x,axis=1,keepdims=True);return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)

def audit(run):
    started=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='completed_pending_audit'
    def timeout(*_):raise TimeoutError('Fixed independent audit cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_max_seconds'])
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    result=read(run/'summary.json');records=read(run/'records.json');rows=result['episodes'];assert len(rows)==len(records)==384
    sources=read(ROOT/cfg['source_run']/'tasks.json');targets=read(ROOT/cfg['target_scores_run']/'tasks.json')
    by_task={t['task_id']:t for t in sources+targets};total=0;agreement=0;dcount=0;comparison=0;rebuilt=[]
    for rec,row in zip(records,rows):
        assert (rec['task_id'],rec['cohort'],rec['bank'])==(row['task_id'],row['cohort'],row['bank']);path=run/rec['path'];assert sha(path)==rec['sha256'];task=by_task[row['task_id']]
        if row['cohort']=='target':
            assert task['dataset']==row['dataset'] and row['cluster'] is None
            with np.load(ROOT/cfg['target_scores_run']/'scores'/f"{row['task_id']}.npz") as z:base=normalize(z['native' if row['bank']=='native' else 'F0_ridge'])[25:];teacher=normalize(z['V_ridge'])[25:]
            truth=np.repeat(np.arange(5),15)
        else:
            assert task['split']==row['cohort'] and task['focal_class']==row['cluster']
            with np.load(ROOT/cfg['source_run']/'outputs'/f"{row['task_id']}.npz") as z:base=normalize(z['CLIP_scores'])[25:];teacher=normalize(z['Qwen_scores'])[25:]
            truth=np.repeat(np.arange(5),5)
        n=len(truth);disagreement=base.argmax(1)!=teacher.argmax(1);real=(.5*(base+teacher)).argmax(1);pp=[]
        for i in range(n):
            t=teacher[i];winner=int(np.argmax(t));tail=[j for j in range(5) if j!=winner];tie=sum(t==t[winner])>1;pred=[]
            for order in itertools.permutations(tail):
                v=t.copy()
                if not tie:v[tail]=t[list(order)]
                assert v.argmax()==winner and np.array_equal(np.sort(v),np.sort(t))
                q=int(np.argmax(.5*(base[i]+v)));pred.append(q)
                if not disagreement[i]:assert q==winner==real[i]
            pp.append(pred)
        perm=np.asarray(pp).T;e=24*(real==truth).astype(np.int64)-np.count_nonzero(perm==truth,axis=0)
        assert np.all(e[~disagreement]==0);counts=[n,int(disagreement.sum()),int(e.sum()),int((base.argmax(1)==truth).sum()),int((teacher.argmax(1)==truth).sum()),int((real==truth).sum()),int((perm==truth).sum())]
        assert counts==row['counts'] and row['agreement_invariant_failures']==0
        np.testing.assert_allclose(counts[2]/(24*n),(counts[1]/n)*(counts[2]/(24*counts[1])) if counts[1] else 0,atol=1e-15)
        with np.load(path) as z:
            np.testing.assert_allclose(base,z['base'],atol=1e-15,rtol=0);np.testing.assert_allclose(teacher,z['teacher'],atol=1e-15,rtol=0)
            for key,v in [('disagreement',disagreement),('real',real),('permuted',perm),('effect24',e)]:np.testing.assert_array_equal(v,z[key])
        rebuilt.append(dict(row,counts=counts));total+=24*n;agreement+=int((~disagreement).sum());dcount+=int(disagreement.sum());comparison+=1
    names=['disagreement_rate_pp','conditional_effect_pp','total_effect_pp','base_accuracy_pp','teacher_accuracy_pp','fusion_accuracy_pp','permuted_accuracy_pp']
    def values(a):
        a=np.asarray(a,dtype=float);n=a[...,0];d=a[...,1];e=a[...,2];assert np.all(d>0)
        return dict(zip(names,[100*d/n,100*e/d/24,100*e/n/24,100*a[...,3]/n,100*a[...,4]/n,100*a[...,5]/n,100*a[...,6]/n/24]))
    def interval(x):return np.percentile(x,[2.5,97.5])
    points={};boots={};seed=cfg['statistics']['seed'];B=cfg['statistics']['bootstrap_samples']
    for si,cohort in enumerate(['train','validation','target_frozen','target_native']):
        if si<2:
            c=64 if si==0 else 16;groups=[[r for r in rebuilt if r['cohort']==cohort and r['cluster']==j] for j in range(c)];assert all(len(g)==(2 if si==0 else 6) for g in groups)
            a=np.array([np.sum([r['counts'] for r in g],axis=0) for g in groups]);draw=np.random.default_rng(np.random.SeedSequence([seed,si])).integers(c,size=(B,c));sample=a[draw].sum(axis=1);point=a.sum(axis=0)
        else:
            bank='frozen' if si==2 else 'native';groups=[[r for r in rebuilt if r['cohort']=='target' and r['bank']==bank and r['dataset']==d and r['episode_id'] in cfg['target_primary_episode_ids']] for d in cfg['datasets']];assert all(len(g)==18 for g in groups)
            a=np.array([[r['counts'] for r in g] for g in groups]);draw=np.random.default_rng(np.random.SeedSequence([seed,2])).integers(18,size=(B,4,18));sample=np.sum(np.stack([a[j][draw[:,j]].sum(axis=1) for j in range(4)]),axis=0);point=a.sum(axis=(0,1))
            for j,d in enumerate(cfg['datasets']):
                for k,v in values(a[j].sum(axis=0)).items():np.testing.assert_allclose(v,result['cohorts'][cohort]['by_dataset'][d][k],atol=1e-12,rtol=0)
        points[cohort]=values(point);boots[cohort]=values(sample)
        for k in names:
            np.testing.assert_allclose(points[cohort][k],result['cohorts'][cohort][k]['mean_pp'],atol=1e-12,rtol=0);np.testing.assert_allclose(interval(boots[cohort][k]),result['cohorts'][cohort][k]['CI95_pp'],atol=1e-12,rtol=0)
    for bank in ['frozen','native']:
        for mode,storage in [('point',points),('boot',boots)]:
            s=storage['validation'];t=storage['target_'+bank];p=s['disagreement_rate_pp']/100;q=t['disagreement_rate_pp']/100;g=s['conditional_effect_pp'];h=t['conditional_effect_pp']
            v={'disagreement_gap_pp':100*(q-p),'effect_gap_pp':q*h-p*g,'rate_component_pp':(q-p)*(h+g)/2,'conditional_component_pp':(h-g)*(p+q)/2}
            np.testing.assert_allclose(v['effect_gap_pp'],v['rate_component_pp']+v['conditional_component_pp'],atol=1e-12,rtol=0)
            for k,z in v.items():np.testing.assert_allclose(z if mode=='point' else interval(z),result['contrasts'][bank][k]['mean_pp' if mode=='point' else 'CI95_pp'],atol=1e-12,rtol=0)
            if mode=='point':
                ratio=float(v['rate_component_pp']/v['effect_gap_pp']) if v['effect_gap_pp']>0 else None;assert ratio==result['contrasts'][bank]['rate_component_share'] or (ratio is not None and abs(ratio-result['contrasts'][bank]['rate_component_share'])<1e-12)
    p=result['contrasts']['frozen'];gates=dict(disagreement_gap_pp_mean=p['disagreement_gap_pp']['mean_pp']>=10,disagreement_gap_pp_CI=p['disagreement_gap_pp']['CI95_pp'][0]>0,rate_component_pp_mean=p['rate_component_pp']['mean_pp']>=.5,rate_component_pp_CI=p['rate_component_pp']['CI95_pp'][0]>0,positive_total_gap=p['effect_gap_pp']['mean_pp']>0,rate_share_at_least_half=p['rate_component_share'] is not None and p['rate_component_share']>=.5,agreement_invariants=True)
    assert gates==result['gates'] and all(gates.values())==result['continue_gate_met']
    elapsed=time.monotonic()-started;cpu=m['CPU_prepare_seconds']+m['stages']['analysis']['elapsed_seconds']+elapsed;assert cpu<cfg['budget']['CPU_total_seconds']
    report=dict(status='passed',conditions=comparison,counterfactual_vectors=total,agreement_rows=agreement,disagreement_rows=dcount,agreement_invariant_failures=0,all_count_and_interval_gates_replayed=True,CPU_audit_seconds=elapsed,CPU_total_seconds=cpu,GPU_seconds=0,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],limits='Independent permutation/count/algebra/bootstrap audit; existing encoder/readout provenance inherited, no new neural forward or population transport proof.')
    write(run/'audit.json',report);m['status']='completed_audited';m['audit_sha256']=sha(run/'audit.json');write(run/'metadata.json',m);result['status']='completed_audited';write(run/'summary.json',result);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
