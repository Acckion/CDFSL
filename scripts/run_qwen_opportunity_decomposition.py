"""Cache-only rate/conditional-effect decomposition; no fitting or neural forward."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from run_nonwinner_score_evidence import variants
from run_observer_readout_match import unit

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/qwen_opportunity_decomposition.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def timer(seconds):
    def stop(*_):raise TimeoutError(f'Fixed CPU cap {seconds}s')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,seconds)

def predictions(b,t):
    d=b.argmax(1)!=t.argmax(1);real=(.5*(b+t)).argmax(1)
    perm=np.stack([(.5*(b[i]+variants(t[i],1)[0])).argmax(1) for i in range(len(b))],axis=1)
    assert np.all(real[~d]==b[~d].argmax(1)) and np.all(perm[:,~d]==real[~d])
    return d,real,perm

def smoke():
    r=np.random.default_rng(83650);b=unit(r.normal(size=(100,5)));t=unit(r.normal(size=(100,5)))
    b=np.concatenate([b,b,np.array([[1.,1,0,-1,-1],[1,0,0,0,-1]])]);t=np.concatenate([t,b[:100],np.array([[1.,1,0,-1,-1],[-1,0,0,0,1.]])])
    d,real,perm=predictions(b,t);assert (~d).sum()>=101 and d.any()
    y=np.arange(len(b))%5;e=24*(real==y).astype(np.int64)-(perm==y).sum(0)
    assert e[~d].sum()==0 and e.sum()==e[d].sum()
    np.testing.assert_allclose(e.mean()/24,d.mean()*e[d].mean()/24,atol=1e-15)
    ps,pt,gs,gt=.05,.3,.02,.06
    assert abs(pt*gt-ps*gs-((pt-ps)*(gt+gs)+(gt-gs)*(pt+ps))/2)<1e-15
    return dict(status='passed',agreement_rows=int((~d).sum()),tie_and_disagreement_cases=True,product_and_decomposition=True)

def prepare():
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_max_seconds']);checks=smoke();parents=[]
    for key in ['source_run','target_scores_run','target_counterfactual_run']:
        folder=ROOT/cfg[key];assert read(folder/'metadata.json')['status']=='completed_audited' and read(folder/'audit.json')['status']=='passed'
        parents += [folder/f for f in ['metadata.json','audit.json','tasks.json','summary.json']]
        rf='score_records.json' if key=='target_scores_run' else 'records.json';parents.append(folder/rf)
        for rec in read(folder/rf):
            path=folder/('scores' if key=='target_scores_run' else 'outputs')/(rec['task_id']+'.npz');assert sha(path)==rec['sha256'];parents.append(path)
    paths=['scripts/run_qwen_opportunity_decomposition.py','scripts/audit_qwen_opportunity_decomposition.py','scripts/run_nonwinner_score_evidence.py','scripts/run_observer_readout_match.py',str(CONFIG.relative_to(ROOT)),'docs/literature/qwen_opportunity_decomposition_20261020.json','docs/EXPERIMENT_RULES.md']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_qwen_opportunity_decomposition');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'smoke.json',checks)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'metadata.json',dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in paths},parent_hashes={str(p):sha(p) for p in parents},git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-start,stages={},failures=[]))
    signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)

def check(run,m):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h

def metrics(counts):
    n,d,e,bc,tc,rc,pc=np.moveaxis(np.asarray(counts,dtype=np.float64),-1,0)
    assert np.all(d>0)
    return {'disagreement_rate_pp':100*d/n,'conditional_effect_pp':100*e/(24*d),'total_effect_pp':100*e/(24*n),'base_accuracy_pp':100*bc/n,'teacher_accuracy_pp':100*tc/n,'fusion_accuracy_pp':100*rc/n,'permuted_accuracy_pp':100*pc/(24*n)}

def summarize(rows,cfg):
    B=cfg['statistics']['bootstrap_samples'];seed=cfg['statistics']['seed'];out={};samples={};points={}
    def stat(point,boots):return dict(mean_pp=float(point),CI95_pp=np.quantile(boots,[.025,.975]).tolist())
    for si,split in enumerate(['train','validation']):
        rr=[r for r in rows if r['cohort']==split];c=64 if si==0 else 16
        a=np.array([np.sum([r['counts'] for r in rr if r['cluster']==k],axis=0) for k in range(c)],np.int64)
        draws=np.random.default_rng(np.random.SeedSequence([seed,si])).integers(0,c,(B,c))
        p=metrics(a.sum(0));s=metrics(a[draws].sum(1));points[split]=p;samples[split]=s;out[split]={k:stat(p[k],s[k]) for k in p}
    draws=np.random.default_rng(np.random.SeedSequence([seed,2])).integers(0,18,(B,4,18))
    for bank in ['frozen','native']:
        rr=[r for r in rows if r['cohort']=='target' and r['bank']==bank and r['episode_id'] in cfg['target_primary_episode_ids']]
        a=np.array([[r['counts'] for r in rr if r['dataset']==d] for d in cfg['datasets']],np.int64);assert a.shape==(4,18,7)
        p=metrics(a.sum((0,1)));s=metrics(sum(a[i][draws[:,i]].sum(1) for i in range(4)));key='target_'+bank
        points[key]=p;samples[key]=s;out[key]={k:stat(p[k],s[k]) for k in p};out[key]['by_dataset']={d:{k:float(v) for k,v in metrics(a[i].sum(0)).items()} for i,d in enumerate(cfg['datasets'])}
    contrasts={}
    for bank in ['frozen','native']:
        def contrast(s,t):
            ps,pt=s['disagreement_rate_pp']/100,t['disagreement_rate_pp']/100;gs,gt=s['conditional_effect_pp']/100,t['conditional_effect_pp']/100
            gap=t['total_effect_pp']-s['total_effect_pp'];rate=(pt-ps)*(gt+gs)*50;conditional=(gt-gs)*(pt+ps)*50
            np.testing.assert_allclose(gap,rate+conditional,atol=1e-12,rtol=0)
            return dict(disagreement_gap_pp=100*(pt-ps),effect_gap_pp=gap,rate_component_pp=rate,conditional_component_pp=conditional)
        p=contrast(points['validation'],points['target_'+bank]);s=contrast(samples['validation'],samples['target_'+bank]);contrasts[bank]={k:stat(p[k],s[k]) for k in p}
        contrasts[bank]['rate_component_share']=float(p['rate_component_pp']/p['effect_gap_pp']) if p['effect_gap_pp']>0 else None
    primary=contrasts['frozen'];gates={}
    for key,threshold in [('disagreement_gap_pp',10),('rate_component_pp',.5)]:gates[key+'_mean']=primary[key]['mean_pp']>=threshold;gates[key+'_CI']=primary[key]['CI95_pp'][0]>0
    gates['positive_total_gap']=primary['effect_gap_pp']['mean_pp']>0;gates['rate_share_at_least_half']=primary['rate_component_share'] is not None and primary['rate_component_share']>=.5;gates['agreement_invariants']=all(r['agreement_invariant_failures']==0 for r in rows)
    return dict(cohorts=out,contrasts=contrasts,gates=gates,continue_gate_met=all(gates.values()))

def analyze(run):
    m=read(run/'metadata.json');assert m['status']=='registered';cfg=m['config'];timer(cfg['budget']['CPU_analysis_max_seconds']);start=time.monotonic();m['stages']['analysis']=dict(status='running',command=[sys.executable,*sys.argv]);write(run/'metadata.json',m)
    try:
        check(run,m);rows=[];records=[];(run/'outputs').mkdir();source=ROOT/cfg['source_run'];target=ROOT/cfg['target_scores_run'];cf=ROOT/cfg['target_counterfactual_run'];source_rows={r['task_id']:r for r in read(source/'summary.json')['episodes']}
        def one(task,b,t,cohort,bank,archived=None):
            n=25 if cohort!='target' else 75;y=np.repeat(np.arange(5),n//5);assert b.shape==t.shape==(n,5)
            d,r,p=predictions(b,t);e=24*(r==y).astype(np.int64)-(p==y).sum(0)
            assert np.all(e[~d]==0) and abs(e.sum())<=24*d.sum()
            if archived is not None:np.testing.assert_array_equal(p,archived)
            counts=[n,int(d.sum()),int(e.sum()),int((b.argmax(1)==y).sum()),int((t.argmax(1)==y).sum()),int((r==y).sum()),int((p==y).sum())]
            row=dict(task_id=task['task_id'],cohort=cohort,bank=bank,episode_id=task['episode_id'],cluster=task.get('focal_class'),dataset=task.get('dataset'),counts=counts,agreement_invariant_failures=0)
            if cohort!='target':
                old=source_rows[task['task_id']]['count24'];assert counts[3]*24==old['CLIP'] and counts[5]*24==old['Qwen_FUSION'] and counts[6]==old['Qwen_PERMUTED']
            path=run/'outputs'/f"{cohort}_{bank}_{task['task_id']}.npz";np.savez_compressed(path,base=b,teacher=t,disagreement=d,real=r,permuted=p,effect24=e)
            records.append(dict(task_id=task['task_id'],cohort=cohort,bank=bank,path=str(path.relative_to(run)),sha256=sha(path)));rows.append(row)
        for task in read(source/'tasks.json'):
            with np.load(source/'outputs'/f"{task['task_id']}.npz") as z:one(task,unit(z['CLIP_scores'])[25:],unit(z['Qwen_scores'])[25:],task['split'],'frozen',z['Qwen_PERMUTED_predictions'])
        for task in read(target/'tasks.json'):
            with np.load(target/'scores'/f"{task['task_id']}.npz") as z,np.load(cf/'outputs'/f"{task['task_id']}.npz") as p:
                t=unit(z['V_ridge'])[25:];one(task,unit(z['F0_ridge'])[25:],t,'target','frozen');one(task,unit(z['native'])[25:],t,'target','native',p['Qwen_PERM_TOP1'])
        result=summarize(rows,cfg);result.update(status='pending_independent_audit',run=str(run.relative_to(ROOT)),config=cfg,episodes=rows);write(run/'summary.json',result);write(run/'records.json',records)
        m['status']='completed_pending_audit';m['stages']['analysis'].update(status='completed',elapsed_seconds=time.monotonic()-start);write(run/'metadata.json',m);print(json.dumps({k:v for k,v in result.items() if k not in ['config','episodes']}),flush=True)
    except BaseException as e:
        m['status']='technical_failure';m['failures'].append(dict(type=type(e).__name__,message=str(e)));m['stages']['analysis'].update(status='failed',elapsed_seconds=time.monotonic()-start);write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args();prepare() if a.prepare else analyze(a.run.resolve())
