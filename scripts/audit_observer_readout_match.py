"""Independent SVD and statistics replay for the fixed observer comparison."""
import argparse
import copy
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
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def process(z):
    x=np.asarray(z,dtype=np.float64);x=x/np.sqrt(np.einsum('nd,nd->n',x,x))[:,None];x=x-x[:25].mean(axis=0)
    return x/np.sqrt(np.einsum('nd,nd->',x[:25],x[:25])/25)
def norm(z):
    x=np.asarray(z,dtype=np.float64);x=x-x.mean(axis=1)[:,None]
    return x/np.sqrt(np.einsum('nc,nc->n',x,x))[:,None]
def svd_score(x):
    u,s,v=np.linalg.svd(x[:25],full_matrices=False);y=np.eye(5)[np.repeat(np.arange(5),5)]-.2
    coef=(v.T*(s/(s*s+1))[None,:])@u.T@y
    return x@coef+.2

def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');assert m['status']=='completed_pending_audit';cfg=m['config']
    spent=m['CPU_prepare_seconds']+m['stages']['diagnosis']['elapsed_seconds'];remaining=min(90,240-spent);assert remaining>0
    def timeout(*_):raise TimeoutError('Registered observer readout audit cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    try:
        for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
        for p,h in m['parent_hashes'].items():assert sha(p)==h
        for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
        assert sha(run/'tasks.json')==m['tasks_sha256'];tasks=read(run/'tasks.json');records=read(run/'records.json');s=read(run/'summary.json')
        assert len(tasks)==len(records)==len(s['episodes'])==8
        dino=ROOT/cfg['dino_run'];qwen=ROOT/cfg['qwen_run'];drecords={r['task_id']:r for r in [json.loads(l) for l in (dino/'full_tasks.jsonl').read_text().splitlines()]}
        qrecords={r['task_id']:r for r in read(qwen/'feature_records.json')};maximum=0.;truth=np.repeat(np.arange(5),15)
        for task,record,row in zip(tasks,records,s['episodes']):
            tid=task['task_id'];assert tid==record['task_id']==row['task_id'];assert sha(run/record['path'])==record['sha256']
            assert sha(dino/'full_outputs'/f'{tid}.npz')==drecords[tid]['output_sha256'];assert sha(qwen/'features'/f'{tid}.npz')==qrecords[tid]['sha256']
            assert sha(task['cached']['output'])==task['cached']['output_sha256'];p=m['source_provenance'][task['dataset']];folder=ROOT/'datasets'/p['disk']
            assert sha(folder/'novel.json')==p['index_sha256'];assert sha(folder/'episodes_5shot_seed0.json')==p['manifest_sha256']
            with np.load(task['cached']['output']) as z:b={'A':z['adapted_F'].copy(),'F0':z['frozen_F'].copy()};native=z['native_logits'].copy()
            with np.load(dino/'full_outputs'/f'{tid}.npz') as z:b.update(DINO_avg=z['dino_avg'].copy(),DINO_CLS=z['dino'].copy())
            with np.load(qwen/'features'/f'{tid}.npz') as z:b['V']=z['V'].copy()
            x={k:process(v) for k,v in b.items()};expected={k+'_ridge':svd_score(v) for k,v in x.items()};expected['native']=native
            with np.load(dino/f'{tid}_scores.npz') as z:expected['old_archived_DINO_CLS_concat']=z['joint_DINO'].copy()
            for k in x:expected['J_'+k]=(norm(native)+norm(expected[k+'_ridge']))/2
            expected['DINO_avg_jointkernel']=svd_score(np.concatenate([x['A'],x['DINO_avg']],axis=1)/np.sqrt(2))
            expected['A_DINO_avg_late']=(norm(expected['A_ridge'])+norm(expected['DINO_avg_ridge']))/2
            preds={}
            with np.load(run/record['path']) as actual:
                assert set(actual.files)==set(expected)
                for k,v in expected.items():
                    error=float(np.max(abs(v-actual[k])));maximum=max(maximum,error);assert error<1e-9
                    pred=v[25:].argmax(1);preds[k]=pred;assert pred.tolist()==row['predictions'][k];assert int(np.sum(pred==truth))==row['counts'][k]
                with np.load(qwen/'scores'/f'{tid}.npz') as old:
                    for k,reference in [('J_V','J_V_ridge'),('J_F0','J_F0_ridge'),('V_ridge','V_ridge')]:np.testing.assert_allclose(actual[k][25:],old[reference],atol=1e-9,rtol=0)
            base=preds['native']==truth;d=preds['J_DINO_avg']==truth;q=preds['J_V']==truth
            correction=dict(DINO_corrects=int(sum(~base&d)),DINO_breaks=int(sum(base&~d)),Qwen_corrects=int(sum(~base&q)),Qwen_breaks=int(sum(base&~q)),
                            both_correct_same_native_error=int(sum(~base&d&q)),DINO_only_correction=int(sum(~base&d&~q)),Qwen_only_correction=int(sum(~base&~d&q)))
            assert correction==row['corrections']
        rows=s['episodes'];draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,2,(4000,4,2))
        def check(obj,fn):
            a=np.array([[fn(r) for r in rows if r['dataset']==d] for d in cfg['datasets']],int)
            boot=np.stack([a[i][draws[:,i]].sum(1) for i in range(4)],axis=1).sum(1)*100/600
            assert abs(obj['mean_pp']-a.sum()*100/600)<1e-12
            np.testing.assert_allclose(obj['CI95_pp'],np.quantile(boot,[.025,.975]),atol=1e-12,rtol=0)
            assert obj['by_dataset_pp']=={d:float(a[i].sum()*100/150) for i,d in enumerate(cfg['datasets'])}
        for k,v in s['accuracy'].items():check(v,lambda r:r['counts'][k])
        pairs={'primary_native':('J_DINO_avg','native'),'primary_frozen_CLIP':('J_DINO_avg','J_F0'),'Qwen_primary':('J_V','J_DINO_avg'),
               'primary_early_fit':('J_DINO_avg','DINO_avg_jointkernel'),'same_heads_late_early':('A_DINO_avg_late','DINO_avg_jointkernel')}
        for k,(a,b) in pairs.items():check(s['contrasts'][k],lambda r:r['counts'][a]-r['counts'][b])
        g=cfg['generic_observer_gate'];gates={}
        for key,t in [('primary_native',g['primary_minus_native_min_pp']),('primary_frozen_CLIP',g['primary_minus_J_F0_min_pp'])]:
            v=s['contrasts'][key];gates['gain_'+key]=v['mean_pp']>=t;gates['CI_'+key]=v['CI95_pp'][0]>0
        values=list(s['contrasts']['primary_native']['by_dataset_pp'].values());gates['positive_domains']=sum(v>0 for v in values)>=g['minimum_positive_domains_vs_native'];gates['worst_domain']=min(values)>=g['worst_domain_vs_native_min_pp']
        v=s['contrasts']['Qwen_primary'];specific=v['mean_pp']>=cfg['observer_specificity_gate']['J_V_minus_primary_min_pp'] and v['CI95_pp'][0]>0
        assert gates==s['generic_observer_gates'] and all(gates.values())==s['generic_observer_gate_passed'];assert specific==s['observer_specificity_gate_passed'];assert read(run/'smoke.json')['status']=='passed'
        result=dict(status='passed',CPU_seconds=time.monotonic()-start,independent_SVD_max_error=maximum,auditor_sha256=sha(__file__),
                    command=[sys.executable,*sys.argv],all8_scores_predictions_corrections_provenance_statistics_gates_verified=True,baseline_preserved=True,GPU_seconds=0)
        assert spent+result['CPU_seconds']<=240;write(run/'audit.json',result);m.update(status='completed_audited',audit=result);write(run/'metadata.json',m)
        s.update(status='completed_audited',audit=result,git_commit=m['git_commit'],source_hashes=m['source_hashes'],source_provenance=m['source_provenance']);write(run/'summary.json',s)
        curated=copy.deepcopy(s)
        for row in curated['episodes']:row.pop('predictions')
        curated['full_prediction_record']=str(run/'summary.json');write(ROOT/'experiments/results/observer_readout_match_20261019.json',curated);print(json.dumps(result),flush=True)
    except BaseException as error:
        write(run/'audit_failure.json',dict(type=type(error).__name__,message=str(error),CPU_seconds=time.monotonic()-start));raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);audit(parser.parse_args().run.resolve())
