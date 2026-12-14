"""Independent dual reconstruction, mean controls, inputs and inference replay."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def direction(z):
    x=np.asarray(z,float);x=x-x.mean(axis=1)[:,None];return x/np.sqrt(np.einsum('nc,nc->n',x,x))[:,None]
def global_ridge(z):
    x=np.asarray(z,float);x=x/np.sqrt(np.einsum('nd,nd->n',x,x))[:,None];x=x-x[:25].mean(0);x=x/np.sqrt(np.einsum('nd,nd->',x[:25],x[:25])/25)
    u,s,vt=np.linalg.svd(x[:25],full_matrices=False);target=np.eye(5)[np.repeat(np.arange(5),5)]-.2;beta=(vt.T*(s/(s*s+1))[None,:])@u.T@target
    return x@beta+.2
def dual_reconstruct(s,q):
    d=s.shape[-1];s=s.reshape(-1,d);lam=float(np.einsum('nd,nd->',s,s)/d);kernel=s@s.T;inv=np.linalg.solve(kernel+lam*np.eye(len(s)),np.eye(len(s)));h=inv+lam*inv@inv
    cross=q@s.T;error=np.sum(q*q,axis=2)-np.einsum('nrd,nrd->nr',cross@h,cross)
    assert error.min()>-1e-8;return -error.mean(1)
def classes(p):return np.stack([dual_reconstruct(p[c*5:c*5+5],p) for c in range(5)],axis=1)
def independent(p,g,native,qwen):
    z=np.asarray(p,float);z=z/np.sqrt(np.einsum('nrd,nrd->nr',z,z))[:,:,None];mean=z.mean(1)
    extra=dict(local=classes(z),collapsed=classes(mean[:,None,:]),global_reconstruction=classes(np.asarray(g,float)[:,None,:]),unitmean_ridge=global_ridge(mean),global_ridge=global_ridge(g))
    j,gs=direction(native),direction(extra['global_ridge'][25:]);out=dict(native=native,J_G=(j+gs)/2,J_V=qwen,G_only=extra['global_ridge'][25:],L_only=extra['local'][25:],unitmean_only=extra['unitmean_ridge'][25:],collapse_only=extra['collapsed'][25:],J_L=(j+direction(extra['local'][25:]))/2)
    for key,ref in [('J_G_L','local'),('J_G_COLLAPSE','collapsed'),('J_G_UNITMEAN','unitmean_ridge'),('J_G_GLOBALFRN','global_reconstruction')]:out[key]=.5*j+.25*gs+.25*direction(extra[ref][25:])
    return out,extra
def pixel_input(record):
    assert sha(record['path'])==record['sha256']
    with Image.open(record['path']) as im:x=np.asarray(im.convert('RGB').resize((257,257),Image.Resampling.BILINEAR).crop((16,16,240,240))).copy()
    assert hashlib.sha256(x.tobytes()).hexdigest()==record['crop224_sha256'];x=np.ascontiguousarray(x.transpose(2,0,1)).astype(np.float32)/np.float32(255)
    return (x-np.array([.485,.456,.406],np.float32)[:,None,None])/np.array([.229,.224,.225],np.float32)[:,None,None]
def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');assert m['status']=='completed_pending_audit';cfg=m['config'];used=m['CPU_prepare_seconds']+m['stages']['analysis']['elapsed_seconds'];remaining=min(120,360-used);assert remaining>0
    def timeout(*_):raise TimeoutError('Fixed local evidence auditcap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    try:
        for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
        for p,h in m['parent_hashes'].items():assert sha(p)==h
        for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
        assert sha(ROOT/cfg['weights'])==cfg['weights_sha256'];assert sha(run/'tasks.json')==m['tasks_sha256'] and sha(run/'images.json')==m['images_sha256']
        tasks=read(run/'tasks.json');images=read(run/'images.json');fr=read(run/'feature_records.json');sr=read(run/'score_records.json');s=read(run/'summary.json');assert len(tasks)==len(fr)==len(sr)==len(s['episodes'])==8
        batches=read(run/'batch_records.json');expected=[(tasks[i]['task_id'],tasks[i]['image_keys'][:8],True) for i in [0,2,4,6]]
        expected += [(t['task_id'],t['image_keys'][off:off+8],False) for t in tasks for off in range(0,100,8)];assert len(expected)==len(batches)==108
        for actual,(tid,keys,smoke) in zip(batches,expected):
            assert actual['task_id']==tid and actual['image_keys']==keys and actual['smoke']==smoke;pixels=np.stack([pixel_input(images[k]) for k in keys]);assert hashlib.sha256(pixels.tobytes()).hexdigest()==actual['input_sha256']
        maximum=0.;truth=np.repeat(np.arange(5),15);source=ROOT/cfg['source_run']
        for task,f,record,row in zip(tasks,fr,sr,s['episodes']):
            tid=task['task_id'];assert tid==f['task_id']==record['task_id']==row['task_id'];assert sha(run/f['path'])==f['sha256'] and sha(run/record['path'])==record['sha256'];assert sha(task['cached']['output'])==task['cached']['output_sha256']
            p=m['source_provenance'][task['dataset']];folder=ROOT/'datasets'/p['disk'];assert sha(folder/'novel.json')==p['index_sha256'];assert sha(folder/'episodes_5shot_seed0.json')==p['manifest_sha256']
            with np.load(run/f['path']) as z:patch=z['tokens'].copy();g=z['global_features'].copy();cls=z['cls'].copy()
            assert patch.shape==(100,49,768) and np.isfinite(patch).all()
            with np.load(source/'features'/f'{tid}.npz') as old:np.testing.assert_array_equal(g,old['dino_avg']);np.testing.assert_array_equal(cls,old['dino'])
            with np.load(task['cached']['output']) as z:j=z['native_logits'][25:].copy()
            with np.load(source/'scores'/f'{tid}.npz') as old:qwen=old['J_V'][25:].copy();global_fusion=old['J_DINO_avg'][25:].copy()
            expected,extra=independent(patch,g,j,qwen)
            with np.load(run/record['path']) as actual:
                for key,value in extra.items():
                    error=float(np.max(abs(value-actual['full_'+key])));maximum=max(maximum,error);assert error<1e-8
                for key,value in expected.items():
                    error=float(np.max(abs(value-actual[key])));maximum=max(maximum,error);assert error<1e-8;pred=value.argmax(1);assert pred.tolist()==row['predictions'][key] and int(sum(pred==truth))==row['counts'][key]
                np.testing.assert_allclose(actual['J_G'],global_fusion,atol=1e-9,rtol=0)
        rows=s['episodes'];draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,2,(4000,4,2))
        def verify(obj,fn):
            a=np.array([[fn(r) for r in rows if r['dataset']==d] for d in cfg['datasets']],np.int64);boot=np.stack([a[i][draws[:,i]].sum(1) for i in range(4)],1).sum(1)*100/600
            assert abs(obj['mean_pp']-a.sum()*100/600)<1e-12;np.testing.assert_allclose(obj['CI95_pp'],np.quantile(boot,[.025,.975]),atol=1e-12,rtol=0)
            assert obj['by_dataset_pp']=={d:float(a[i].sum()*100/150) for i,d in enumerate(cfg['datasets'])}
        for k,v in s['accuracy'].items():verify(v,lambda r:r['counts'][k])
        for k,v in s['deltas'].items():verify(v,lambda r:r['counts']['J_G_L']-r['counts'][k])
        gates={};g=cfg['gates']
        for ref,obj in s['deltas'].items():
            threshold=g['primary_minus_native_and_J_G_min_pp'] if ref in ['native','J_G'] else g['primary_minus_J_V_and_each_meancontrol_min_pp'];gates['gain_'+ref]=obj['mean_pp']>=threshold;gates['CI_'+ref]=obj['CI95_pp'][0]>0
        vals=list(s['deltas']['J_G']['by_dataset_pp'].values());gates['positive_domains']=sum(x>0 for x in vals)>=g['positive_domains_vs_J_G_min'];gates['worst_domain']=min(vals)>=g['worst_domain_vs_J_G_min_pp'];assert gates==s['gates'] and all(gates.values())==s['continue_gate_met']
        stage=m['stages']['extract'];assert stage['status']=='completed' and stage['elapsed_seconds']<=180 and stage['peak_GPU_reserved_bytes']<=5*1024**3 and stage['model_hash_before']==stage['model_hash_after'];technical=read(run/'smoke.json');assert technical['status']=='passed' and all(r['archived_global_CLS_bit_exact'] for r in technical['archived_checks']);assert technical['math']['status']=='passed'
        result=dict(status='passed',CPU_seconds=time.monotonic()-start,independent_dual_reconstruction_and_score_max_error=maximum,native_input_batches_rebuilt=108,all8_predictions_mean_controls_CIs_gates_verified=True,baseline_preserved=True,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv])
        assert used+result['CPU_seconds']<=360;write(run/'audit.json',result);m.update(status='completed_audited',audit=result);write(run/'metadata.json',m);s.update(status='completed_audited',audit=result,git_commit=m['git_commit'],source_hashes=m['source_hashes'],source_provenance=m['source_provenance'],GPU_seconds=stage['elapsed_seconds'],peak_GPU_reserved_bytes=stage['peak_GPU_reserved_bytes']);write(run/'summary.json',s)
        curated=copy.deepcopy(s)
        for row in curated['episodes']:row.pop('predictions')
        curated['full_prediction_record']=str(run/'summary.json');write(ROOT/'experiments/results/dino_patch_evidence_20261019.json',curated);print(json.dumps(result),flush=True)
    except BaseException as error:
        write(run/'audit_failure.json',dict(type=type(error).__name__,message=str(error),CPU_seconds=time.monotonic()-start));raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);audit(p.parse_args().run.resolve())
