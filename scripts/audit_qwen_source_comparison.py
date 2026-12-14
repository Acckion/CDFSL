"""Manual source geometry/native-processor and independent score/SVD audit."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,j):Path(p).write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n')
def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,(int,float)) and not isinstance(a,bool):np.testing.assert_allclose(a,b,atol=1e-9,rtol=0)
    else:assert a==b
def unit_rows(x):
    x=np.asarray(x,np.float64);return x/np.sqrt((x*x).sum(1,keepdims=True))
def normalized_scores(x):
    x=np.asarray(x,np.float64);return unit_rows(x-x.mean(1,keepdims=True))
def independent_ridge(features):
    x=unit_rows(features);x-=x[:25].mean(0);x/=np.sqrt((x[:25]*x[:25]).sum()/25)
    u,s,v=np.linalg.svd(x[:25],full_matrices=False);y=np.eye(5)[np.repeat(np.arange(5),5)]-.2
    return x@(v.T@((s/(s*s+1))[:,None]*(u.T@y)))+.2

def audit(run):
    started=time.monotonic();root=Path(__file__).resolve().parents[1];m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='completed_pending_audit'
    def timeout(*_):raise TimeoutError('Qwen source audit CPU cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_max_seconds'])
    for p,h in m['source_hashes'].items():assert sha(root/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['manifest_hashes'].items():assert sha(run/p)==h
    folder=root/cfg['model_folder'];assert sha(folder/'download_manifest.json')==m['model_manifest_sha256']
    for f in m['model_files']:assert sha(folder/f['name'])==f['sha256']
    assert sha(run/'source_qwen_features.npz')==m['feature_sha256'] and sha(run/'batch_records.json')==m['batch_records_sha256']
    from PIL import Image
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(2)
    processor=AutoProcessor.from_pretrained(str(folder),trust_remote_code=False,local_files_only=True,min_pixels=50176,max_pixels=50176)
    specs=read(run/'source_images.json');arrays={k:np.load(v['array_path'],mmap_mode='r') for k,v in specs.items()};indices={k:read(v['index']) for k,v in specs.items()};images=read(run/'target_smoke_images.json')
    batches=read(run/'batch_records.json');seen=set()
    for batch in batches:
        pil=[]
        for key in batch['image_keys']:
            if key.startswith('miniImageNet:'):
                _,split,sid=key.split(':');i=int(sid);arr=arrays[split][i];assert hashlib.sha256(arr.tobytes()).hexdigest()==indices[split]['image_sha256'][i]
                im=Image.fromarray(arr).convert('RGB');seen.add(key)
            else:
                row=images[key];assert sha(row['path'])==row['sha256']
                with Image.open(row['path']) as f:im=f.convert('RGB').copy()
            crop=im.resize((257,257),Image.Resampling.BILINEAR).crop((16,16,240,240))
            if key in images:assert hashlib.sha256(np.asarray(crop).tobytes()).hexdigest()==images[key]['crop224_sha256']
            pil.append(crop)
        native=processor.image_processor(images=pil,return_tensors='pt');assert native['image_grid_thw'].tolist()==[[1,14,14]]*len(pil)
        assert hashlib.sha256(native['pixel_values'].float().numpy().tobytes()).hexdigest()==batch['pixel_values_sha256']
    assert len(seen)==2304 and len(batches)==468 and sum(len(b['image_keys']) for b in batches)==2334
    with np.load(root/cfg['source_features_run']/'source_features.npz') as z:banks={k:z[k].copy() for k in z.files}
    with np.load(run/'source_qwen_features.npz') as z:
        for split,n in [('train',2048),('validation',256)]:
            assert z[split+'_V'].shape==(n,2048) and np.isfinite(z[split+'_V']).all() and np.all(np.linalg.norm(z[split+'_V'],axis=1)>0)
            banks[split+'_V']=z[split+'_V'].copy()
    parent={t['task_id']:t for t in read(root/cfg['source_tasks_run']/'tasks.json')};tasks=read(run/'tasks.json');result=read(run/'summary.json');records=read(run/'records.json');rows=[];maximum=0.;counterfactuals=0;svds=0;truth=np.repeat(np.arange(5),5)
    assert len(tasks)==224
    for task,record,old in zip(tasks,records,result['episodes']):
        tid=task['task_id'];p=parent[tid];expected=dict(task_id=tid,split=p['split'],episode_id=p['episode_id'],focal_class=p['focal_class'],assignments=p['uniform']);compare(task,expected)
        assert record['task_id']==old['task_id']==tid and sha(run/record['path'])==record['sha256']
        split=task['split'];ids=task['assignments']['rows'];scores={k:independent_ridge(banks[split+'_'+v][ids]) for k,v in [('CLIP','X'),('DINO','T'),('Qwen','V')]};svds+=3
        with np.load(root/cfg['source_tasks_run']/'outputs'/f'{tid}.npz') as z:
            np.testing.assert_allclose(scores['CLIP'],z['uniform_CLIP_scores'],atol=1e-9,rtol=0);np.testing.assert_allclose(scores['DINO'],z['uniform_DINO_scores'],atol=1e-9,rtol=0)
        a=normalized_scores(scores['CLIP'])[25:];out={};counts={};fc={};focal=np.arange(task['assignments']['focal_local']*5,task['assignments']['focal_local']*5+5)
        base=scores['CLIP'][25:].argmax(1);counts['CLIP']=int(sum(base==truth))*24;fc['CLIP']=int(sum(base[focal]==truth[focal]))*24
        for name in ['Qwen','DINO']:
            aux=normalized_scores(scores[name])[25:];j=.5*(a+aux);perms=[];tp=scores[name][25:].argmax(1);jp=j.argmax(1)
            for qi in range(25):
                t=aux[qi];winner=int(t.argmax());vsort=sorted(t,reverse=True);tie=vsort[0]==vsort[1];rest=[k for k in range(5) if k!=winner];pred=[]
                for perm in itertools.permutations(rest):
                    v=t.copy()
                    if not tie:
                        for destination,origin in zip(rest,perm):v[destination]=t[origin]
                    assert np.array_equal(np.sort(v),np.sort(t)) and v.argmax()==winner;pred.append(int((a[qi]+v).argmax()));counterfactuals+=1
                perms.append(pred)
            pp=np.array(perms).T
            for key,value in [(name,tp),(name+'_FUSION',jp)]:counts[key]=int(sum(value==truth))*24;fc[key]=int(sum(value[focal]==truth[focal]))*24
            counts[name+'_PERMUTED']=int(np.sum(pp==truth));fc[name+'_PERMUTED']=int(np.sum(pp[:,focal]==truth[focal]));out[name+'_FUSION_scores']=j;out[name+'_PERMUTED_predictions']=pp
        out.update({k+'_scores':v for k,v in scores.items()})
        with np.load(run/record['path']) as z:
            assert set(z.files)==set(out)
            for k,value in out.items():
                if k.endswith('predictions'):np.testing.assert_array_equal(value,z[k])
                else:maximum=max(maximum,float(abs(value-z[k]).max()));np.testing.assert_allclose(value,z[k],atol=1e-9,rtol=0)
        row=dict(task_id=tid,split=split,episode_id=task['episode_id'],focal_class=task['focal_class'],count24=counts,focal_count24=fc);compare(row,old);rows.append(row)
    assert counterfactuals==268800 and svds==672
    cohorts={}
    for si,split in enumerate(['train','validation']):
        rr=[r for r in rows if r['split']==split];c,rep=(64,2) if si==0 else (16,6);draws=np.random.default_rng(np.random.SeedSequence([83641,si])).integers(0,c,(4000,c))
        def stat(fn,queries=25):
            values=np.array([[fn(r) for r in rr if r['focal_class']==cl] for cl in range(c)],np.int64);assert values.shape==(c,rep)
            samples=values.mean(1)[draws].mean(1)*100/(queries*24)
            return dict(mean_pp=float(values.mean()*100/(queries*24)),CI95_pp=np.quantile(samples,[.025,.975]).tolist())
        acc={k:stat(lambda r:r['count24'][k]) for k in rr[0]['count24']};focus={k:stat(lambda r:r['focal_count24'][k],5) for k in rr[0]['focal_count24']}
        delta={
            'Qwen_fusion_gain':stat(lambda r:r['count24']['Qwen_FUSION']-r['count24']['CLIP']),
            'Qwen_nonwinner_effect':stat(lambda r:r['count24']['Qwen_FUSION']-r['count24']['Qwen_PERMUTED']),
            'Qwen_minus_DINO_fusion':stat(lambda r:r['count24']['Qwen_FUSION']-r['count24']['DINO_FUSION'])}
        cohorts[split]=dict(accuracy=acc,focal_secondary=focus,deltas=delta)
    gates={}
    for key,threshold in [('Qwen_fusion_gain',.5),('Qwen_nonwinner_effect',.25)]:
        v=cohorts['validation']['deltas'][key];gates['validation_'+key+'_gain']=v['mean_pp']+1e-10>=threshold;gates['validation_'+key+'_CI']=v['CI95_pp'][0]>1e-10
    gates['train_fusion_positive']=cohorts['train']['deltas']['Qwen_fusion_gain']['mean_pp']>1e-10;gates['train_nonwinner_available']=cohorts['train']['deltas']['Qwen_nonwinner_effect']['mean_pp']+1e-10>=.25
    compare(cohorts,result['cohorts']);compare(gates,result['gates']);assert all(gates.values())==result['continue_gate_met']
    stage=m['stages']['extract'];assert stage['parameter_hash_before']==stage['parameter_hash_after']==m['expected_parameter_hash']
    assert stage['elapsed_seconds']<=300 and stage['peak_GPU_reserved_bytes']<=5*1024**3 and read(run/'smoke.json')['status']=='passed'
    elapsed=time.monotonic()-started;cpu=m['CPU_prepare_seconds']+m['stages']['analysis']['elapsed_seconds']+elapsed;assert cpu<=400
    report=dict(status='passed',tasks=224,source_images=2304,native_processor_batches=len(batches),input_instances=2334,source_readout_SVDs=svds,counterfactual_vectors=counterfactuals,max_score_error=maximum,
                source_task_identity_verified=True,primary_and_focal_metrics_replayed=True,CPU_audit_seconds=elapsed,CPU_total_seconds=cpu,GPU_seconds=stage['elapsed_seconds'],peak_GPU_reserved_bytes=stage['peak_GPU_reserved_bytes'],
                auditor_sha256=sha(Path(__file__)),command=[sys.executable,*sys.argv],limits='Independent PIL geometry/native processor replay,source SVDs and statistics; no independent rerun of all encoder forwards. Target smoke checks features only, no new target outcomes.')
    write(run/'audit.json',report);m['status']='completed_audited';m['audit']=report;write(run/'metadata.json',m);result['status']='completed_audited';result['audit']=report;write(run/'summary.json',result)
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);audit(p.parse_args().run.resolve())
