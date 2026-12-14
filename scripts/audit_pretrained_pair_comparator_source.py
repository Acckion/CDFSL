"""Independent source-pair reconstruction, pixel hashes, projection and ranking audit."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def tensor_hash(t):return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def close(x,y):
    if isinstance(x,dict):
        assert set(x)==set(y)
        for k in x:close(x[k],y[k])
    elif isinstance(x,(list,tuple)):
        assert len(x)==len(y)
        for a,b in zip(x,y):close(a,b)
    elif isinstance(x,(bool,str,int)) or x is None:assert x==y
    else:assert abs(x-y)<1e-9


def audit(run):
    started=time.monotonic()
    def stop(*_):raise TimeoutError('FixedCPU90second audit budget')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,90);torch.set_num_threads(2)
    m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='completed_pending_audit' and not m['failures']
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h
    source=ROOT/cfg['source_run'];spec=read(source/'source_images.json')['validation'];index=read(spec['index'])
    label_by_array_id={int(i):c for c,name in enumerate(index['class_names']) for i in index['class_indices'][name]}
    labels=np.array([label_by_array_id[int(i)] for i in spec['array_ids']]);classes=sorted(set(labels.tolist()));assert len(classes)==16
    with np.load(source/'source_features.npz') as z:x=z['validation_X'].astype(np.float64)
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    with np.load(run/'source_inputs.npz') as z:np.testing.assert_array_equal(x,z['CLIP']);np.testing.assert_array_equal(labels,z['source_labels'])
    anchors,pairs=read(run/'anchors.json'),read(run/'pairs.json');rng=np.random.default_rng(83861);rebuilt=[]
    for c in classes:
        ids=np.flatnonzero(labels==c)
        assert len(ids)==16
        for anchor in rng.choice(ids,size=8,replace=False):
            positive=int(rng.choice(ids[ids!=anchor]));other=np.flatnonzero(labels!=c)
            # Independent dot-product form; ties follow ascending source position.
            dots=x[other]@x[anchor];negative=int(other[np.argmax(dots)])
            rebuilt.append(dict(anchor_id=len(rebuilt),source_class=int(c),anchor=int(anchor),positive=positive,negative=negative))
    assert rebuilt==anchors and len(anchors)==128 and len(pairs)==256
    for i,a in enumerate(anchors):
        assert a['positive']!=a['anchor'] and labels[a['positive']]==labels[a['anchor']] and labels[a['negative']]!=labels[a['anchor']]
        for j,k in enumerate(['positive','negative']):assert pairs[2*i+j]==dict(pair_id=2*i+j,anchor_id=i,kind=k,query=a['anchor'],document=a[k])
    images=read(run/'source_images.json');array=np.load(images['array_path'],mmap_mode='r');assert images['array_path']==spec['array_path'] and images['index']==spec['index'];crops=[]
    from torchvision.transforms import functional as vf,InterpolationMode
    for i,row in enumerate(images['images']):
        sid=spec['array_ids'][i];assert row['position']==i and row['array_id']==sid;arr=array[sid];assert arr.shape==(84,84,3) and arr.dtype==np.uint8
        h=hashlib.sha256(arr.tobytes()).hexdigest();assert h==row['raw_sha256']==spec['image_sha256'][i]==index['image_sha256'][sid]
        crop=vf.center_crop(vf.resize(Image.fromarray(arr).convert('RGB'),[257,257],InterpolationMode.BILINEAR),[224,224]);assert hashlib.sha256(np.asarray(crop).tobytes()).hexdigest()==row['crop224_sha256'];crops.append(crop)
    from transformers import AutoProcessor
    processor=AutoProcessor.from_pretrained(m['models']['Reranker']['folder'],local_files_only=True,trust_remote_code=False,min_pixels=50176,max_pixels=50176,padding_side='left')
    from pretrained_pair_comparator import tokenize,reference_formatter
    sample=tokenize(processor,crops[pairs[0]['query']],crops[pairs[0]['document']],cfg['instruction'],reference_formatter(run/'official_qwen3_vl_reranker.py'))
    # Reconstruct image processing independently for each unique source image.
    pixels=[processor.image_processor(images=[im],do_resize=False,return_tensors='pt')['pixel_values'] for im in crops]
    common={k:tensor_hash(v) for k,v in sample.items() if k not in ['pixel_values','image_grid_thw']}
    grid=torch.tensor([[1,14,14],[1,14,14]],dtype=sample['image_grid_thw'].dtype)
    records=read(run/'model_records.json');assert [r['model'] for r in records]==['Reranker','Instruct'];assert records[0]['input_hashes']==records[1]['input_hashes'];scores={};projection_error=0.;saturation={}
    for r in records:
        assert sha(run/r['path'])==r['sha256'] and r['parameter_hash_before']==r['parameter_hash_after'] and r['parameters_unchanged']
        assert r['steps']==0 and not r['quantized'] and r['dtype']=='torch.bfloat16' and r['official_formatter_parity']
        assert r['smoke_pair_ids']==[0,1,16,17] and r['repeated_pair_ids']==[0,16] and r['peak_GPU_reserved_bytes']<=5*1024**3
        for i,pair in enumerate(pairs):
            expected={**common,'image_grid_thw':tensor_hash(grid),'pixel_values':tensor_hash(torch.cat([pixels[pair['query']],pixels[pair['document']]],0))}
            assert expected==r['input_hashes'][str(i)]
        with np.load(run/r['path']) as z:
            logits=z['logits'];hidden=z['hidden'];w=z['projection'];assert logits.shape==(256,) and hidden.shape==(256,2048) and w.shape==(1,2048)
            assert np.isfinite(logits).all() and np.isfinite(hidden).all() and np.isfinite(w).all()
            exact=hidden.astype(np.float64)@w[0].astype(np.float64);error=np.abs(exact-logits);assert np.all(error<=.01+.005*np.abs(exact));projection_error=max(projection_error,float(error.max()))
            expected=torch.sigmoid(torch.tensor(logits,dtype=torch.bfloat16)).float().numpy();np.testing.assert_array_equal(expected,z['official_sigmoid_BF16']);saturation[r['model']]=int(np.sum((expected==0)|(expected==1)));scores[r['model']]=logits.reshape(128,2).copy()
    clip=np.array([[x[a['anchor']]@x[a[k]] for k in ['positive','negative']] for a in anchors]);scores['CLIP']=clip
    outcomes={k:np.where(v[:,0]>v[:,1],1.,np.where(v[:,0]<v[:,1],0.,.5)) for k,v in scores.items()}
    means={k:float(v.mean()*100) for k,v in outcomes.items()};by={k:[float(v[labels[[a['anchor'] for a in anchors]]==c].mean()*100) for c in classes] for k,v in outcomes.items()};draw=np.random.default_rng(83862).integers(16,size=(4000,16));delta={}
    for other in ['Instruct','CLIP']:
        d=np.array(by['Reranker'])-by[other];delta[other]=dict(mean_pp=float(d.mean()),CI95_pp=np.quantile(d[draw].mean(1),[.025,.975]).tolist(),by_source_class_pp=d.tolist())
    n=int(np.sum(np.array(by['Reranker'])>=np.array(by['CLIP'])));gates=dict(Reranker_at_least75pp=means['Reranker']>=75,gain_vs_Instruct_at_least5pp=delta['Instruct']['mean_pp']>=5,gain_vs_CLIP_at_least3pp=delta['CLIP']['mean_pp']>=3,paired_lower_vs_Instruct_positive=delta['Instruct']['CI95_pp'][0]>0,paired_lower_vs_CLIP_positive=delta['CLIP']['CI95_pp'][0]>0,twelve_source_classes_nonnegative=n>=12,all_numeric_checks=True)
    expected=dict(accuracy_pp=means,by_source_class_accuracy_pp=by,comparisons=delta,nonnegative_source_classes_vs_CLIP=n,gates=gates,source_capability_gate_passed=all(gates.values()),status='pending_independent_audit',run=str(run.relative_to(ROOT)),target_data_used=False,new_training=0)
    summary=read(run/'summary.json');close(expected,summary);gpu=m['GPU_stage']['elapsed_seconds']+cfg['technical_continuation']['failed_GPU_seconds'];assert gpu<=300 and m['GPU_stage']['status']=='completed' and m['GPU_stage']['completed_models']==2;elapsed=time.monotonic()-started;formal_total=m['CPU_prepare_seconds']+elapsed;total=formal_total+m['prior_CPU_prepare_upper_bound_seconds'];assert total<=cfg['budget']['CPU_total_stage_wall_seconds']
    report=dict(status='passed',source_images_verified=256,anchors_rebuilt=128,pairs_rebuilt=256,pair_input_hashes_verified=512,official_formatter_source_checked=True,
                models=2,matched_BF16_precision=True,parameters_unchanged=True,maximum_binary_projection_absolute_error=projection_error,
                official_BF16_sigmoid_saturation_counts=saturation,ranking_statistics_and_gates_replayed=True,target_data_used=False,new_training=0,
                GPU_phase_wall_seconds=gpu,peak_GPU_reserved_bytes=max(r['peak_GPU_reserved_bytes'] for r in records),CPU_audit_seconds=elapsed,CPU_formal_stage_wall_seconds=formal_total,CPU_total_wall_seconds_upper_bound_including_preflight=total,
                auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],limits='Source category pair ranking under one instruction and fixed hardnegatives; not role matching, medical validity, target classification gain or a new model architecture.')
    write(run/'audit.json',report);summary['status']='completed_audited';write(run/'summary.json',summary);m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
