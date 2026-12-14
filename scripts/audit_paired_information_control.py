"""Reconstruct fixed pairs, independent cosine scores and class-cluster statistics."""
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
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def close(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:close(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):close(x,y)
    elif isinstance(a,(str,bool,int)) or a is None:assert a==b
    else:assert abs(a-b)<1e-10+1e-8*abs(a)


def audit(run):
    begin=time.monotonic();m=read(run/'metadata.json');assert m['status']=='computed_pending_audit' and not m['failures']
    used=m['CPU_prepare_seconds']+m['CPU_compute_seconds']
    def stop(*_):raise TimeoutError('Cumulative CPU180s cap')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,180-used)
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h
    cfg=m['config'];pr,vr,fr=[ROOT/cfg[k] for k in ['pair_run','visual_run','feature_run']]
    pm,vm,fm=[read(p/'metadata.json') for p in [pr,vr,fr]]
    assert pm['models']['Instruct']['manifest_sha256']==vm['model_manifest_sha256']==m['same_model_manifest_sha256']
    assert sha(vr/'source_qwen_features.npz')==vm['feature_sha256'] and sha(fr/'source_features.npz')==fm['feature_sha256']
    parity=read(run/'input_parity.json');assert parity['status']=='passed' and parity['source_images']==256 and parity['old_validation_batches']==53
    assert parity['pair_pixel_hashes']==256 and parity['same_model_manifest'] and parity['Instruct_Reranker_pixels_equal']
    spec=read(fr/'source_images.json')['validation'];index=read(spec['index']);raw=np.load(spec['array_path'],mmap_mode='r')
    lookup={int(i):c for c,name in enumerate(index['class_names']) for i in index['class_indices'][name]}
    labels=np.array([lookup[i] for i in spec['array_ids']]);classes=sorted(set(labels.tolist()))
    inputs=np.load(run/'inputs.npz');np.testing.assert_array_equal(inputs['source_labels'],labels)
    for i,row in enumerate(parity['image_checks']):
        assert row['position']==i and row['array_id']==spec['array_ids'][i]
        assert hashlib.sha256(raw[row['array_id']].tobytes()).hexdigest()==row['raw_sha256']==spec['image_sha256'][i]
    banks={}
    with np.load(fr/'source_features.npz') as z:
        for name,key in [('CLIP','validation_X'),('DINO','validation_T')]:
            f=z[key].astype(np.float64);banks[name]=f/np.linalg.norm(f,axis=1,keepdims=True)
    with np.load(vr/'source_qwen_features.npz') as z:
        f=z['validation_V'].astype(np.float64);banks['Qwen_visual']=f/np.linalg.norm(f,axis=1,keepdims=True)
    for name,bank in banks.items():np.testing.assert_array_equal(bank,inputs[name])
    anchors=read(run/'anchors.json');pairs=read(run/'pairs.json');rng=np.random.default_rng(83861);rebuilt=[]
    for c in classes:
        ids=np.flatnonzero(labels==c);assert len(ids)==16
        for anchor in rng.choice(ids,8,replace=False):
            positive=int(rng.choice(ids[ids!=anchor]));other=np.flatnonzero(labels!=c)
            dots=banks['CLIP'][other]@banks['CLIP'][anchor];negative=int(other[np.argmax(dots)])
            rebuilt.append(dict(anchor_id=len(rebuilt),source_class=int(c),anchor=int(anchor),positive=positive,negative=negative))
    assert rebuilt==anchors and len(anchors)==128 and len(pairs)==256
    for i,a in enumerate(anchors):
        for j,kind in enumerate(['positive','negative']):assert pairs[2*i+j]==dict(pair_id=2*i+j,anchor_id=i,kind=kind,query=a['anchor'],document=a[kind])
    r=next(r for r in read(pr/'model_records.json') if r['model']=='Instruct');assert sha(pr/r['path'])==r['sha256']
    assert r['parameters_unchanged'] and not r['quantized'] and r['dtype']=='torch.bfloat16'
    with np.load(pr/r['path']) as z:pairscore=z['logits'].reshape(128,2)
    np.testing.assert_array_equal(pairscore,inputs['Instruct_pair'])
    stored=np.load(run/'scores.npz');np.testing.assert_array_equal(stored['Instruct_pair'],pairscore)
    wins={};boundary=[];max_error=0.
    for name in ['Instruct_pair','Qwen_visual','CLIP','DINO']:
        if name=='Instruct_pair':replayed=pairscore
        else:
            f=banks[name];replayed=np.stack([np.array([np.einsum('i,i->',f[a['anchor']],f[a[k]]) for k in ['positive','negative']]) for a in anchors])
        saved=stored[name];max_error=max(max_error,float(np.max(abs(saved-replayed))));np.testing.assert_allclose(saved,replayed,atol=1e-12,rtol=0)
        o=np.sign(saved[:,0]-saved[:,1]);p=np.sign(replayed[:,0]-replayed[:,1]);different=np.flatnonzero(o!=p)
        for i in different:
            assert abs(saved[i,0]-saved[i,1])<=1e-12 and abs(replayed[i,0]-replayed[i,1])<=1e-12
            boundary.append(dict(model=name,anchor_id=int(i)))
        wins[name]=(o+1)/2
    anchorlabels=np.array([a['source_class'] for a in anchors]);by={k:[float(100*np.mean(v[anchorlabels==c])) for c in classes] for k,v in wins.items()}
    means={k:float(np.mean(v)) for k,v in by.items()};draw=np.random.default_rng(83930).integers(16,size=(4000,16));comparisons={};contingencies={}
    for name in ['Qwen_visual','CLIP','DINO']:
        d=np.array(by['Instruct_pair'])-np.array(by[name]);bs=np.mean(d[draw],axis=1)
        comparisons[name]=dict(delta_pp=float(d.mean()),CI95_pp=np.percentile(bs,[2.5,97.5],method='linear').tolist(),by_source_class_pp=d.tolist())
        p,c=wins['Instruct_pair'],wins[name]
        contingencies[name]=dict(both_correct=int(np.sum((p==1)&(c==1))),pair_only_correct=int(np.sum((p==1)&(c==0))),
                                 control_only_correct=int(np.sum((p==0)&(c==1))),both_wrong=int(np.sum((p==0)&(c==0))),any_tie=int(np.sum((p==.5)|(c==.5))))
    count=int(np.sum(np.array(by['Instruct_pair'])>=np.array(by['Qwen_visual'])))
    gates=dict(pair_at_least75=means['Instruct_pair']>=75,own_visual_gain_at_least5=comparisons['Qwen_visual']['delta_pp']>=5,
               own_visual_CI_positive=comparisons['Qwen_visual']['CI95_pp'][0]>0,twelve_classes_nonnegative_vs_own_visual=count>=12)
    for name in ['CLIP','DINO']:
        gates[name+'_gain_at_least3']=comparisons[name]['delta_pp']>=3;gates[name+'_CI_positive']=comparisons[name]['CI95_pp'][0]>0
    summary=read(run/'summary.json');close(means,summary['accuracy_percent']);close(by,summary['by_source_class_accuracy_percent'])
    close(comparisons,summary['comparisons']);close(contingencies,summary['contingencies'])
    assert gates==summary['gates'] and count==summary['nonnegative_source_classes_vs_own_visual']
    assert all(gates.values())==summary['incremental_pair_information_screen_passed']
    assert not summary['old_Reranker_candidate_reopened'] and not summary['Instruct_control_promoted_to_target_method'] and not summary['target_data_used']
    assert summary['new_model_forwards']==summary['new_training']==0
    elapsed=time.monotonic()-begin;assert used+elapsed<=180
    report=dict(status='passed',source_images=256,anchors_rebuilt=128,pairs_rebuilt=256,static_feature_banks=3,
                maximum_independent_cosine_error=max_error,numerical_boundary_cases=boundary,per_source_class_statistics_replayed=True,
                same_model_manifest_verified=True,input_parity_receipt_hash_verified=True,CPU_audit_seconds=elapsed,CPU_total_seconds=used+elapsed,
                GPU_seconds=0,new_model_forwards=0,new_training=0,target_data_used=False,command=[sys.executable,*sys.argv])
    write(run/'audit.json',report);m['audit_sha256']=sha(run/'audit.json');m['status']='completed_audited';write(run/'metadata.json',m)
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);audit(p.parse_args().run.resolve())
