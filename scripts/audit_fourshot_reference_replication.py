"""Independent pixel/state/SVD replay and fixed-coupling numerical audit."""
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
CONTROLS=['held_primary','seen_matched','full_native','fold_native_ensemble','train20_ridge_ensemble']
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def compare(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for key in a:compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,float):assert abs(a-b)<1e-9,(a,b)
    else:assert a==b,(a,b)


def unit(x):
    a=np.asarray(x,dtype=float);return a/np.sqrt(np.einsum('ij,ij->i',a,a))[:,None]


def primal(x,ids,sigma):
    mu=np.sum(x[ids],axis=0)/len(ids);z=(x-mu)/sigma
    u,s,vt=np.linalg.svd(z[ids],full_matrices=False)
    y=np.identity(5)[(np.asarray(ids)%25)//5]-.2
    w=vt.T@((s/(s*s+1))[:,None]*(u.T@y))
    return (z@w+.2)[50:]


def prob(z):
    v=np.exp(z-z.max(-1,keepdims=True));return v/v.sum(-1,keepdims=True)


def metrics(p):
    r,n,c=p.shape;target=np.identity(5)[np.arange(n)//15];mean=p.sum(0)/r
    individual=np.einsum('rqc,rqc->rq',p-target,p-target).mean(0)
    ml=np.einsum('qc,qc->q',mean-target,mean-target)
    variance=sum(np.einsum('qc,qc->q',p[a]-p[b],p[a]-p[b]) for a in range(r) for b in range(a+1,r))/(r*r)
    counts=np.count_nonzero(p.argmax(-1)==np.arange(n)//15,axis=1)
    return {'n':n,'member_correct_counts':counts.tolist(),'mean_correct':int(np.count_nonzero(mean.argmax(-1)==np.arange(n)//15)),
            'member_mean_accuracy_pct':float(counts.mean()*100/n),'mean_accuracy_pct':float(np.mean(mean.argmax(-1)==np.arange(n)//15)*100),
            'Brier_member_mean':float(individual.mean()),'Brier_mean':float(ml.mean()),'dispersion':float(variance.mean()),
            'identity_max_error':float(abs(individual-ml-variance).max())}


def main():
    started=time.monotonic();p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args();run=args.run.resolve()
    m=read(run/'metadata.json');cfg=m['config']
    def fail(*_):raise TimeoutError('Registered120second CPU audit limit')
    signal.signal(signal.SIGALRM,fail);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_seconds'])
    for path,h in m['source_hashes'].items():assert sha(ROOT/path)==sha(run/'source'/path)==h,path
    for path,h in m['parent_hashes'].items():assert sha(Path(path))==h,path
    for path,h in m['artifacts'].items():assert sha(run/path)==h,path
    for path,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h,path
    assert sha(ROOT/m['weights'])==m['weights_sha256']
    for path,h in m['stages']['analysis']['source_sha256'].items():assert sha(ROOT/path)==sha(run/Path(path).name)==h,path
    tasks=read(run/'tasks.json');res=read(run/'results.json');records=[json.loads(s) for s in (run/'per_query.jsonl').read_text().splitlines()]
    output={(r['task_id'],r['fold']):r for s in ['smoke','full'] for r in m['stages'][s]['outputs']};assert len(output)==40
    pixels_checked,state_hashes,heads=0,0,0;max_error=0.;max_frozen=0.;expected_rows=[]
    for task,ep in zip(tasks,res['episodes']):
        assert task['task_id']==ep['task_id']
        with np.load(task['reference_input']['path'],allow_pickle=False) as f:pixels=f['pixels'][:75].copy()
        for key,pix in zip(task['reference_image_keys'],pixels):
            rec=task['reference_images'][key];assert sha(rec['path'])==rec['sha256']
            with Image.open(rec['path']) as im:expected=np.asarray(im.convert('RGB').resize((257,257),Image.Resampling.BILINEAR).crop((16,16,240,240)))
            np.testing.assert_array_equal(pix,expected);pixels_checked+=1
        with np.load(task['source_output'],allow_pickle=False) as f:frozen=unit(f['frozen_F'])
        sigma=float(np.sqrt(np.var(frozen[:25],axis=0).sum()));assert abs(sigma-ep['sigma_initial_A25'])<1e-12
        scores=[]
        for row in task['fold_rows']:
            k=row['fold'];rec=output[task['task_id'],k]
            assert sha(run/rec['path'])==rec['sha256']
            assert rec['held_native_and_features_bitexact'] and rec['initial_restore_bitexact'] and rec['query_images_forwarded']==0
            assert row['held_support_indices']==[c*5+k for c in range(5)] and len(row['training_support_indices'])==20
            pack=torch.load(row['adapters'],map_location='cpu',weights_only=True)
            for key,hkey in [('initial','initial_adapters_sha256'),('trained','trained_adapters_sha256')]:
                assert len(pack[key])==145;h=hashlib.sha256()
                for name in sorted(pack[key]):
                    v=pack[key][name].contiguous();h.update(name.encode());h.update(str(v.dtype).encode());h.update(v.numpy().tobytes())
                assert h.hexdigest()==row[hkey];state_hashes+=1
            with np.load(run/rec['path'],allow_pickle=False) as f:bc=f['BC_F'].copy();held=f['held_F'].copy();native=f['held_native'].copy()
            with np.load(row['source_feature_record']['path'],allow_pickle=False) as f:
                np.testing.assert_array_equal(held,f['support_F'][row['held_support_indices']]);np.testing.assert_array_equal(native,f['support_native'][row['held_support_indices']]);query=f['query_F'].copy()
            x=unit(np.concatenate([bc,query]));assert x.shape==(125,512)
            scores.append([[primal(x,[g*25+c*5+l for c in range(5)],sigma) for l in range(5)] for g in range(2)]);heads+=10
        scores=np.asarray(scores).transpose(1,0,2,3,4);cp=prob(scores)
        with np.load(run/ep['path'],allow_pickle=False) as stored:
            max_error=max(max_error,float(abs(scores-stored['BC_cells']).max()));np.testing.assert_allclose(scores,stored['BC_cells'],atol=1e-10,rtol=0)
            cycles=[]
            for g in range(2):
                vv=[]
                for d in range(5):
                    w=np.zeros((5,5))
                    for k in range(5):w[k,(k+d)%5]=.2
                    np.testing.assert_array_equal(w.sum(0),np.full(5,.2));np.testing.assert_array_equal(w.sum(1),np.full(5,.2))
                    vv.append(np.einsum('kl,klqc->qc',w,cp[g]))
                cycles.append(vv)
            cycles=np.asarray(cycles);means=cycles.sum(1)/5
            np.testing.assert_allclose(cycles,stored['BC_cyclic_probabilities'],atol=1e-10,rtol=0)
            np.testing.assert_allclose(means,stored['BC_mean_probabilities'],atol=1e-10,rtol=0)
            with np.load(task['initial_BC_record']['path'],allow_pickle=False) as f:fb=f['initial_F'][:50].copy()
            fx=unit(np.concatenate([fb,frozen[25:]]))
            for g in range(2):
                fp=prob(np.array([primal(fx,[g*25+c*5+l for c in range(5)],sigma) for l in range(5)]))
                fs=stored['frozen_cyclic_probabilities'][g];np.testing.assert_allclose(fs,np.broadcast_to(fp.mean(0),fs.shape),atol=1e-10,rtol=0)
                max_frozen=max(max_frozen,float(abs(fs-fs[0]).max()));assert np.array_equal(fs.argmax(-1),np.broadcast_to(fs[0].argmax(-1),(5,75)))
                pool=['B','C'][g];compare(metrics(cycles[g]),ep['pools'][pool]['cyclic'])
                for k in range(5):compare(metrics(cp[g,k]),ep['pools'][pool]['within_encoder'][k])
            with np.load(task['paired_readout']['path'],allow_pickle=False) as f:original={k:f[k].copy() for k in CONTROLS}
            for k,v in original.items():np.testing.assert_array_equal(v,stored['original_'+k])
        labels=np.arange(75)//15
        compare({k:int(np.count_nonzero(v.argmax(-1)==labels)) for k,v in original.items()},ep['original_correct_counts'])
        for g,pool in enumerate(['B','C']):
            mc=means[g].argmax(-1)==labels
            for k,v in original.items():
                fc=v.argmax(-1)==labels
                compare({'rescued':int(np.count_nonzero(mc&~fc)),'broken':int(np.count_nonzero(~mc&fc))},ep['pools'][pool]['mean_minus_controls'][k])
        qq=[r for r in records if r['task_id']==task['task_id']];assert len(qq)==75
        for qi,q in enumerate(qq):
            assert q['query_position']==qi and q['label']==qi//15 and q['image_key']==task['image_keys'][25+qi]
            pred={k:int(v[qi].argmax()) for k,v in original.items()}
            pools={pool:{'cyclic':cycles[g,:,qi].argmax(-1).tolist(),'mean':int(means[g,qi].argmax()),'cells':cp[g,:,:,qi].argmax(-1).tolist()} for g,pool in enumerate(['B','C'])}
            compare(pred,q['original_predictions']);compare(pools,q['pool_predictions']);expected_rows.append(q)
    def check_counts(rows,val):
        n=len(rows);assert val['n']==n
        controls={k:sum(q['original_predictions'][k]==q['label'] for q in rows) for k in CONTROLS};compare(controls,val['original_correct_counts'])
        for k in CONTROLS:compare(controls[k]*100/n,val['original_accuracy_pct'][k])
        for pool in ['B','C']:
            v=val['pools'][pool];counts=[sum(q['pool_predictions'][pool]['cyclic'][d]==q['label'] for q in rows) for d in range(5)]
            pooled=sum(q['pool_predictions'][pool]['mean']==q['label'] for q in rows)
            compare(counts,v['cyclic']['member_correct_counts']);compare(pooled,v['cyclic']['mean_correct'])
            compare(pooled*100/n,v['cyclic']['mean_accuracy_pct']);compare((pooled-np.mean(counts))*100/n,v['coupling_averaging_gain_pp'])
            for k in CONTROLS:
                rescued=sum(q['pool_predictions'][pool]['mean']==q['label'] and q['original_predictions'][k]!=q['label'] for q in rows)
                broken=sum(q['pool_predictions'][pool]['mean']!=q['label'] and q['original_predictions'][k]==q['label'] for q in rows)
                compare({'difference_correct':pooled-controls[k],'difference_pp':(pooled-controls[k])*100/n,'rescued':rescued,'broken':broken},v['mean_minus_controls'][k])
        compare(float(np.mean([val['pools'][pool]['cyclic']['mean_accuracy_pct'] for pool in ['B','C']])),val['mean_individual_BC_pool_accuracy_pct'])
    check_counts(expected_rows,res['summary'])
    for d,val in res['by_dataset'].items():check_counts([r for r in expected_rows if r['dataset']==d],val)
    # Independently check all loss and within-encoder averages across source episodes.
    for selected,val in [(res['episodes'],res['summary'])]+[([e for e in res['episodes'] if e['dataset']==d],v) for d,v in res['by_dataset'].items()]:
        for pool in ['B','C']:
            for k in ['Brier_member_mean','Brier_mean','dispersion']:compare(float(np.mean([e['pools'][pool]['cyclic'][k] for e in selected])),val['pools'][pool]['cyclic'][k])
            for i in range(5):
                target=val['pools'][pool]['within_encoder'][i];parts=[e['pools'][pool]['within_encoder'][i] for e in selected]
                compare(sum(s['n'] for s in parts),target['n'])
                compare(np.asarray([s['member_correct_counts'] for s in parts]).sum(0).tolist(),target['member_correct_counts'])
                compare(sum(s['mean_correct'] for s in parts),target['mean_correct'])
                for k in ['Brier_member_mean','Brier_mean','dispersion']:compare(float(np.mean([s[k] for s in parts])),target[k])
            for k,source in [('mean_within_encoder_member_accuracy_pct','member_mean_accuracy_pct'),('mean_within_encoder_probability_mean_accuracy_pct','mean_accuracy_pct'),('mean_within_encoder_dispersion','dispersion')]:
                compare(float(np.mean([e['pools'][pool]['within_encoder'][i][source] for e in selected for i in range(5)])),val['pools'][pool][k])
    gpu=sum(m['stages'][s]['seconds'] for s in ['smoke','full']);assert gpu<=cfg['budget']['GPU_total_seconds_including_smoke_and_failures']
    assert pixels_checked==600 and state_hashes==80 and heads==400 and len(expected_rows)==600
    audit={'status':'passed','command':sys.argv,'auditor_sha256':sha(Path(__file__)),'results_sha256':sha(run/'results.json'),
           'per_query_sha256':sha(run/'per_query.jsonl'),'raw_hash_and_pixel_checks':pixels_checked,'initial_trained_state_hashes':state_hashes,
           'adapted_SVD_heads':heads,'frozen_SVD_heads':80,'total_independent_SVD_heads':heads+80,
           'max_score_error':max_error,'frozen_coupling_max_error':max_frozen,
           'all_pairing_marginals_predictions_and_summary_counts_verified':True,'GPU_seconds':gpu,'CPU_seconds':time.monotonic()-started}
    (run/'independent_audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit))


if __name__=='__main__':main()
