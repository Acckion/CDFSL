"""Independent SVD teacher recovery, image/feature provenance and decision audit."""
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda:stream.read(1024*1024),b''):h.update(part)
    return h.hexdigest()


def normalize(x):
    x=np.array(x,float,copy=True);x-=x.mean(-1,keepdims=True)
    return x/np.sqrt(np.sum(x*x,axis=-1,keepdims=True))


def main():
    start=time.monotonic();run=ROOT/sys.argv[1];reg=read(run/'registration.json');cfg=reg['config']
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('audit cap')))
    signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert reg['input_hashes']=={p:sha(ROOT/p) for p in reg['input_hashes']}
    assert reg['source_hashes']=={p:sha(ROOT/p) for p in reg['source_hashes']}
    assert reg['artifact_hashes']=={p:sha(run/p) for p in reg['artifact_hashes']}
    state=read(run/'state.json');assert state['status']=='completed'
    assert state['model_hash_before']==state['model_hash_after']==reg['expected_parameter_hash']
    assert sha(run/'complete_features.npz')==state['feature_sha256']
    assert sha(run/'batch_records.json')==state['batch_records_sha256']
    assert read(run/'GPU_smoke.json')['status']=='passed'
    inv=read(run/'inventory.json');images=read(run/'images.json');tasks=read(run/'tasks.json')
    assert len(inv['reused'])==64 and len(inv['missing'])==334 and len(inv['wanted_keys'])==398
    allkeys=[k for t in tasks for k in t['all_image_keys'][25:75]]
    assert set(allkeys)==set(inv['wanted_keys']) and len(allkeys)==400
    # Processor only; no second model/GPU forward and no teacher language call.
    from transformers import AutoProcessor
    proc=AutoProcessor.from_pretrained(str(ROOT/cfg['model_folder']),local_files_only=True,trust_remote_code=False,min_pixels=50176,max_pixels=50176)
    crops={}
    for key,r in images.items():
        assert sha(r['path'])==r['sha256']
        with Image.open(r['path']) as source:
            crop=source.convert('RGB').resize((257,257),Image.Resampling.BILINEAR).crop((16,16,240,240))
        assert hashlib.sha256(np.asarray(crop).tobytes()).hexdigest()==r['crop224_sha256'];crops[key]=crop
    index={k:i for i,k in enumerate(inv['wanted_keys'])}
    with np.load(run/'complete_features.npz') as z:features=z['V'].copy()
    assigned=[];batch_count=0
    for r in read(run/'batch_records.json'):
        assert sha(run/r['path'])==r['sha256']
        cpu=proc.image_processor(images=[crops[k] for k in r['keys']],return_tensors='pt')
        assert cpu['image_grid_thw'].tolist()==[[1,14,14]]*5
        assert hashlib.sha256(cpu['pixel_values'].float().numpy().tobytes()).hexdigest()==r['pixel_values_sha256']
        with np.load(run/r['path']) as z:v=z['V']
        for i,key in enumerate(r['keys'][:r['retained_count']]):
            np.testing.assert_array_equal(features[index[key]],v[i]);assigned.append(key)
        batch_count+=1
    assert assigned==inv['missing'] and batch_count==67
    for key,loc in inv['reused'].items():
        assert sha(ROOT/loc['path'])==loc['sha256']
        with np.load(ROOT/loc['path']) as z:np.testing.assert_array_equal(features[index[key]],z['V'][loc['row']])
    for case in read(run/'GPU_smoke.json')['cases']:
        cpu=proc.image_processor(images=[crops[k] for k in case['keys']],return_tensors='pt')
        assert hashlib.sha256(cpu['pixel_values'].float().numpy().tobytes()).hexdigest()==case['pixel_values_sha256']
        assert case['archived_and_repeat_bitexact']
    summary=read(run/'summary.json');descriptors=read(run/'prediction_descriptors.json')
    assert read(run/'predictions_frozen_before_truth_join.json')['predictions_sha256']==sha(run/'predictions.npz')
    fr=ROOT/cfg['feature_run'];ts=ROOT/cfg['teacher_score_run'];bc=ROOT/cfg['fold_BC_run'];nq=ROOT/cfg['fold_query_run']
    bcm=read(bc/'metadata.json');bcr={(r['task_id'],r['fold']):r for stage in ['smoke','full'] for r in bcm['stages'][stage]['outputs']}
    nr={(r['task_id'],r['fold']):r for r in read(nq/'records.json')}
    max_svd=0.;outcome_paths=0;class_paths=0
    with np.load(run/'teacher_coefficients.npz') as co,np.load(ts/'profiles_and_scores.npz') as parent,np.load(run/'predictions.npz') as pred,np.load(nq/'native_score_bank.npz') as ns:
        for t in tasks:
            tid=t['task_id']
            with np.load(fr/'features'/f'{tid}.npz') as z:aq=z['V'].astype(float)
            aq/=np.linalg.norm(aq,axis=1,keepdims=True)
            vv=features[[index[k] for k in t['all_image_keys'][25:75]]].astype(float);vv/=np.linalg.norm(vv,axis=1,keepdims=True)
            teacher=[];native=[]
            for f in range(5):
                keep=np.flatnonzero(np.arange(25)%5!=f);x=aq[keep];mu=x.mean(0);scale=np.sqrt(np.sum((x-mu)**2)/20)
                xx=(x-mu)/scale;u,sv,vh=np.linalg.svd(xx,full_matrices=False)
                w=(vh.T*(sv/(sv*sv+.8)))@u.T@(np.eye(5)[keep//5]-.2)
                beta=4*w/scale;intercept=.8-mu@beta
                max_svd=max(max_svd,float(np.max(np.abs(beta-co[tid+'__beta'][f]))))
                np.testing.assert_allclose(aq@beta+intercept,parent[tid+'__teacher_logits'][f],atol=1e-10,rtol=0)
                teacher.append(vv@beta+intercept)
                rec=bcr[tid,f];assert rec['trained_parameter_hash']==nr[tid,f]['trained_parameters_hash']
                with np.load(bc/rec['path']) as z:
                    np.testing.assert_array_equal(z['held_native'],ns[tid+'__native4_support'][np.arange(5)*5+f])
                    native.append(z['BC_native'].astype(float))
            teacher=np.array(teacher);native=np.array(native)
            for pool,a,b in [('B',0,25),('C',25,50)]:
                key=tid+'__'+pool
                np.testing.assert_allclose(pred[key+'__teacher_logits'],teacher[:,a:b],atol=1e-10,rtol=0)
                np.testing.assert_array_equal(pred[key+'__native'],native[:,a:b].argmax(-1).ravel())
                np.testing.assert_array_equal(pred[key+'__teacher'],teacher[:,a:b].argmax(-1).ravel())
                np.testing.assert_array_equal(pred[key+'__fused'],(normalize(native[:,a:b])+normalize(teacher[:,a:b])).argmax(-1).ravel())
        for row in summary['paths']:
            key=row['key'];pool=row['pool'];yy=np.repeat(np.arange(5),5 if pool!='Q' else 15)
            if pool!='A_OOF':yy=np.tile(yy,5)
            a=pred[key+'__native']==yy;b=pred[key+'__fused']==yy;t=pred[key+'__teacher']==yy
            expected=dict(n=len(yy),native_correct=int(a.sum()),teacher_correct=int(t.sum()),fusion_correct=int(b.sum()),rescues=int((~a&b).sum()),breaks=int((a&~b).sum()),
                native_wrong_teacher_right=int((~a&t).sum()),native_right_teacher_wrong=int((a&~t).sum()),both_wrong=int((~a&~t).sum()),both_wrong_fusion_correct=int((~a&~t&b).sum()),both_correct_fusion_wrong=int((a&t&~b).sum()))
            for name,val in expected.items():assert row[name]==val
            assert abs(row['fusion_gain_pp']-100*(b.sum()-a.sum())/len(yy))<1e-12;outcome_paths+=1
            for cr in [x for x in summary['class_records'] if x['key']==key]:
                ix=yy==cr['class_position']
                for name,val in [('n',ix.sum()),('native_correct',a[ix].sum()),('teacher_correct',t[ix].sum()),('fusion_correct',b[ix].sum()),('rescues',(~a[ix]&b[ix]).sum()),('breaks',(a[ix]&~b[ix]).sum())]:assert cr[name]==int(val)
                class_paths+=1
    assert max_svd<1e-10 and outcome_paths==32 and class_paths==160
    report=dict(status='passed',source_sha256=sha(Path(__file__)),summary_sha256=sha(run/'summary.json'),predictions_sha256=sha(run/'predictions.npz'),
        command=[sys.executable,*sys.argv],input_hashes_verified=len(reg['input_hashes']),exact_model_hash_and_four_domain_smoke=True,
        cached_BC_vectors_verified=64,new_BC_vectors_and_processor_hashes_verified=334,new_batches_verified=batch_count,
        teacher_functions_independent_SVD_verified=40,max_SVD_coefficient_error=max_svd,native_fold_held_parity_verified=40,outcome_paths_verified=outcome_paths,class_paths_verified=class_paths,
        independent_new_image_GPU_forward=False,scope='Parameter/pixel/feature provenance and independent teacher and outcome replay; no second new-image GPU forward.',
        CPU_wall_seconds=time.monotonic()-start,new_neural_fits=0,GPU_seconds=0,goal_complete=False)
    (run/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
