"""Independent readout, input construction and scalar-response audit."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
from PIL import Image
from run_kd_readout_replication import ROOT,read,write,sha,timer


def audit(run):
    started=time.monotonic();timer(720)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    import torch
    from run_multiimage_support import processor
    from teacher_contrast_replication import verify
    m=read(run/'metadata.json');verify(run,m);cfg=m['config']
    assert m['status']=='completed_pending_audit' and read(run/'CPU_smoke.json')['status']=='passed' and read(run/'GPU_smoke.json')['status']=='passed'
    assert sha(run/'outputs.json')==m['outputs_sha256'] and sha(run/'summary.json')==m['summary_sha256']
    g=m['stages']['GPU'];assert g['status']=='completed' and g['parameter_hash_before']==g['parameter_hash_after']==m['expected_parameter_hash']
    used=sum(s['elapsed_seconds'] for s in m.get('GPU_history',[]))
    assert g['completed_tasks']==64 and used+g['elapsed_seconds']<=2100 and g['peak_GPU_reserved_bytes']<=3*1024**3
    p=processor(Path(m['model_folder']));registry=read(run/'images.json')
    inputs={e['task_id']:e for e in read(run/'inputs.json')};outputs={e['task_id']:e for e in read(run/'outputs.json')}
    summary=read(run/'summary.json');episodes={e['task_id']:e for e in summary['episodes']};accum=[]
    maxima=dict(primal_teacher_score=0.,contribution=0.,canonical_token_mean=0.,response=0.,processor_energy=0.)
    checked=0;repair_records=[]
    for task in read(run/'tasks.json'):
        tid=task['task_id'];inp=inputs[tid];out=outputs[tid];e=episodes[tid]
        for path,hashkey in [('path','sha256'),('inputs_path','inputs_sha256'),('response_path','response_sha256')]:assert sha(run/out[path])==out[hashkey]
        assert sha(run/inp['head_path'])==inp['head_sha256']
        with np.load(run/inp['head_path']) as archive:h={k:archive[k] for k in archive.files}
        with np.load(run/out['path']) as archive:z={k:archive[k] for k in archive.files}
        with np.load(run/out['response_path']) as archive:resp={k:archive[k] for k in archive.files}
        info=read(run/out['inputs_path'])
        with np.load(inp['features']) as f:np.testing.assert_array_equal(z['V'],f['V'])
        x=z['V'].astype(float);x/=np.linalg.norm(x,axis=1,keepdims=True)
        mus=[];scales=[];weights=[];scores=[]
        for f in range(5):
            train=[j for j in range(25) if j%5!=f];mu=np.sum(x[train],axis=0)/20
            scale=np.linalg.norm(x[train]-mu)/math.sqrt(20)
            u,s,vh=np.linalg.svd((x[train]-mu)/scale,full_matrices=False)
            target=np.array([[float(j==i//5)-.2 for j in range(5)] for i in train])
            w=vh.T@((s/(s*s+.8))[:,None]*(u.T@target))
            score=(x-mu)/scale@w+.2
            maxima['primal_teacher_score']=max(maxima['primal_teacher_score'],float(np.max(abs(score-h['z'][f]))))
            assert np.max(abs(score-h['z'][f]))<3e-12
            mus.append(mu);scales.append(scale);weights.append(w);scores.append(score)
        with np.load(inp['native']) as n:native=n['native_logits'].astype(float)
        allimages=[];changedimages=[];records=info['interventions']
        for i,key in enumerate(task['image_keys']):
            source=registry[key];assert sha(source['path'])==source['sha256']
            with Image.open(source['path']) as im:im=np.asarray(im.convert('RGB').resize((257,257),Image.Resampling.BILINEAR).crop((16,16,240,240)))
            assert hashlib.sha256(im.tobytes()).hexdigest()==source['crop224_sha256'];allimages.append(im)
            folds=[i%5] if i<25 else list(range(5));average=np.mean([scores[f][i] for f in folds],axis=0)
            a=max(range(5),key=lambda j:float(native[i,j]));b=max((j for j in range(5) if j!=a),key=lambda j:float(average[j]))
            orient=1 if average[a]>=average[b] else -1
            assert h['pair'][i].tolist()==[a,b] and h['direction'][i]==orient
            coefficient=sum((weights[f][:,a]-weights[f][:,b])/scales[f] for f in folds)/len(folds)
            values=np.array([float(np.dot(token.astype(float),coefficient))*orient/(49*np.linalg.norm(z['V'][i].astype(float))) for token in z['tokens'][i]])
            values+=(orient*(average[a]-average[b])-sum(values))/49
            maxima['contribution']=max(maxima['contribution'],float(np.max(abs(values-z['maps'][i]))))
            assert np.max(abs(values-z['maps'][i]))<3e-12
            high=sorted(range(49),key=lambda j:(-values[j],j))[:4];low=sorted(range(49),key=lambda j:(values[j],j))[:4]
            r=records[i];assert r['high']==high and r['low']==low
            mean=np.array([im[:,:,j].astype(float).sum()/(224*224) for j in range(3)],dtype=np.float32)
            np.testing.assert_array_equal(mean,np.asarray(r['mean'],np.float32))
            energies=[]
            for positions in [high,low]:
                total=0.
                for j in positions:
                    rr,cc=divmod(j,7);total+=float(np.sum((im[rr*32:rr*32+32,cc*32:cc*32+32].astype(float)-mean)**2))
                energies.append(total)
            common=min(energies);alphas=[math.sqrt(common/v) if common>0 else 0 for v in energies]
            np.testing.assert_allclose(alphas,r.get('initial_alphas',r['alphas']),rtol=0,atol=1e-15)
            assert common==r['intended_common_RGB_energy']
            calibration=r.get('calibration',dict(triggered=False))
            repair=r.get('bilateral_repair')
            legacy_alphas=r['alphas'] if repair is None else repair['legacy_final_alphas']
            if not calibration['triggered']:np.testing.assert_allclose(alphas,legacy_alphas,rtol=0,atol=1e-15)
            else:
                k=calibration['adjusted_view'];assert legacy_alphas[k]<=alphas[k]
                assert legacy_alphas[1-k]==alphas[1-k]
                best=min(calibration['candidates'],key=lambda v:(abs(v[1]-calibration['target_BF16_energy']),v[0]))
                assert legacy_alphas[k]==best[0]
            if repair is not None:
                assert repair['version']=='bilateral_BF16_energy_v2'
                orig=p.image_processor(images=[im],return_tensors='pt')['pixel_values'].bfloat16().float()
                def measured_energy(k,alpha):
                    view=im.astype(np.float32).copy()
                    for j in [high,low][k]:
                        rr,cc=divmod(j,7);sl=np.s_[rr*32:rr*32+32,cc*32:cc*32+32]
                        view[sl]=(1-alpha)*im[sl].astype(np.float32)+alpha*mean
                    incoming=p.image_processor(images=[view],return_tensors='pt')['pixel_values'].bfloat16().float()
                    return float(((incoming-orig).double()**2).sum())
                aa=list(legacy_alphas);ee=list(repair['legacy_final_energies'])
                assert ee==calibration['final_BF16_energy']
                assert [measured_energy(k,aa[k]) for k in range(2)]==ee
                assert abs(ee[0]-ee[1])/max(max(ee),1)>.02
                assert len(repair['steps'])<=16
                for step in repair['steps']:
                    assert step['alphas_before']==aa and step['energies_before']==ee
                    assert abs(ee[0]-ee[1])/max(max(ee),1)>.02
                    k=max(range(2),key=lambda j:ee[j]);target=ee[1-k]
                    assert step['adjusted_view']==k and step['target_energy']==target
                    candidates=step['candidates'];assert candidates[:2]==[[0.,0.],[aa[k],ee[k]]]
                    assert len(candidates)==(26 if target>0 else 2)
                    lo=0.;hi=aa[k]
                    for alpha,value in candidates[2:]:
                        assert alpha==(lo+hi)/2
                        assert measured_energy(k,alpha)==value
                        if value>target:hi=alpha
                        else:lo=alpha
                    chosen=min((v for v in candidates if v[1]<=target),key=lambda v:(-v[1],v[0]))
                    assert step['selected_alpha']==chosen[0] and step['selected_energy']==chosen[1]
                    assert chosen[0]<=aa[k] and chosen[1]<=target
                    aa[k],ee[k]=chosen
                if repair['zero_fallback']:
                    assert len(repair['steps'])==16 and abs(ee[0]-ee[1])/max(max(ee),1)>.02
                    aa=[0.,0.];ee=[0.,0.]
                assert aa==r['alphas']==repair['final_alphas'] and ee==repair['final_energies']
                assert abs(ee[0]-ee[1])/max(max(ee),1)<=.02
                assert repair['null_incoming_pair']==(max(ee)==0.)
                repair_records.append(dict(task_id=tid,image_index=i,rounds=len(repair['steps']),
                                           zero_fallback=repair['zero_fallback'],null_incoming_pair=repair['null_incoming_pair'],
                                           legacy_relative_gap=repair['legacy_relative_gap'],final_relative_gap=repair['final_relative_gap']))
            for positions,alpha in zip([high,low],r['alphas']):
                view=im.astype(np.float32).copy();outside=np.ones((224,224),bool)
                for j in positions:
                    rr,cc=divmod(j,7);sl=np.s_[rr*32:rr*32+32,cc*32:cc*32+32]
                    view[sl]=(1-alpha)*im[sl].astype(np.float32)+alpha*mean;outside[sl]=False
                assert outside.sum()==224*224-4096 and np.array_equal(view[outside],im[outside]);changedimages.append(view)
            maxima['canonical_token_mean']=max(maxima['canonical_token_mean'],float(np.max(abs(z['tokens'][i].astype(float).mean(0)-z['V'][i]))))
        assert maxima['canonical_token_mean']<2e-5
        original=[]
        for j in range(0,100,5):original.append(p.image_processor(images=allimages[j:j+5],return_tensors='pt')['pixel_values'].reshape(5,196,1536))
        original=torch.cat(original)
        for j in range(0,200,5):
            pixels=p.image_processor(images=changedimages[j:j+5],return_tensors='pt')['pixel_values'].reshape(5,196,1536)
            for k in range(5):
                i=(j+k)//2;v=(j+k)%2
                assert hashlib.sha256(pixels[k].numpy().tobytes()).hexdigest()==info['processed_view_hashes'][j+k]
                energy=float(((pixels[k]-original[i]).double()**2).sum())
                bfenergy=float(((pixels[k].bfloat16().float()-original[i].bfloat16().float()).double()**2).sum())
                maxima['processor_energy']=max(maxima['processor_energy'],abs(energy-float(z['energy'][i,v])),abs(bfenergy-float(z['bfenergy'][i,v])))
                assert energy==z['energy'][i,v] and bfenergy==z['bfenergy'][i,v];checked+=1
        assert np.max(abs(z['bfenergy'][:,0]-z['bfenergy'][:,1])/np.maximum(z['bfenergy'].max(1),1))<=.02
        actual=[]
        for view in [None,0,1]:
            means=z['V'] if view is None else z['changed'][:,view]
            features=means.astype(float);features/=np.linalg.norm(features,axis=1,keepdims=True)
            zs=[(features-mus[f])/scales[f]@weights[f]+.2 for f in range(5)]
            per=[]
            for i,(a,b) in enumerate(h['pair']):
                folds=[i%5] if i<25 else list(range(5));margins=[4*h['direction'][i]*(zs[f][i,a]-zs[f][i,b]) for f in folds]
                per.append([sum(1/(1+math.exp(-v)) for v in margins)/len(folds),sum(margins)/len(folds)])
            actual.append(np.array(per))
        gap=actual[2]-actual[1]
        for name,v in zip(['original','high','low'],actual):
            maxima['response']=max(maxima['response'],float(np.max(abs(v-resp[name]))));np.testing.assert_allclose(v,resp[name],rtol=0,atol=3e-11)
        np.testing.assert_allclose(gap,resp['gap'],rtol=0,atol=3e-11)
        rec=dict(dataset=task['dataset'])
        for key,value in [('support_gap_probability',gap[:25,0].mean()),('query_gap_probability',gap[25:,0].mean()),('query_gap_margin',gap[25:,1].mean()),('query_high_reduction',(actual[0][25:,0]-actual[1][25:,0]).mean()),('query_low_reduction',(actual[0][25:,0]-actual[2][25:,0]).mean())]:
            assert abs(value-e[key])<3e-11;rec[key]=float(value)
        pref=np.where(h['direction']>0,h['pair'][:,0],h['pair'][:,1]);truth=np.arange(75)//15;correct=pref[25:]==truth
        assert int(correct.sum())==e['preferred_class_correct'] and int((h['pair'][25:]==truth[:,None]).any(1).sum())==e['query_pair_trueclass_coverage']
        for name,mask in [('preferred_correct',correct),('preferred_wrong',~correct)]:
            r=e['query_strata'][name];assert r['n']==int(mask.sum())
            if mask.any():assert abs(r['gap_probability']-float(gap[25:,0][mask].mean()))<3e-11
        accum.append(rec)
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(16,size=(8000,4,16))
    for field,key in [('primary','query_gap_probability'),('support','support_gap_probability'),('raw_margin','query_gap_margin'),('query_high_reduction','query_high_reduction'),('query_low_reduction','query_low_reduction')]:
        array=np.array([[e[key] for e in accum if e['dataset']==d] for d in cfg['datasets']]);boot=[]
        for sample in draws:boot.append(sum(sum(float(array[d,j]) for j in sample[d]) for d in range(4))/64)
        rec=summary[field];assert abs(rec['mean']-array.mean())<3e-11
        np.testing.assert_allclose(rec['descriptive_CI95'],np.quantile(boot,[.025,.975]),rtol=0,atol=3e-11)
        for d,name in enumerate(cfg['datasets']):assert abs(rec['by_dataset'][name]-array[d].mean())<3e-11
    report=dict(status='passed',tasks=64,canonical_image_assignments=6400,changed_inputs_independently_reconstructed=checked,
                readouts_primal_SVD_verified=320,max_errors=maxima,all_scalar_responses_and_statistics_verified=True,
                bilateral_repair_records=repair_records,technical_repair_count=len(repair_records),
                repaired_null_incoming_pairs=sum(r['null_incoming_pair'] for r in repair_records),
                parameter_hash_preserved=True,query_labels_absent_from_construction=True,
                CPU_audit_seconds=time.monotonic()-started,GPU_seconds=0,command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__))
    write(run/'audit.json',report);m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'metadata.json',m)
    signal.setitimer(signal.ITIMER_REAL,0);print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
