"""Independent raw-vector, manifest-label and SVD audit of branch replay."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import resource
import shutil
import sys
import time
import numpy as np
from decision_branch_replay import ROOT,read,write,sha,data,verify,timer


def logsumexp(x,axis,keepdims):
    return np.logaddexp.reduce(x,axis=axis,keepdims=keepdims)


def unit(z):
    a=z-z.mean(axis=1,keepdims=True);d=np.sqrt(np.einsum('ij,ij->i',a,a))[:,None]
    return np.divide(a,d,out=np.zeros_like(a),where=d>1e-12)


def audit(run):
    begin=time.monotonic();timer(30);m=read(run/'metadata.json');assert m['status']=='completed_pending_independent_audit'
    verify(run,m)
    for f,h in m['correction_source_hashes'].items():assert sha(ROOT/f)==sha(run/'source'/f)==h
    result=read(run/'result.json');assert sha(run/'result.json')==m['result_sha256']
    src='scripts/audit_decision_branch_replay.py';dst=run/'source'/src;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/src,dst)
    tasks=read(run/'tasks.json');images=read(run/'images.json');splits=read(run/'splits.json');inputs={i['task_id']:i for i in read(run/'inputs.json')}
    records={(r['task_id'],r['state']):r for r in map(json.loads,(run/'full_records.jsonl').read_text().splitlines())}
    saved=data(run/'analysis_predictions.npz');scores=data(ROOT/m['config']['parent']/'scores.npz')
    rows={(r['task_id'],r['split'],r['visual'],r['text']):r for r in result['episodes']}
    checks=0;svd_errors=[];events=[];numeric_rows=0;cpu_gpu_disagreements=0;near_ties=0;checked_predictions=0;diagonals=0
    for task in tasks:
        tid=task['task_id'];label_by_key={};ordered=[]
        for field,n in [('support',5),('query',15)]:
            for label,ids in enumerate(task['assignments'][field]):
                assert len(ids)==n
                for image_id in ids:
                    key=task['disk']+':'+str(image_id);assert key not in label_by_key
                    ordered.append(key);label_by_key[key]=label
        assert ordered==task['image_keys']
        truth=np.array([label_by_key[k] for k in ordered]);assert np.array_equal(truth[:25],np.arange(25)//5)
        for i,key in enumerate(ordered):assert images[key]['image_id']==int(key.split(':')[-1])
        assert set(splits[tid]['U40']).isdisjoint(splits[tid]['E'])
        assert sorted(splits[tid]['U40']+splits[tid]['E'])==list(range(25,100))
        h=records[tid,'hybrids'];assert sha(run/h['path'])==h['sha256'];hybrids=data(run/h['path']);banks={}
        all_logits={};all_probs={};fused={}
        native_source=data(inputs[tid]['states']['native']['original_logits'])['native_logits'].astype(float)
        native_vector=unit(native_source);native=native_source.argmax(1)
        teacher_prob=scores[tid+'__teacher'];teacher_fused=.5*(native_vector+unit(np.log(teacher_prob)));teacher=teacher_fused.argmax(1)
        np.testing.assert_allclose(native_vector,saved[tid+'__native'],atol=2e-14,rtol=0)
        np.testing.assert_allclose(teacher_fused,saved[tid+'__actual_teacher_fused'],atol=2e-14,rtol=0)
        for vi in m['config']['states']:
            rec=records[tid,vi];assert sha(run/rec['path'])==rec['sha256'];bank=data(run/rec['path']);banks[vi]=bank
            assert bank['Vnative'].dtype==bank['Tnative'].dtype==np.float16
            old=data(inputs[tid]['states'][vi]['original_logits']);key=inputs[tid]['states'][vi]['key']
            np.testing.assert_array_equal(bank['logits'],old[key]);diagonals+=1
            if vi=='native':np.testing.assert_array_equal(bank['F'],old['adapted_F'])
            assert rec['parameter_hash_before']==rec['parameter_hash_after']
            for ti in m['config']['states']:
                z=hybrids[vi+'__'+ti].astype(float);v=bank['Vnative'].astype(float)*4
                tr=records[tid,ti];tb=data(run/tr['path'])['Tnative'].astype(float)
                dot=np.einsum('nd,kd->nk',v,tb);acc=512*2**-24/(1-512*2**-24)
                bound=acc*np.einsum('nd,kd->nk',abs(v),abs(tb))+abs(dot)*2**-11+2**-24
                assert np.all(abs(dot-z)<=bound)
                numeric_rows+=100;cpu_gpu_disagreements+=int(np.sum(dot.argmax(1)!=z.argmax(1)))
                for i,w in enumerate(z.argmax(1)):
                    keep=np.arange(5)!=w;near_ties+=int(not np.all(dot[i,w]-dot[i,keep]>bound[i,w]+bound[i,keep]))
                if vi==ti:np.testing.assert_array_equal(z,bank['logits'])
                p=np.exp(z-logsumexp(z,axis=1,keepdims=True));g=.5*(native_vector+unit(z))
                stem=tid+'__'+vi+'__'+ti+'__'
                np.testing.assert_allclose(p,saved[stem+'standalone'],atol=1e-15,rtol=0)
                np.testing.assert_allclose(g,saved[stem+'fused'],atol=2e-14,rtol=0)
                all_logits[vi,ti]=z;all_probs[vi,ti]=p;fused[vi,ti]=g;checks+=2;checked_predictions+=100
            x=bank['F'].astype(float);x=x/np.sqrt(np.einsum('ij,ij->i',x,x))[:,None]
            mu=x[:25].mean(0);scale=np.sqrt(np.sum((x[:25]-mu)**2)/25);phi=(x-mu)/scale
            u,s,vt=np.linalg.svd(phi[:25],full_matrices=False);y=np.eye(5)[truth[:25]]-.2
            beta=vt.T@((s/(s*s+.8))[:,None]*(u.T@y));z=phi@beta+.2
            stem=tid+'__'+vi+'__ridge_';err=float(abs(z-saved[stem+'standalone']).max());assert err<2e-12
            svd_errors.append(err);g=.5*(native_vector+unit(z))
            np.testing.assert_allclose(g,saved[stem+'fused'],atol=2e-12,rtol=0)
            p=np.exp(z-logsumexp(z,axis=1,keepdims=True));all_logits[vi,'common_ridge']=z;all_probs[vi,'common_ridge']=p;fused[vi,'common_ridge']=g;checks+=2;checked_predictions+=100
        original_student=fused['teacher_reference','teacher_reference'].argmax(1)
        for split in ['U40','E']:
            ids=np.array(splits[tid][split]);y=truth[ids];nn=native[ids];tt=teacher[ids]
            missing=(nn!=y)&(tt==y)&(original_student[ids]!=y)
            for (vi,ti),g in fused.items():
                row=rows[tid,split,vi,ti];pred=g[ids].argmax(1);single=all_probs[vi,ti][ids].argmax(1)
                for name,chosen in [('standalone',single),('fused',pred)]:
                    nc=nn==y;pc=chosen==y
                    expected={'correct':int(pc.sum()),'n':len(ids),'rescues':int((~nc&pc).sum()),'breaks':int((nc&~pc).sum())}
                    assert row[name]==expected
                values={'teacher_context_agreement':int((pred==tt).sum()),'teacher_proposed_changes':int((tt!=nn).sum()),
                    'teacher_change_agreement':int(((tt!=nn)&(pred==tt)).sum()),'original_missing_teacher_rescues':int(missing.sum()),
                    'recovered_original_missing_rescues':int((missing&(pred==y)).sum())}
                assert all(row[k]==v for k,v in values.items());checks+=7
                lp=all_logits[vi,ti][ids]-logsumexp(all_logits[vi,ti][ids],axis=1,keepdims=True)
                kl=np.sum(teacher_prob[ids]*(np.log(teacher_prob[ids])-lp))/len(ids)
                assert abs(row['teacher_KL']-kl)<1e-12;checks+=1
            for i in ids:
                if teacher[i]!=native[i]:
                    a=int(native[i]);b=int(teacher[i]);events.append(dict(task_id=tid,dataset=task['dataset'],split=split,image_index=int(i),image_key=ordered[i],
                        truth=int(truth[i]),native=a,teacher_context=b,teacher_is_rescue=bool(native[i]!=truth[i] and b==truth[i]),
                        originally_missing_rescue=bool(native[i]!=truth[i] and b==truth[i] and original_student[i]!=truth[i]),
                        routes={vi+'__'+ti:dict(prediction=int(g[i].argmax()),pair_margin=float(g[i,b]-g[i,a])) for (vi,ti),g in fused.items()}))
    assert len(rows)==96 and diagonals==12 and len(svd_errors)==12 and numeric_rows==3600 and checked_predictions==4800
    for split,visual in result['aggregates'].items():
        for vi,bank in visual.items():
            for ti,agg in bank.items():
                rr=[r for r in result['episodes'] if (r['split'],r['visual'],r['text'])==(split,vi,ti)]
                for kind in ['standalone','fused']:
                    assert all(agg[kind][k]==sum(r[kind][k] for r in rr) for k in ['correct','n','rescues','breaks'])
                assert all(agg[k]==sum(r[k] for r in rr) for k in ['teacher_context_agreement','teacher_proposed_changes','teacher_change_agreement','original_missing_teacher_rescues','recovered_original_missing_rescues'])
                assert abs(agg['mean_teacher_KL']-np.mean([r['teacher_KL'] for r in rr]))<1e-12
    assert result['audit']['uncertified_near_tie_rows']==near_ties and result['audit']['CPU_GPU_winner_differences']==cpu_gpu_disagreements
    write(run/'comparison_retention_events.json',events)
    out=dict(status='passed',UTC=datetime.now(timezone.utc).isoformat(),command=[sys.executable,*sys.argv],source_sha256={src:sha(dst)},
        parent_input_source_hashes_checked=len(m['parent_hashes'])+len(m['source_hashes'])+len(m['artifact_hashes']),
        image_order_and_labels_verified_from_manifest=True,diagonal_archive_replays=diagonals,independent_SVD_ridge_verifications=12,max_SVD_prediction_error=max(svd_errors),
        numeric_rows=numeric_rows,CPU_GPU_winner_differences=cpu_gpu_disagreements,uncertified_near_ties=near_ties,
        reconstructed_prediction_rows=checked_predictions,metric_and_score_check_units=checks,teacher_proposed_change_events=len(events),
        missing_E_rescues=sum(e['originally_missing_rescue'] for e in events if e['split']=='E'),
        elapsed_seconds=time.monotonic()-begin,CPU_max_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
        GPU_seconds=0,new_training=0,new_fits_other_than_verification=0)
    write(run/'audit.json',out);shutil.copy2(run/'result.json',run/'result_before_independent_audit.json');shutil.copy2(run/'metadata.json',run/'metadata_before_independent_audit.json')
    result['status']='completed_audited_pending_interpretation';result['audit'].update(status='passed',independent_audit_sha256=sha(run/'audit.json'));write(run/'result.json',result)
    m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'),result_sha256=sha(run/'result.json'));write(run/'metadata.json',m)
    print(json.dumps(out),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
