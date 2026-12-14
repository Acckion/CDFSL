"""Independent scalar response, support-fit, provenance and statistics audit."""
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
import torch
from torchvision.transforms import functional as VF
from run_kd_readout_replication import ROOT,read,write,sha,timer
from resolution_information import MEAN,STD


def load(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}


def probs(row):
    m=max(float(x) for x in row);v=[math.exp(float(x)-m) for x in row];total=sum(v);return [x/total for x in v]


def centered_change(original,changed):
    result=[]
    for v in changed:
        delta=[float(x)-float(y) for x,y in zip(v,original)];mean=sum(delta)/5;result.extend(x-mean for x in delta)
    return result


def cosine(a,b):
    an=math.sqrt(sum(x*x for x in a));bn=math.sqrt(sum(x*x for x in b))
    return sum(x*y for x,y in zip(a,b))/(an*bn) if an>1e-12 and bn>1e-12 else 0.


def audit(run):
    started=time.monotonic();timer(180);assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    from student_evidence_response import verify
    m=read(run/'metadata.json');verify(run,m);cfg=m['config'];assert m['status']=='completed_pending_audit'
    assert read(run/'CPU_smoke.json')['status']=='passed' and read(run/'GPU_smoke.json')['status']=='passed'
    assert sha(run/'summary.json')==m['summary_sha256'] and sha(run/'metric_files.json')==m['metric_files_sha256']
    g=m['stages']['GPU'];assert g['status']=='completed' and g['completed_states']==40 and g['smoke_states']==4 and g['elapsed_seconds']<=360 and g['peak_GPU_reserved_bytes']<=3*1024**3
    inputs={e['task_id']:e for e in read(run/'inputs.json')};outs={(e['task_id'],e['condition']):e for e in read(run/'outputs.json')};mf={e['task_id']:e for e in read(run/'metric_files.json')}
    summary=read(run/'summary.json');episodes={e['task_id']:e for e in summary['episodes']};registry=read(run/'images.json')
    maximum=0.;state_count=0;input_count=0;accum=[]
    for task in read(run/'tasks.json'):
        tid=task['task_id'];inp=inputs[tid];teacher=load(run/inp['teacher_path']);truth=[i//15 for i in range(75)];saved=load(run/mf[tid]['path']);assert sha(run/mf[tid]['path'])==mf[tid]['sha256']
        records=read(inp['probe_input_path'])['interventions'];hashes_rgb=[];hashes_tensor=[]
        for i,key in enumerate(task['image_keys']):
            r=registry[key];assert sha(r['path'])==r['sha256']
            with Image.open(r['path']) as im:arr=np.array(im.convert('RGB').resize((257,257),Image.Resampling.BILINEAR).crop((16,16,240,240)))
            assert hashlib.sha256(arr.tobytes()).hexdigest()==r['crop224_sha256']
            views=[arr.astype(np.float32)];record=records[i];mean=np.array(record['mean'],np.float32)
            for name,alpha in zip(['high','low'],record['alphas']):
                v=arr.astype(np.float32).copy()
                for j in record[name]:
                    rr,cc=divmod(j,7);sl=np.s_[rr*32:rr*32+32,cc*32:cc*32+32];v[sl]=(1-alpha)*v[sl]+alpha*mean
                views.append(v)
            for v in views:
                hashes_rgb.append(hashlib.sha256(v.tobytes()).hexdigest())
                tensor=VF.normalize(torch.from_numpy(v).permute(2,0,1).contiguous().div(255),MEAN,STD)
                hashes_tensor.append(hashlib.sha256(tensor.numpy().tobytes()).hexdigest());input_count+=1
        assert hashes_rgb==inp['input_hashes']['rgb'] and hashes_tensor==inp['input_hashes']['normalized_tensor']
        task_metrics={};predictions={};all_values={}
        for c in cfg['conditions']:
            out=outs[tid,c];assert sha(run/out['path'])==out['sha256'] and out['evaluation_state_hash_before']==out['evaluation_state_hash_after']
            z=load(run/out['path']);state=inp['states'][c];assert sha(state['checkpoint'])==state['checkpoint_sha256'] and sha(state['original_logits'])==state['original_logits_sha256']
            with np.load(state['original_logits']) as old:np.testing.assert_array_equal(z['original'],old[state['key']])
            values={k:[] for k in ['direction_cosine','pair_cosine','probability_cosine','response_MSE','teacher_point_KL','teacher_coherence','student_zero_response','teacher_zero_response']}
            support_fit=[]
            for i in range(100):
                original=z['original'][i];changed=z['changed'][i];s=centered_change(original,changed);sp0=probs(original);spc=[probs(v) for v in changed];sp=centered_change(sp0,spc)
                a,b=(int(v) for v in teacher['pair'][i]);pair_s=[float(v[a])-float(v[b])-float(original[a])+float(original[b]) for v in changed]
                fs=[i%5] if i<25 else list(range(5));records_metrics={k:[] for k in ['direction_cosine','pair_cosine','probability_cosine','response_MSE','teacher_point_KL']};units=[];zeros=[]
                for f in fs:
                    to=teacher['original'][f,i];tc=teacher['changed'][f,i];t=centered_change(to,tc);tp0=probs(to);tpc=[probs(v) for v in tc];tprob=centered_change(tp0,tpc)
                    pair_t=[float(v[a])-float(v[b])-float(to[a])+float(to[b]) for v in tc]
                    records_metrics['direction_cosine'].append(cosine(s,t));records_metrics['pair_cosine'].append(cosine(pair_s,pair_t));records_metrics['probability_cosine'].append(cosine(sp,tprob))
                    records_metrics['response_MSE'].append(sum((x-y)**2 for x,y in zip(s,t))/10)
                    records_metrics['teacher_point_KL'].append(sum(p*(math.log(p)-math.log(q)) for p,q in zip(tp0,sp0)))
                    tn=math.sqrt(sum(x*x for x in t));units.append([v/tn for v in t] if tn>1e-12 else [0.]*10);zeros.append(int(tn<=1e-12))
                for k,v in records_metrics.items():values[k].append(sum(v)/len(v))
                mean=[sum(u[j] for u in units)/len(units) for j in range(10)];values['teacher_coherence'].append(math.sqrt(sum(x*x for x in mean)));values['student_zero_response'].append(float(math.sqrt(sum(x*x for x in s))<=1e-12));values['teacher_zero_response'].append(sum(zeros)/len(zeros))
                if i<25:support_fit.append(sum(float(p)*(math.log(max(float(p),1e-300))-math.log(q)) for p,q in zip(teacher['own_'+c][i],sp0)))
            for k,v in values.items():
                err=float(np.max(abs(np.asarray(v)-saved[c+'__'+k])));maximum=max(maximum,err);assert err<3e-11
            metrics={split+'_'+key:float(np.mean(value[sl])) for split,sl in [('support',slice(0,25)),('query',slice(25,100))] for key,value in values.items()}
            predictions[c]=z['original'][25:].argmax(1);metrics['own_effective_support_KL']=sum(support_fit)/25;metrics['query_accuracy_pp']=sum(int(v==y) for v,y in zip(predictions[c],truth))*100/75
            for key,value in metrics.items():assert abs(value-episodes[tid]['metrics'][c][key])<3e-11
            task_metrics[c]=metrics;all_values[c]=values;state_count+=1
        tt=np.array(truth);allteacher=(teacher['original'][:,25:].argmax(2)==tt).all(0);pair=teacher['pair'][25:];preferred=np.where(teacher['direction'][25:]>0,pair[:,0],pair[:,1]);native=predictions['native']==tt;raw=predictions['RAW_full']==tt
        masks={'preferred_correct':preferred==tt,'preferred_wrong':preferred!=tt,'native_and_all_teacher_correct':native&allteacher,'RAW_breaks_native':native&~raw,'RAW_rescues_native':~native&raw}
        for name,mask in masks.items():
            r=episodes[tid]['query_strata'][name];assert r['n']==int(mask.sum())
            for c in cfg['conditions']:
                if mask.any():assert abs(r['direction_cosine'][c]-float(np.mean(np.array(all_values[c]['direction_cosine'])[25:][mask])))<3e-11
                else:assert r['direction_cosine'][c] is None
        accum.append(dict(dataset=task['dataset'],metrics=task_metrics))
    ds=cfg['datasets'];draws=np.random.default_rng(cfg['statistics']['seed']).integers(2,size=(8000,4,2))
    def array(c,k):return np.array([[e['metrics'][c][k] for e in accum if e['dataset']==d] for d in ds])
    def check(a,rec):
        boot=[]
        for sample in draws:boot.append(sum(sum(float(a[d,j]) for j in sample[d]) for d in range(4))/8)
        assert abs(rec['mean']-a.mean())<3e-11;np.testing.assert_allclose(rec['descriptive_CI95'],np.quantile(boot,[.025,.975]),rtol=0,atol=3e-11)
        for i,d in enumerate(ds):assert abs(rec['by_dataset'][d]-a[i].mean())<3e-11
    for c in cfg['conditions']:
        for k,rec in summary['metrics'][c].items():check(array(c,k),rec)
    for split in ['support','query']:
        for c in ['RAW_rowshuffle','RAW_flat','native','native_seed']:check(array('RAW_full',split+'_direction_cosine')-array(c,split+'_direction_cosine'),summary['response_contrasts'][split+'__RAW_full_minus_'+c])
    report=dict(status='passed',restored_states=state_count,independent_RGB_and_normalized_inputs=input_count,scalar_image_model_metrics_checked=4000,max_metric_error=maximum,
                all_checkpoint_sources_and_original_logits_verified=True,all_evaluation_state_hashes_preserved=True,all_aggregates_strata_and_bootstraps_verified=True,
                new_GPU_forwards=0,CPU_seconds=time.monotonic()-started,command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__))
    write(run/'audit.json',report);m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
