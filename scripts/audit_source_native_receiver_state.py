"""Independently reconstruct source heads, pixels, fixed risks and outcome counts."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha, timer


def softmax(x):
    e=np.exp(x-np.max(x,axis=-1,keepdims=True));return e/np.sum(e,axis=-1,keepdims=True)


def centered_direction(x):
    c=(x-x.mean(axis=-1,keepdims=True)).astype(np.float64)
    return c/np.sqrt(np.sum(c*c,axis=-1,keepdims=True))


def svd_scores(x,ids):
    x=np.array(x,dtype=np.float64);x/=np.sqrt((x*x).sum(axis=1,keepdims=True))
    mu=x[ids].mean(0);c=x[ids]-mu;u,s,v=np.linalg.svd(c,full_matrices=False)
    scale2=np.mean(np.einsum('ij,ij->i',c,c));target=np.eye(5)[ids//5]-.2
    coef=(v.T*(s/(s*s+.8*scale2)))@u.T@target
    return 4*(x-mu)@coef+.8


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';start=time.monotonic();timer(120)
    reg=read(run/'registration.json');cfg=reg['config'];summary=read(run/'summary.json');tasks=read(run/'tasks.json')
    write(run/'audit_registration.json',dict(command=[sys.executable,*sys.argv],source_sha256=sha(__file__),
        summary_sha256=sha(run/'summary.json'),predictions_sha256=sha(run/'predictions.npz')))
    shutil.copy2(__file__,run/'source'/Path(__file__).name)
    for path,h in reg['source_hashes'].items():assert sha(path)==h
    for path,h in reg['input_hashes'].items():assert sha(path)==h
    assert sha(run/'tasks.json')==reg['tasks_sha256'] and sha(run/'images.json')==reg['images_sha256']
    oldtasks=read(ROOT/cfg['task_run']/'tasks.json');first={}
    for t in sorted(oldtasks,key=lambda t:t['episode_id']):
        if t['split']=='validation':first.setdefault(t['focal_class'],t)
    assert len(tasks)==32 and [t['focal_class'] for t in tasks]==np.repeat(np.arange(16),2).tolist()
    spec=reg['original_source_spec'];index=read(spec['index']);raw=np.load(spec['array_path'],mmap_mode='r')
    rawimages=read(run/'images.json');lemma=dict(l.split('\t',1) for l in (ROOT/cfg['lemma_file']).read_text().splitlines())
    with np.load(ROOT/cfg['source_run']/'source_features.npz') as z:xf=z['validation_X'].copy()
    with np.load(ROOT/cfg['qwen_run']/'source_qwen_features.npz') as z:tv=z['validation_V'].copy()
    with np.load(ROOT/cfg['factorial_run']/'scores_and_predictions.npz') as z:old={k:z[k] for k in z.files}
    with np.load(ROOT/cfg['risk_run']/'models.npz') as z:models={k:z[k] for k in z.files}
    with np.load(run/'predictions.npz') as z:bank={k:z[k] for k in z.files}
    records=read(run/'formal_records.json');assert len(records)==32
    from PIL import Image
    import torch
    from torchvision.transforms import functional as vf,InterpolationMode
    expected_pixels={}
    for aid,v in rawimages.items():
        row=raw[int(aid)];assert hashlib.sha256(row.tobytes()).hexdigest()==v['raw_sha256']==index['image_sha256'][int(aid)]
        crop=vf.center_crop(vf.resize(Image.fromarray(row).convert('RGB'),[257,257],InterpolationMode.BILINEAR),[224,224])
        x=vf.normalize(vf.to_tensor(crop),[.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711])
        expected_pixels[int(aid)]=hashlib.sha256(x.numpy().tobytes()).hexdigest()
    max_head=0.;max_risk=0.;teacher_heads=0;receiver_heads=0;cells=0
    sums={r:{k:0 for k in ['baseline_correct','fusion_correct','changed','rescues','breaks','both_wrong']} for r in ['ridge','initial','joint']}
    sum_method={(r,m):dict(correct=0,accepted=0,rescues=0,breaks=0,brier=0.,nll=0.) for r in sums for m in ['C_class','X_class']}
    trans={name:np.zeros((4,4),int) for name in ['ridge_to_initial','initial_to_joint']}
    source_specs=read(ROOT/cfg['source_run']/'source_images.json')
    assert not set(source_specs['train']['class_names'])&set(source_specs['validation']['class_names'])
    assert not set(source_specs['train']['image_sha256'])&set(source_specs['validation']['image_sha256'])
    truth_all=np.tile(np.arange(5).repeat(5),2);y=truth_all[25:]
    for t,rec,row in zip(tasks,records,summary['episodes']):
        key=t['task_id'];origin=first[t['focal_class']];part=origin[t['mode']]
        assert t['rows']==part['rows'] and t['source_task_id']==origin['task_id'] and t['episode_id']==origin['episode_id']
        synsets=[spec['class_names'][i] for i in part['classes']]
        assert t['synsets']==synsets and t['class_names']==[lemma[s].split(',')[0].strip().replace('_',' ') for s in synsets]
        assert len(set(t['array_ids']))==50
        assert t['array_ids']==[spec['array_ids'][i] for i in t['rows']]
        for i,aid in enumerate(t['array_ids']):assert aid in index['class_indices'][synsets[truth_all[i]]]
        assert rec['task_id']==key and row['task_id']==key
        assert rec['steps']==100 and rec['trainable_parameters']==1476608 and rec['frozen_parameters_exact'] and not rec['SDR'] and not rec['query_labels_passed']
        assert rec['initialization_seed']==t['initialization_seed'] and rec['optimizer_seed']==100000000+t['episode_id']
        assert rec['actual_options']['n_shot']==5 and rec['actual_options']['encoder']=='both' and not rec['actual_options']['use_sdr']
        assert rec['pixel_hashes']==[expected_pixels[aid] for aid in t['array_ids']]
        for k in ['output','adapters']:assert sha(run/rec[k])==rec[k+'_sha256']
        adapters=torch.load(run/rec['adapters'],map_location='cpu',weights_only=True);assert set(adapters)==set(rec['adaptive_names'])
        h=hashlib.sha256()
        for n in sorted(adapters):
            v=adapters[n].contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(v.numpy().tobytes())
        assert h.hexdigest()==rec['trained_adaptive_hash'] and rec['initial_adaptive_hash']!=rec['trained_adaptive_hash']
        for group in ['image_encoder','text_encoder']:assert any(group in n and 'lora_' in n for n in rec['changed_names'])
        assert 'prompt_learner.ctx' in rec['changed_names']
        teacher=[]
        for f in range(5):
            logits=svd_scores(tv[t['rows']],np.array([i for i in range(25) if i%5!=f]));e=np.max(abs(logits-old[key+'__T4'][f]));max_head=max(max_head,float(e));assert e<1e-10
            teacher.append(logits);teacher_heads+=1
        teacher=np.array(teacher);tp=softmax(teacher).mean(0);np.testing.assert_allclose(tp,bank[key+'__teacher'],atol=1e-12,rtol=0)
        assert row['teacher_correct']==int((tp[25:].argmax(1)==y).sum())
        held=np.array([teacher[i%5,i] for i in range(25)]);hit=held.argmax(1)==truth_all[:25];skill=hit.reshape(5,5).sum(1)
        ridge=svd_scores(xf[t['rows']],np.arange(25));receiver_heads+=1
        e=float(np.max(abs(ridge-old[key+'__fullR'])));max_head=max(max_head,e);assert e<1e-10
        with np.load(run/rec['output']) as z:scores={'ridge':old[key+'__fullR'],'initial':z['initial'],'joint':z['adapted']}
        pairs={}
        for receiver,logits in scores.items():
            direction=centered_direction(logits);a=direction.argmax(1);b=(direction+centered_direction(np.log(tp))).argmax(1)
            np.testing.assert_array_equal(a,bank[key+'__'+receiver+'__A']);np.testing.assert_array_equal(b,bank[key+'__'+receiver+'__B'])
            bp=softmax(4*direction);top=tp.argmax(1);ii=np.arange(50);bs=np.sort(bp,1);ts=np.sort(tp,1)
            x=np.column_stack([bp[ii,a],bp[ii,b],tp[ii,a],tp[ii,b],tp[ii,top],bp[ii,top],bs[:,-1]-bs[:,-2],ts[:,-1]-ts[:,-2],
                -(bp*np.log(bp)).sum(1)/np.log(5),-(tp*np.log(tp)).sum(1)/np.log(5),top==b,np.full(50,hit.mean()),np.log((skill[b]+.5)/(5-skill[a]+.5))])
            a=a[25:];b=b[25:];mask=a!=b;pairs[receiver]=(a,b);saved=row['receivers'][receiver]
            values=dict(baseline_correct=int((a==y).sum()),fusion_correct=int((b==y).sum()),changed=int(mask.sum()),
                rescues=int(((a!=y)&(b==y)).sum()),breaks=int(((a==y)&mask).sum()),both_wrong=int(((a!=y)&(b!=y)&mask).sum()))
            for k,v in values.items():assert saved[k]==v;sums[receiver][k]+=v
            target=np.where(a==y,0,np.where(b==y,1,2))
            for method in ['C_class','X_class']:
                cols=models[method+'__columns'];design=np.column_stack([np.ones(50),(x[:,cols]-models['mean'][cols])/models['std'][cols]])
                pr=1/(1+np.exp(-design@models[method+'__beta0']));pc=1/(1+np.exp(-design@models[method+'__beta1']))
                risk=np.column_stack([1-pr,pr*pc,pr*(1-pc)])[25:]
                err=float(np.max(abs(risk-bank[key+'__'+receiver+'__'+method+'__risk'][25:])));max_risk=max(max_risk,err);assert err<1e-11
                accept=mask&(risk[:,1]>risk[:,0]);pred=np.where(accept,b,a)
                np.testing.assert_array_equal(pred,bank[key+'__'+receiver+'__'+method+'__decision'][25:])
                mm=saved['methods'][method];vals=dict(correct=int((pred==y).sum()),accepted=int(accept.sum()),rescues=int(((a!=y)&(pred==y)).sum()),breaks=int(((a==y)&accept).sum()))
                for k,v in vals.items():assert mm[k]==v;sum_method[receiver,method][k]+=v
                br=float(((risk-np.eye(3)[target])**2).sum(1)[mask].sum());nl=float(-np.log(np.maximum(risk[np.arange(25),target],1e-15))[mask].sum())
                assert abs(br-mm['changed_Brier_sum'])<1e-9 and abs(nl-mm['changed_NLL_sum'])<1e-8
                sum_method[receiver,method]['brier']+=br;sum_method[receiver,method]['nll']+=nl;cells+=1
        for oldname,newname in [('ridge','initial'),('initial','joint')]:
            a,b=pairs[oldname];c,d=pairs[newname]
            cat=lambda u,v:np.where(u==v,0,np.where(u==y,2,np.where(v==y,1,3)))
            mat=np.zeros((4,4),int)
            for i,j in zip(cat(a,b),cat(c,d)):mat[i,j]+=1
            saved=row['transitions'][oldname+'_to_'+newname];np.testing.assert_array_equal(mat,saved['transition_matrix']);trans[oldname+'_to_'+newname]+=mat
            same=(a!=b)&(c!=d)&(a==c)&(b==d);assert int(same.sum())==saved['same_ordered_changed_pair']
            target=np.eye(3)[np.where(a==y,0,np.where(b==y,1,2))]
            for method in ['C_class','X_class']:
                p0=bank[key+'__'+oldname+'__'+method+'__risk'][25:];p1=bank[key+'__'+newname+'__'+method+'__risk'][25:]
                mm=saved['methods'][method]
                assert abs(mm['same_pair_Brier_old_sum']-((p0-target)**2).sum(1)[same].sum())<1e-9
                assert abs(mm['same_pair_Brier_new_sum']-((p1-target)**2).sum(1)[same].sum())<1e-9
                assert mm['old_accepted_same_pair']==int(((p0[:,1]>p0[:,0])&same).sum())
                assert mm['new_accepted_same_pair']==int(((p1[:,1]>p1[:,0])&same).sum())
    assert cells==192 and teacher_heads==160 and receiver_heads==32
    for receiver,values in sums.items():
        saved=summary['aggregate']['all']['receivers'][receiver]
        for k,v in values.items():assert saved[k]==v
        for method in ['C_class','X_class']:
            for k,v in sum_method[receiver,method].items():
                field={'brier':'changed_Brier_sum','nll':'changed_NLL_sum'}.get(k,k)
                assert abs(saved['methods'][method][field]-v)<1e-8
    for k,v in trans.items():np.testing.assert_array_equal(v,summary['aggregate']['all']['transitions'][k]['transition_matrix'])
    bootstrap=np.random.default_rng(20261023).integers(0,16,(4000,16))
    for mode,contrasts in summary['contrasts'].items():
        rows=[q for q in summary['episodes'] if mode=='all' or q['mode']==mode]
        for name,value in contrasts.items():
            transition,quantity=name.split('__');oldname,newname=transition.split('_to_')
            def number(q,receiver):
                v=q['receivers'][receiver];m=v['methods']['X_class']
                if quantity in ['baseline_correct','fusion_correct']:return v[quantity]
                if quantity=='X_correct':return m['correct']
                if quantity=='X_minus_fusion':return m['correct']-v['fusion_correct']
                if quantity=='fusion_net':return v['fusion_correct']-v['baseline_correct']
                return m['changed_Brier_sum']
            values=np.array([sum(number(q,newname)-number(q,oldname) for q in rows if q['focal_class']==c)/sum(q['focal_class']==c for q in rows) for c in range(16)])
            scale=1 if quantity=='X_Brier_sum' else 4
            assert abs(value['mean']-values.mean()*scale)<1e-10
            np.testing.assert_allclose(value['descriptive_CI95'],np.quantile(np.mean(values[bootstrap],axis=1)*scale,[.025,.975]),atol=1e-10,rtol=0)
    resource={}
    for stage in ['smoke','formal']:
        rr=[read(q) for q in run.glob(stage+'_resource_attempt*.json')];assert rr and all(q['confirmed_terminal'] for q in rr)
        assert rr[-1]['returncode']==0 and all(q['status']=='completed' for q in rr)
        elapsed=sum(q['elapsed_seconds'] for q in rr);assert elapsed<=cfg['budget']['GPU_'+('smoke' if stage=='smoke' else 'formal')+'_seconds']
        maximum=max([o['MiB'] for q in rr for o in q['observations']]+[0]);assert maximum<=5120
        resource[stage]=dict(elapsed_seconds=elapsed,discretely_observed_process_max_MiB=maximum)
    assert read(run/'live_process_handle.json')['status']=='confirmed_terminal'
    write(run/'audit.json',dict(status='passed',source_hashes=len(reg['source_hashes']),input_hashes=len(reg['input_hashes']),
        actual_neural_fits=32,adaptive_state_hashes_checked=32,unique_raw_images=len(rawimages),pixel_assignments_checked=1600,
        independent_SVD_teacher_heads=teacher_heads,independent_SVD_receiver_heads=receiver_heads,max_head_error=max_head,
        independently_replayed_risk_task_cells=cells,max_risk_error=max_risk,paired_transition_tables=64,resources=resource,
        same_ordered_pair_risks_replayed=True,all36_descriptive_intervals_recomputed=True,
        GPU_seconds=0,CPU_audit_seconds=time.monotonic()-start,target_outcomes_read=False,confirmation=False,goal_complete=False))
    print(read(run/'audit.json'))


if __name__=='__main__':main()
