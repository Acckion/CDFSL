"""Read-only branch replay of actual U-teacher checkpoints,with native precision."""
import argparse
import contextlib
from datetime import datetime,timezone
import gc
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
import torch
from PIL import Image
from student_evidence_response import load_model,full_state_hash
from teacher_head_transport import ROOT,read,write,sha,data,normalize,counts
from teacher_head_transport_replication import historical_ridge

CONFIG=ROOT/'experiments/configs/decision_branch_replay.json'


def timer(s):
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Fixed stage budget')))
    signal.setitimer(signal.ITIMER_REAL,s)


def probability(z):
    z=np.asarray(z,dtype=float);a=np.exp(z-z.max(-1,keepdims=True));return a/a.sum(-1,keepdims=True)


def direction(z):
    z=np.asarray(z,dtype=float);z=z-z.mean(-1,keepdims=True);n=np.linalg.norm(z,axis=-1,keepdims=True)
    return np.divide(z,n,out=np.zeros_like(z),where=n>1e-12)


def prepare():
    assert not torch.cuda.is_initialized()
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_seconds'])
    parent=ROOT/cfg['parent'];pm=read(parent/'metadata.json');assert pm['status']=='completed_audited'
    tasks=read(parent/'tasks.json');images=read(parent/'images.json');oldinputs={i['task_id']:i for i in read(parent/'inputs.json')}
    records={(r['task_id'],r['condition']):r for r in map(json.loads,(parent/'full_conditions.jsonl').read_text().splitlines())}
    assert len(tasks)==4 and set(t['dataset'] for t in tasks)==set(cfg['datasets'])
    pins={}
    def pin(p,expected=None):
        p=Path(p);h=sha(p)
        if expected is not None:assert h==expected,str(p)
        pins[str(p)]=h
    for f in ['metadata.json','audit.json','tasks.json','images.json','inputs.json','full_conditions.jsonl','splits.json','scores.npz']:pin(parent/f)
    pin(ROOT/cfg['pair_result']);pair=read(ROOT/cfg['pair_result']);pin(ROOT/pair['run']/'predictions.npz')
    pin(ROOT/pm['weights'],pm['weights_sha256'])
    for f,h in pm['imported_source_sha256'].items():pin(ROOT/'clip_baseline'/f,h)
    inputs=[]
    for t in tasks:
        tid=t['task_id'];inp={'task_id':tid,'states':{}}
        for key in t['image_keys']:
            im=images[key];pin(im['path'],im['sha256'])
            with Image.open(im['path']) as f:f.verify()
        for c in cfg['states']:
            rec=t['cached'] if c=='native' else records[tid,c]
            cp=Path(rec['adapters']) if c=='native' else parent/rec['adapters']
            pred=Path(rec['output']) if c=='native' else parent/rec['output']
            pin(cp,rec['adapters_sha256']);pin(pred,rec['output_sha256'])
            s=dict(checkpoint=str(cp),checkpoint_sha256=rec['adapters_sha256'],original_logits=str(pred),
                original_logits_sha256=rec['output_sha256'],key='native_logits' if c=='native' else 'original',
                initial_hash=rec['initial_adapters_sha256'],trained_hash=rec['trained_adapters_sha256'],initialization_seed=t['initialization_seed'])
            ck=torch.load(cp,map_location='cpu',weights_only=True)
            from run_atha_specificity import state_hash
            names=list(ck['trained']);assert len(names)==145
            assert state_hash(ck['initial'],names)==s['initial_hash'] and state_hash(ck['trained'],names)==s['trained_hash']
            inp['states'][c]=s
        with np.load(t['cached']['output'],allow_pickle=False) as z:
            source=data(oldinputs[tid]['controls']['native']['path']);np.testing.assert_array_equal(z['native_logits'],source['original'])
        inputs.append(inp)
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_decision_branch_replay');run.mkdir()
    sources=['scripts/decision_branch_replay.py','scripts/student_evidence_response.py','scripts/compare_adaptation.py','scripts/run_atha_specificity.py',
        'scripts/teacher_head_transport.py','scripts/teacher_head_transport_replication.py',str(CONFIG.relative_to(ROOT)),
        'docs/literature/decision_branch_replay_20261022.json','docs/EXPERIMENT_RULES.md']
    for f in sources:
        dst=run/'source'/f;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dst)
    for name,obj in [('tasks.json',tasks),('images.json',images),('inputs.json',inputs),('splits.json',read(parent/'splits.json'))]:write(run/name,obj)
    m=dict(status='registered',config=cfg,source_hashes={f:sha(ROOT/f) for f in sources},parent_hashes=pins,
        artifact_hashes={f:sha(run/f) for f in ['tasks.json','images.json','inputs.json','splits.json']},
        weights=pm['weights'],weights_sha256=pm['weights_sha256'],source_provenance=pm['source_provenance'],imported_source_sha256=pm['imported_source_sha256'],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),prepare_command=[sys.executable,*sys.argv],
        python=sys.version,torch=torch.__version__,CUDA_build=torch.version.cuda,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-start,
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','LD_LIBRARY_PATH','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        stages={},failures=[],formal_outcomes_opened=False,confirmation=False,goal_complete=False)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--binary']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    m['CPU_prepare_seconds']=time.monotonic()-start
    write(run/'metadata.json',m);write(run/'CPU_smoke.json',dict(status='passed',all12checkpoints_verified=True,all_images_hashed_and_decoded=True,native_probability_source_identity=True,CUDA_initialized=torch.cuda.is_initialized()))
    print(str(run.relative_to(ROOT)),flush=True)


def verify(run,m):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/'source'/p)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h,p
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h


def capture(model,params,x):
    vraw=[];visual=[];features=[];texts=[];logits=[]
    hook=model.image_encoder.register_forward_hook(lambda _m,_a,z:vraw.append(z.detach()))
    try:
        with torch.no_grad():
            for batch in x.split(10):
                params.aux_container={};z=model(batch.cuda(),params=params);v=vraw.pop();assert not vraw
                assert v.dtype==torch.float16 and not torch.is_autocast_enabled('cuda')
                vn=v/v.norm(dim=-1,keepdim=True);tn=params.aux_container['txt_feat'].detach();tn=tn/tn.norm(dim=-1,keepdim=True)
                torch.testing.assert_close((4*vn)@tn.T,z,atol=0,rtol=0)
                visual.append(vn.cpu().numpy().copy());features.append(torch.nn.functional.normalize(v.float(),dim=-1).cpu().numpy().copy())
                texts.append(tn.cpu().numpy().copy());logits.append(z.float().cpu().numpy().copy())
    finally:
        hook.remove();params.aux_container={}
    assert all(np.array_equal(texts[0],t) for t in texts)
    return dict(Vnative=np.concatenate(visual),F=np.concatenate(features),Tnative=texts[0],logits=np.concatenate(logits))


def extract(run,stage):
    m=read(run/'metadata.json');cfg=m['config'];b=cfg['budget'];assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    used=sum(r['elapsed_seconds'] for r in m['stages'].values());remaining=b['GPU_seconds_including_smoke']-used
    assert remaining>0;timer(remaining);start=time.monotonic()
    rec=dict(status='running',completed_states=0,model_image_forwards=0,command=[sys.executable,*sys.argv],elapsed_seconds=0)
    m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        verify(run,m);torch.set_num_threads(b['CPU_threads']);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(b['GPU_memory_GiB']*2**30/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=b['minimum_free_GiB']*2**30
        rec.update(GPU_name=torch.cuda.get_device_name(),visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free)
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        clipstate=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        tasks=read(run/'tasks.json');images=read(run/'images.json');inputs={i['task_id']:i for i in read(run/'inputs.json')}
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);rec['preprocessing']=repr(transform)
        out=run/(stage+'_outputs');out.mkdir()
        with (run/(stage+'_records.jsonl')).open('x') as stream:
            for task in tasks:
                tid=task['task_id'];keys=task['image_keys'][:10] if stage=='smoke' else task['image_keys'];xx=[]
                for key in keys:
                    r=images[key];assert sha(r['path'])==r['sha256']
                    with Image.open(r['path']) as im:xx.append(transform(im.convert('RGB')))
                x=torch.stack(xx);banks={}
                for name in cfg['states']:
                    torch.cuda.reset_peak_memory_stats();entry=inputs[tid]['states'][name]
                    with (run/(stage+'_'+tid+'_'+name+'.log')).open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                        model,params=load_model(task,entry,clipstate)
                    model.requires_grad_(False);before=full_state_hash(model)
                    value=capture(model,params,x);rec['model_image_forwards']+=len(x)
                    archive=data(entry['original_logits']);np.testing.assert_array_equal(value['logits'],archive[entry['key']][:len(x)])
                    if name=='native':np.testing.assert_array_equal(value['F'],archive['adapted_F'][:len(x)])
                    if stage=='smoke':
                        again=capture(model,params,x);rec['model_image_forwards']+=len(x)
                        for k in value:np.testing.assert_array_equal(value[k],again[k])
                    after=full_state_hash(model);assert before==after and all(p.grad is None for p in model.parameters())
                    p=out/(tid+'_'+name+'.npz');np.savez_compressed(p,**value);banks[name]=value
                    stream.write(json.dumps(dict(task_id=tid,dataset=task['dataset'],state=name,path=str(p.relative_to(run)),sha256=sha(p),parameter_hash_before=before,parameter_hash_after=after,
                        cached_logits_bitexact=True,nativeF_bitexact=name=='native',checkpoint_sha256=entry['checkpoint_sha256'],peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved()))+'\n');stream.flush()
                    assert torch.cuda.max_memory_reserved()<=b['GPU_memory_GiB']*2**30
                    rec['completed_states']+=1;save();del model,params,archive;gc.collect();torch.cuda.empty_cache()
                if stage=='full':
                    scores={}
                    with torch.no_grad():
                        for vi in cfg['states']:
                            for ti in cfg['states']:
                                v=torch.as_tensor(banks[vi]['Vnative'],device='cuda');t=torch.as_tensor(banks[ti]['Tnative'],device='cuda')
                                scores[vi+'__'+ti]=torch.cat([(4*q)@t.T for q in v.split(10)]).float().cpu().numpy()
                                if vi==ti:np.testing.assert_array_equal(scores[vi+'__'+ti],banks[vi]['logits'])
                                del v,t
                    p=out/(tid+'_hybrids.npz');np.savez_compressed(p,**scores)
                    stream.write(json.dumps(dict(task_id=tid,state='hybrids',path=str(p.relative_to(run)),sha256=sha(p)))+'\n');stream.flush()
                del x,banks
        rec['status']='completed';m['status']=stage+'_completed';save()
        expected=6 if stage=='smoke' else 12
        assert rec['completed_states']==expected
        print(json.dumps(dict(run=str(run.relative_to(ROOT)),stage=stage,states=rec['completed_states'],seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:
        rec['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise


def analyze(run):
    m=read(run/'metadata.json');assert m['status']=='full_completed';cfg=m['config'];timer(cfg['budget']['CPU_analysis_seconds']);start=time.monotonic();verify(run,m)
    parent=ROOT/cfg['parent'];source=data(parent/'scores.npz');splits=read(run/'splits.json');tasks=read(run/'tasks.json')
    entries={(r['task_id'],r['state']):r for r in map(json.loads,(run/'full_records.jsonl').read_text().splitlines())}
    arrays={};numeric=[];ridge_fits=0;self_checks=0
    for task in tasks:
        tid=task['task_id'];e=entries[tid,'hybrids'];assert sha(run/e['path'])==e['sha256'];hybrid=data(run/e['path']);banks={}
        for state in cfg['states']:
            r=entries[tid,state];assert sha(run/r['path'])==r['sha256'];banks[state]=data(run/r['path'])
        pn=source[tid+'__native'];qt=source[tid+'__teacher'];gn=direction(np.log(pn));target=.5*(gn+direction(np.log(qt)))
        arrays[tid+'__actual_teacher_fused']=target;arrays[tid+'__native']=gn
        for vi in cfg['states']:
            for ti in cfg['states']:
                key=vi+'__'+ti;z=hybrid[key];p=probability(z);fused=.5*(gn+direction(z))
                arrays[tid+'__'+key+'__standalone']=p;arrays[tid+'__'+key+'__fused']=fused
                v=banks[vi]['Vnative'].astype(float)*4;t=banks[ti]['Tnative'].astype(float)
                ref=v@t.T;abs_product=abs(v)@abs(t).T;gam=512*2**-24/(1-512*2**-24)
                bound=gam*abs_product+abs(ref)*2**-11+2**-24
                assert (abs(ref-z)<=bound).all()
                winners=z.argmax(1);cert=[]
                for i,w in enumerate(winners):cert.append(bool(all(ref[i,w]-ref[i,j]>bound[i,w]+bound[i,j] for j in range(5) if j!=w)))
                numeric.append(dict(task_id=tid,visual=vi,text=ti,FP64_dot_max_error=float(abs(ref-z).max()),uncertified_near_tie_rows=int((~np.array(cert)).sum()),CPU_GPU_winner_differences=int((ref.argmax(1)!=winners).sum())))
                if vi==ti:
                    np.testing.assert_array_equal(p,source[tid+'__'+vi]);self_checks+=1
            r=historical_ridge(normalize(banks[vi]['F'],'native_CLIP_F'));arrays[tid+'__'+vi+'__ridge_standalone']=r;arrays[tid+'__'+vi+'__ridge_fused']=.5*(gn+direction(r));ridge_fits+=1
    np.savez_compressed(run/'analysis_predictions.npz',**arrays);write(run/'numeric_audit.json',numeric)
    write(run/'predictions_frozen_before_accuracy.json',dict(UTC=datetime.now(timezone.utc).isoformat(),sha256=sha(run/'analysis_predictions.npz'),numeric_sha256=sha(run/'numeric_audit.json')))
    m['formal_outcomes_opened']=True;write(run/'metadata.json',m)
    rows=[]
    for task in tasks:
        tid=task['task_id'];target=arrays[tid+'__actual_teacher_fused'].argmax(1);native=arrays[tid+'__native'].argmax(1)
        student=arrays[tid+'__teacher_reference__teacher_reference__fused'].argmax(1)
        for split in ['U40','E']:
            ids=np.array(splits[tid][split]);truth=(ids-25)//15;nn=native[ids];tt=target[ids]
            lost=(tt==truth)&(student[ids]!=truth)&(nn!=truth)
            for vi in cfg['states']:
                for ti in cfg['states']+['common_ridge']:
                    key=vi+'__'+ti if ti!='common_ridge' else vi+'__ridge'
                    z=arrays[tid+'__'+key+'__standalone'][ids];p=probability(z) if ti=='common_ridge' else z
                    pred=arrays[tid+'__'+key+'__fused'][ids].argmax(1);change=tt!=nn
                    rows.append(dict(task_id=tid,dataset=task['dataset'],split=split,visual=vi,text=ti,
                        standalone=counts(p.argmax(1),truth,nn),fused=counts(pred,truth,nn),
                        teacher_KL=float(np.mean(np.sum(source[tid+'__teacher'][ids]*(np.log(source[tid+'__teacher'][ids])-np.log(p)),axis=1))),
                        teacher_context_agreement=int((pred==tt).sum()),teacher_proposed_changes=int(change.sum()),teacher_change_agreement=int((change&(pred==tt)).sum()),
                        original_missing_teacher_rescues=int(lost.sum()),recovered_original_missing_rescues=int((lost&(pred==truth)).sum())))
    aggregate={}
    for split in ['U40','E']:
        aggregate[split]={}
        for vi in cfg['states']:
            aggregate[split][vi]={}
            for ti in cfg['states']+['common_ridge']:
                rr=[r for r in rows if r['split']==split and r['visual']==vi and r['text']==ti]
                out={k:{n:sum(r[k][n] for r in rr) for n in ['correct','n','rescues','breaks']} for k in ['standalone','fused']}
                for k in ['teacher_context_agreement','teacher_proposed_changes','teacher_change_agreement','original_missing_teacher_rescues','recovered_original_missing_rescues']:out[k]=sum(r[k] for r in rr)
                out['mean_teacher_KL']=float(np.mean([r['teacher_KL'] for r in rr]));aggregate[split][vi][ti]=out
    old=read(ROOT/cfg['pair_result'])
    assert aggregate['E']['teacher_reference']['teacher_reference']['fused']==old['aggregates']['E']['teacher_reference']['student']
    assert aggregate['E']['native_rank_teacher_confidence']['native_rank_teacher_confidence']['fused']==old['aggregates']['E']['native_rank_teacher_confidence']['student']
    result=dict(status='completed_audited_pending_interpretation',date=cfg['date'],run=str(run.relative_to(ROOT)),config=cfg,aggregates=aggregate,episodes=rows,
        audit=dict(status='passed',all12cached_logits_bitexact=True,all12self_corner_probability_identities=self_checks,FP64_bound_rows=3600,uncertified_near_tie_rows=sum(r['uncertified_near_tie_rows'] for r in numeric),
            CPU_GPU_winner_differences=sum(r['CPU_GPU_winner_differences'] for r in numeric),parameters_and_gradients_unchanged=True,old_primary_E_outcomes_exact=True),
        resources=dict(GPU_seconds=sum(x['elapsed_seconds'] for x in m['stages'].values()),CPU_analysis_seconds=time.monotonic()-start,new_neural_training=0,new_teacher_forwards=0,common_ridge_fits=ridge_fits,
            peak_GPU_reserved_bytes=max(r.get('peak_GPU_reserved_bytes',0) for r in entries.values())),confirmation=False,new_method_claim=False,goal_complete=False)
    assert self_checks==12 and ridge_fits==12
    write(run/'result.json',result);m['status']='completed_audited';m['result_sha256']=sha(run/'result.json');write(run/'metadata.json',m)
    compact={v:{t:dict(correct=r['fused']['correct'],agreement=r['teacher_change_agreement'],rescues_kept=r['recovered_original_missing_rescues'],KL=r['mean_teacher_KL']) for t,r in bank.items()} for v,bank in aggregate['E'].items()}
    print(json.dumps(dict(run=result['run'],E=compact,audit=result['audit'],resources=result['resources'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full','analysis']);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=='analysis':analyze(a.run.resolve())
    else:extract(a.run.resolve(),a.stage)
