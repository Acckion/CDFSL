"""Source-only cached-feature test; never loads any target images or labels."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
import torch
import compare_adaptation as base
from class_pair_connectivity import euler,predict,ridge,unit

ROOT=base.ROOT;CONFIG=ROOT/'experiments/configs/class_pair_connectivity.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def topology_reference(m):
    def components(mask,diagonal):
        a=mask.copy();h,w=a.shape;n=0
        neighbors=[(dy,dx) for dy in [-1,0,1] for dx in [-1,0,1] if (dy or dx) and (diagonal or abs(dy)+abs(dx)==1)]
        for y in range(h):
            for x in range(w):
                if not a[y,x]:continue
                n+=1;stack=[(y,x)];a[y,x]=False
                while stack:
                    yy,xx=stack.pop()
                    for dy,dx in neighbors:
                        ny,nx=yy+dy,xx+dx
                        if 0<=ny<h and 0<=nx<w and a[ny,nx]:a[ny,nx]=False;stack.append((ny,nx))
        return n
    return components(m,True)-components(np.pad(~m,1,constant_values=True),False)+1


def prepare():
    begin=time.monotonic();cfg=read(CONFIG);src=ROOT/cfg['source_run'];sm=read(src/'metadata.json');assert sm['status']=='completed' and sm['cache_sha256']['validation']==cfg['cache_sha256']
    assert base.sha256(ROOT/cfg['cache'])==cfg['cache_sha256'];z=torch.load(ROOT/cfg['cache'],map_location='cpu',weights_only=False);idx=read(ROOT/cfg['index'])
    assert base.sha256(ROOT/cfg['index'])==z['index_sha256'];assert base.sha256(idx['array_path'])==z['array_sha256']==idx['array_sha256']
    raw=np.load(idx['array_path'],mmap_mode='r');assert z['tokens'].shape==(256,49,768) and z['features'].shape==(256,512) and z['pretrained_split_forward_parity']=='passed'
    hashes=[];labels=z['labels'].numpy();ids=np.array(z['array_ids']);assert len(set(ids))==256
    for label,i in zip(labels,ids):
        h=hashlib.sha256(raw[i].tobytes()).hexdigest();assert h==idx['image_sha256'][i] and int(i) in idx['class_indices'][z['class_names'][label]];hashes.append(h)
    assert len(set(hashes))==256
    rng=np.random.default_rng(cfg['episode_seed']);episodes=[]
    for eid in range(cfg['episodes']):
        classes=rng.choice(16,5,replace=False);support=[];query=[]
        for c in classes:
            draw=rng.choice(np.flatnonzero(labels==c),10,replace=False);support.extend(draw[:5].tolist());query.extend(draw[5:].tolist())
        assert len(set(support+query))==50;episodes.append(dict(episode_id=eid,class_ids=classes.tolist(),support=support,query=query))
    # Mathematical smoke tests precede all real-data classifier outcomes.
    rng=np.random.default_rng(2193);masks=rng.random((512,7,7))>rng.uniform(.1,.9,(512,1,1));actual=euler(masks);expected=np.array([topology_reference(v) for v in masks]);np.testing.assert_array_equal(actual,expected)
    np.testing.assert_array_equal(euler(np.rot90(masks,axes=(-2,-1))),actual)
    known=np.zeros((4,7,7),bool);known[1,2:5,2:5]=True;known[2,1,1]=known[2,5,5]=True;known[3,1:6,1:6]=True;known[3,2:5,2:5]=False;np.testing.assert_array_equal(euler(known),[0,1,2,0])
    xx=rng.normal(size=(40,12));yy=np.repeat(np.arange(5),5);y=np.eye(5)[yy];xc=xx[:25]-xx[:25].mean(0);w=np.linalg.solve(xc.T@xc+np.eye(12),xc.T@(y-y.mean(0)));primal=(xx[25:]-xx[:25].mean(0))@w+y.mean(0);dual=ridge(xx@xx.T,yy);err=float(np.abs(primal-dual).max());assert err<1e-10
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_class_pair_connectivity');run.mkdir();paths=['scripts/class_pair_connectivity.py','scripts/run_class_pair_connectivity.py','scripts/audit_class_pair_connectivity.py','experiments/configs/class_pair_connectivity.json','docs/literature/class_pair_connectivity_20261019.json'];shas={}
    for p in paths:shas[p]=base.sha256(ROOT/p);shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'episodes.json',episodes);write(run/'source_pixels.json',dict(array_ids=ids.tolist(),sha256=hashes,labels=labels.tolist()));write(run/'math_smoke.json',dict(random_masks=512,euler_independent_components_and_holes_exact=True,rotation90_exact=True,known_masks_exact=True,ridge_primal_dual_max_error=err))
    for n,cmd in [('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze']),('git.diff',['git','diff','--no-ext-diff','HEAD']),('git-status.txt',['git','status','--short'])]:(run/n).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    m=dict(status='registered',config=cfg,source_hashes=shas,source_metadata_sha256=base.sha256(src/'metadata.json'),episodes_sha256=base.sha256(run/'episodes.json'),source_pixels_sha256=base.sha256(run/'source_pixels.json'),source_index_sha256=z['index_sha256'],source_array_path=idx['array_path'],source_array_sha256=z['array_sha256'],cache_sha256=cfg['cache_sha256'],weights_sha256=sm['weights_sha256'],
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-begin,prepare_command=[sys.executable,*sys.argv],stages={},failures=[],target_data_used=False,GPU_seconds=0,neural_fits=0)
    assert m['CPU_prepare_seconds']<=120;write(run/'metadata.json',m);print(run,flush=True)


def execute(run,stage):
    begin=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages'] and not torch.cuda.is_available()
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=180-sum(v['elapsed_seconds'] for v in m['stages'].values())
    def timeout(*_):raise TimeoutError('Fixed180secondCPUcomputeincludingallsmoke')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining);rec=dict(status='running',completed_episodes=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-begin;write(run/'metadata.json',m)
    save()
    try:
        for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==h==base.sha256(run/Path(p).name)
        assert base.sha256(run/'episodes.json')==m['episodes_sha256'] and base.sha256(ROOT/cfg['cache'])==cfg['cache_sha256']
        torch.set_num_threads(2);z=torch.load(ROOT/cfg['cache'],map_location='cpu',weights_only=False);F=unit(z['features'].numpy().astype('float64'));T=unit(z['tokens'].numpy().astype('float64'));arrayids=np.array(z['array_ids'])
        eps=read(run/'episodes.json')[:2] if stage=='smoke' else read(run/'episodes.json');ys=np.repeat(np.arange(5),5);allout={k:[] for k in cfg['conditions']};actual_eps=[];permutation_error=0.;degenerate=0
        with (run/(stage+'_episodes.jsonl')).open('x') as stream:
            for ep in eps:
                ids=np.array(ep['support']+ep['query']);pred,info=predict(F[ids],T[ids],ys,arrayids[ids],cfg)
                if stage=='smoke':
                    permutation=np.array([2,0,4,1,3]);p,_=predict(F[ids],T[ids],permutation[ys],arrayids[ids],cfg)
                    for k in pred:
                        err=float(np.abs(pred[k]-p[k][:,permutation]).max());permutation_error=max(permutation_error,err);assert err<1e-8,(k,err)
                scores={k:float(np.mean(v.argmax(1)==ys)*100) for k,v in pred.items()};degenerate+=info['degenerate_pair_directions'];actual_eps.append(ep['episode_id'])
                for k in allout:allout[k].append(pred[k])
                stream.write(json.dumps(dict(episode_id=ep['episode_id'],scores=scores,**info))+'\n');stream.flush();rec['completed_episodes']+=1;save()
        out=run/(stage+'_predictions.npz');np.savez_compressed(out,**{k:np.stack(v) for k,v in allout.items()},episode_ids=np.array(actual_eps),query_labels=ys)
        rec.update(status='completed',prediction_sha256=base.sha256(out),label_permutation_max_error=permutation_error,degenerate_pair_directions=degenerate);m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,episodes=rec['completed_episodes'],seconds=rec['elapsed_seconds'],label_permutation_max_error=permutation_error)),flush=True)
    except BaseException as e:rec['status']='failed';m['status']='failed';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full']);a=p.parse_args()
    if a.prepare:prepare()
    else:execute(a.run.resolve(),a.stage)
