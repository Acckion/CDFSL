"""Select support-defined class pairs, then export label-blinded reference panels."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'clip_baseline'))
from run_carrier_role_pilot import standard_image, scripted_cpu_float


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def thumb(path):
    with Image.open(path) as im:
        im.load(); im=im.convert('RGB')
        scale=min(1.,256/max(im.size))
        return im.resize(tuple(round(v*scale) for v in im.size),Image.Resampling.LANCZOS)


def sheets(out,rows):
    for page in range((len(rows)+11)//12):
        canvas=Image.new('RGB',(3*288,4*286),'white'); draw=ImageDraw.Draw(canvas)
        for i,r in enumerate(rows[page*12:page*12+12]):
            im=thumb(r['path']); x=(i%3)*288;y=(i//3)*286
            draw.text((x+8,y+3),r['blind_id']+'  '+str(im.size),fill='black')
            canvas.paste(im,(x+8,y+25))
            im.save(out/'blind_images'/(r['blind_id']+'.png'))
        canvas.save(out/f'blind_sheet_{page:02d}.png')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    start=time.monotonic();cp=ROOT/'experiments/configs/reference_attribute_value_pilot.json';cfg=json.loads(cp.read_text())
    out=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_reference_attributes'+('_smoke' if args.smoke else ''))
    out.mkdir(parents=True);(out/'blind_images').mkdir();print(out,flush=True)
    meta={'status':'running','command':[sys.executable]+sys.argv,'config':cfg,'smoke_only':args.smoke,'training':False,'query_access_before_pair_selection':False,
          'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'sources':{},'config_sha256':sha(cp),'runner_sha256':sha(__file__)}
    def save():meta['elapsed_seconds']=time.monotonic()-start;write(out/'metadata.json',meta)
    for p in [cp,Path(__file__),ROOT/'scripts/run_carrier_role_pilot.py']:shutil.copy2(p,out/p.name)
    (out/'git.diff').write_bytes(subprocess.check_output(['git','diff','HEAD'],cwd=ROOT));(out/'git-status.txt').write_bytes(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT))
    save()
    try:
        assert torch.cuda.is_available()
        torch.set_num_threads(2);torch.manual_seed(1730)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(cfg['budget']['gpu_max_allocated_gib']*2**30/torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.reset_peak_memory_stats();meta['gpu']=torch.cuda.get_device_name();meta['cuda']=torch.version.cuda
        from clip.model import build_model
        from data.datamgr import TransformLoader
        wp=ROOT/cfg['clip_weights'];assert sha(wp)==cfg['clip_sha256'];meta['weights_sha256']=sha(wp)
        jit=torch.jit.load(str(wp),map_location='cpu').eval();model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False)
        jit=scripted_cpu_float(jit);transform=TransformLoader(224).get_composed_transform(aug=False);meta['preprocessing']=repr(transform)
        indexes={};manifests={};support_rows=[]
        for disk,name in cfg['datasets'].items():
            ip=ROOT/'datasets'/disk/'novel.json';mp=ip.with_name(cfg['manifest']);ix=json.loads(ip.read_text());mm=json.loads(mp.read_text())
            assert sha(ip)==mm['index_sha256'];indexes[disk]=ix;manifests[disk]=mm
            meta['sources'][name]={'index_sha256':sha(ip),'manifest_sha256':sha(mp)}
            for e in cfg['episode_ids']:
                ep=mm['episodes'][e];s=[i for c in ep['support'] for i in c];q=[i for c in ep['query'] for i in c]
                assert len(set(s+q))==100
                for c in range(5):
                    for pos,i in enumerate(ep['support'][c]):
                        assert ix['image_labels'][i]==ep['class_ids'][c]
                        support_rows.append({'disk':disk,'dataset':name,'episode':e,'class_slot':c,'position':pos,'image_id':i,'path':ix['image_names'][i]})
        if args.smoke:support_rows=[next(r for r in support_rows if r['disk']==d and r['position']==p) for d in cfg['datasets'] for p in [0,1]]
        features={};parity=False
        def extract(rows):
            nonlocal parity
            unique={r['path']:r for r in rows if r['path'] not in features};rr=list(unique.values())
            for i in range(0,len(rr),cfg['budget']['clip_batch_size']):
                assert time.monotonic()-start<cfg['budget']['smoke_seconds' if args.smoke else 'clip_seconds']
                batch=rr[i:i+cfg['budget']['clip_batch_size']];ims=[]
                for r in batch:
                    with Image.open(r['path']) as im:im.load();ims.append(transform(im.convert('RGB')))
                x=torch.stack(ims)
                with torch.inference_mode():f=standard_image(model,x.cuda()).float().cpu()
                assert torch.isfinite(f).all()
                if not parity:
                    with torch.inference_mode():ref=jit.visual(x).float()
                    torch.testing.assert_close(f,ref,rtol=1e-4,atol=2e-5);meta['official_forward_max_abs_difference']=float((f-ref).abs().max());parity=True
                for r,ft in zip(batch,f):features[r['path']]=(ft/ft.norm()).numpy()
        extract(support_rows)
        if args.smoke:
            meta.update(status='completed',support_images=len(support_rows),query_images=0,peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30);save();return
        write(out/'all_support_rows.json',support_rows)
        np.savez_compressed(out/'all_support_features.npz',features=np.stack([features[r['path']] for r in support_rows]))
        meta['all_support_features_sha256']=sha(out/'all_support_features.npz')
        tasks=[];panel=[]
        for disk,name in cfg['datasets'].items():
            ix=indexes[disk];mm=manifests[disk]
            for e in cfg['episode_ids']:
                ep=mm['episodes'][e]
                proto=np.stack([np.mean([features[ix['image_names'][j]] for j in ep['support'][c]],axis=0) for c in range(5)])
                proto=proto/np.linalg.norm(proto,axis=1,keepdims=True);sim=proto@proto.T
                a,b=min([(a,b) for a in range(5) for b in range(a+1,5)],key=lambda ab:(-float(sim[ab]),ab))
                task={'dataset':name,'disk':disk,'episode':e,'pair_slots':[a,b],'support_prototype_cosine':float(sim[a,b]),'class_ids':[ep['class_ids'][a],ep['class_ids'][b]],'rows':[]}
                for cls,c in enumerate([a,b]):
                    for split,n in [('support',5),('query',10)]:
                        for pos,i in enumerate(ep[split][c][:n]):
                            r={'task_id':len(tasks),'disk':disk,'dataset':name,'episode':e,'class_slot':c,'pair_label':cls,'split':split,'position':pos,'image_id':i,'path':ix['image_names'][i]}
                            assert ix['image_labels'][i]==ep['class_ids'][c]
                            task['rows'].append(len(panel));panel.append(r)
                tasks.append(task)
        write(out/'tasks_locked_before_query_features.json',tasks)
        meta['tasks_locked_sha256']=sha(out/'tasks_locked_before_query_features.json');save()
        extract([r for r in panel if r['split']=='query'])
        rng=np.random.default_rng(cfg['blinding_seed']);order=rng.permutation(len(panel));blind=[]
        for i,j in enumerate(order):
            r=panel[int(j)].copy();r['original_panel_row']=int(j);r['blind_id']=f'R{i:03d}';r['file_sha256']=sha(r['path']);r['measurement_size']=list(thumb(r['path']).size);blind.append(r)
        write(out/'blinded_mapping_private.json',blind);write(out/'tasks.json',tasks)
        np.savez_compressed(out/'clip_features.npz',**{r['blind_id']:features[r['path']] for r in blind})
        sheets(out,blind)
        meta.update(status='awaiting_blind_reference_annotation',image_assignments=len(panel),unique_images=len(set(r['path'] for r in panel)),
                    feature_cache_sha256=sha(out/'clip_features.npz'),blinded_mapping_sha256=sha(out/'blinded_mapping_private.json'),
                    peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        save();(out/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
        print(json.dumps({'run':str(out),'images':len(panel),'unique_images':meta['unique_images'],'tasks':len(tasks),'classification_results_computed':False,'peak_gib':meta['peak_gpu_allocated_gib']}),flush=True)
    except Exception as e:meta.update(status='failed',error=repr(e));save();raise


if __name__=='__main__':main()
