"""Extract frozen CLIP features for source images absent from comparator training."""
import argparse
import atexit
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime,timezone
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import compare_adaptation as base
from train_comparison_questions import reduce_tokens
from diagnose_content_exchange import prefix,suffix,cpu_float_reference


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--real-smoke',action='store_true');args=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('Requires extraction GPU')
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(3*1024**3/torch.cuda.get_device_properties(0).total_memory)
    source=base.ROOT/'experiments/runs/20261008T011553_610159Z_comparison_questions_source'
    sm=json.loads((source/'metadata.json').read_text());oldpath=source/'train_features.pt'
    assert base.sha256(oldpath)==sm['cache_sha256']['train'];old=torch.load(oldpath,map_location='cpu',weights_only=True)
    ip=base.ROOT/'datasets/miniImageNet_source/train_dedup_v1.json';idx=json.loads(ip.read_text())
    assert base.sha256(ip)==old['index_sha256'] and base.sha256(idx['array_path'])==idx['array_sha256']
    assert old['class_names']==idx['class_names']
    excluded=set(old['array_ids']);excluded_hashes={idx['image_sha256'][i] for i in excluded}
    generator=torch.Generator().manual_seed(1210);ids=[];labels=[]
    names=idx['class_names'][:2] if args.real_smoke else idx['class_names']
    for c,name in enumerate(names):
        pool=[i for i in idx['class_indices'][name] if i not in excluded and idx['image_sha256'][i] not in excluded_hashes]
        chosen=[pool[j] for j in torch.randperm(len(pool),generator=generator)[:2 if args.real_smoke else 16].tolist()]
        assert len(chosen)==(2 if args.real_smoke else 16)
        ids.extend(chosen);labels.extend([c]*len(chosen))
    assert not set(ids)&excluded and not {idx['image_sha256'][i] for i in ids}&excluded_hashes
    out=base.ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_unseen_source_queries');out.mkdir()
    m={'status':'running','smoke_only':args.real_smoke,'command':sys.argv,'gpu':torch.cuda.get_device_name(),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
       'python':sys.version,'torch':torch.__version__,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
       'source_index_sha256':base.sha256(ip),'array_sha256':idx['array_sha256'],'old_train_cache_sha256':base.sha256(oldpath),
       'selected_array_ids':ids,'selected_image_sha256':[idx['image_sha256'][i] for i in ids],'seed':1210,'images_per_class':2 if args.real_smoke else 16,
       'classes':names,'budget':'GPU5 preferred,3GiB cap,900seconds full;120second real-image smoke','target_data_used':False,'failures':[]}
    started=time.monotonic()
    def save():
        m['elapsed_seconds']=time.monotonic()-started;(out/'metadata.json').write_text(json.dumps(m,indent=2)+'\n')
    def finalize():
        if m['status']=='running':m['status']='incomplete';save()
    atexit.register(finalize);signal.signal(signal.SIGTERM,lambda s,f:(_ for _ in ()).throw(KeyboardInterrupt('External bound')))
    for name in ['prepare_unseen_source_queries.py','train_comparison_questions.py','diagnose_content_exchange.py','compare_adaptation.py']:
        (out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    (out/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']));(out/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    (out/'git.diff').write_bytes(subprocess.check_output(['git','diff','HEAD']))
    print(out,flush=True);save()
    try:
        from clip.model import build_model
        from data.datamgr import TransformLoader
        weights=base.ROOT/'experiments/weights/ViT-B-16.pt';assert base.sha256(weights)==base.OFFICIAL_SHA256
        m['clip_weights_sha256']=base.sha256(weights)
        loaded=torch.jit.load(str(weights),map_location='cpu');reference=cpu_float_reference(loaded.visual)
        model=build_model(loaded.state_dict()).float().eval().cuda();model.requires_grad_(False)
        transform=TransformLoader(224).get_composed_transform(aug=False);m['preprocessing']=repr(transform)
        params=SimpleNamespace(aux_container={});array=np.load(idx['array_path'],mmap_mode='r');tokens=[];features=[]
        with torch.no_grad():
            for offset in range(0,len(ids),8):
                if time.monotonic()-started>(105 if args.real_smoke else 870):raise TimeoutError('Source query extraction budget')
                for i in ids[offset:offset+8]:assert hashlib.sha256(array[i].tobytes()).hexdigest()==idx['image_sha256'][i]
                images=torch.stack([transform(Image.fromarray(array[i])) for i in ids[offset:offset+8]]).cuda()
                states=prefix(model.visual,images,params);f=suffix(model.visual,states,params)
                if offset==0:
                    torch.testing.assert_close(f[:2],F.normalize(reference(images[:2].cpu().float()),dim=-1).cuda(),rtol=1e-4,atol=2e-5)
                    m['split_forward_parity']='passed'
                tokens.append(reduce_tokens(states[:,1:]).half().cpu());features.append(f.half().cpu())
        torch.save({'tokens':torch.cat(tokens),'features':torch.cat(features),'labels':torch.tensor(labels),'class_names':names,
                    'array_ids':ids,'image_sha256':[idx['image_sha256'][i] for i in ids],'index_sha256':base.sha256(ip),
                    'array_sha256':idx['array_sha256'],'source_comparator_train_image_disjoint':True},out/'fresh_query_features.pt')
        m['cache_sha256']=base.sha256(out/'fresh_query_features.pt');m['peak_gpu_memory_bytes']=torch.cuda.max_memory_allocated();m['status']='completed';save();print('completed',flush=True)
    except BaseException as error:
        m['status']='incomplete' if isinstance(error,(TimeoutError,KeyboardInterrupt)) else 'failed';m['failures'].append({'type':type(error).__name__,'message':str(error)});save();raise


if __name__=='__main__':main()
