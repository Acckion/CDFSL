"""Bounded validation of NEW independently learned 128-d CTX matching heads.

No CLIP Q/V copying. Frozen CLIP patch features, support-only episodic head
training, fixed final step, target query labels for evaluation only. This is
target-support adaptation, not the original paper's source-domain training.
"""
import argparse
import atexit
import copy
import json
import math
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

import compare_adaptation as base
from cross_transformer import CrossTransformer
from diagnose_cross_transformer import spatial_features, known_correspondence, preview
from train_ctx_head import train_head, parameter_hash


@torch.no_grad()
def measure(head, support_features, query_features, flipped_features, labels,
            support_images, query_images, out, prefix):
    r = head(support_features, query_features, labels)
    for a in r['attention']:
        torch.testing.assert_close(a.sum(-1), torch.ones_like(a[..., 0]), rtol=1e-5, atol=1e-6)
    order = torch.arange(len(support_features)-1, -1, -1, device=support_features.device)
    changed = head(support_features[order].flip(1), query_features.flip(1), labels[order])
    torch.testing.assert_close(r['scores'], changed['scores'], rtol=1e-4, atol=1e-4)
    side = math.isqrt(query_features.shape[1])
    points = [3*side+3, (side//2)*side+side//2, (side-4)*side+side-4]
    shot = int((labels == 0).sum())
    preview(out/f'{prefix}_attention.png', query_images[0], support_images[:shot],
            r['attention'][0][0, points], points)
    return {'scores': {k: v.float().cpu().tolist() for k,v in [('ctx_soft',r['scores']),
                      ('uniform_prototype',r['uniform_scores']), ('ctx_hard',r['hard_scores'])]},
            'attention_by_class': [{'normalized_entropy_mean': float(-(a*a.clamp_min(1e-30).log()).sum(-1).mean()/math.log(a.shape[-1])),
                                   'max_class_mass_error': float((a.sum(-1)-1).abs().max()),
                                   'sampled_attention': a[0,points].cpu().tolist()} for a in r['attention']],
            'sampled_query_index':0, 'sampled_query_patch_indices':points,
            'known_correspondence':known_correspondence(head,support_features,flipped_features),
            'parameter_sha256':parameter_hash(head), 'normalization_and_invariance_checks':'passed'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--datasets',nargs='+',choices=base.DATASETS,default=list(base.DATASETS))
    p.add_argument('--shots',nargs='+',type=int,choices=[1,5],default=[1,5])
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--head-steps',type=int,default=100)
    p.add_argument('--support-views',type=int,default=4)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--gpu-memory-limit-gib',type=float,default=4)
    args=p.parse_args()
    max_steps=3 if args.smoke else 100
    if not 1<=args.steps<=max_steps or not 1<=args.head_steps<=max_steps or not 2<=args.support_views<=4 or not 1<=args.batch_size<=8:
        p.error('Bounded: <=100 baseline/head steps (smoke <=3), 2..4 views, batch<=8')
    torch.set_num_threads(2)
    if args.device=='cuda':
        if not torch.cuda.is_available() or args.gpu_memory_limit_gib<=0: raise ValueError('CUDA and positive memory cap required')
        torch.cuda.set_per_process_memory_fraction(min(args.gpu_memory_limit_gib*1024**3/torch.cuda.get_device_properties(0).total_memory,1))
    from clip.model import CLIP,build_model
    from coop_lora_trainer import CustomCLIP
    from data.datamgr import TransformLoader
    from loralib.utils import apply_lora
    from torchvision import transforms
    weights=base.ROOT/'experiments/weights/ViT-B-16.pt'
    wh=None if args.smoke else base.sha256(weights)
    if not args.smoke and wh!=base.OFFICIAL_SHA256: raise ValueError('CLIP weight hash mismatch')
    state=None if args.smoke else torch.jit.load(str(weights),map_location='cpu').state_dict()
    transform=TransformLoader(224).get_composed_transform(aug=False)
    augment=transforms.Compose([transforms.RandomResizedCrop(224,scale=(.7,1.),ratio=(.9,1.1)),
                               transforms.RandomHorizontalFlip(.5),transforms.ToTensor(),
                               transforms.Normalize([.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711])])
    out=base.ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_learned_ctx')
    out.mkdir()
    meta={'status':'running','smoke_only':args.smoke,'command':sys.argv,'settings':vars(args),
          'head':'new random nn.Linear(input_width,128) shared query/key; separate new nn.Linear(input_width,128) shared value; both trained',
          'clip_qv_copy':False,'head_training_scope':'target episode support only; frozen backbone; not source-domain CTX training',
          'head_optimizer':{'name':'Adam','learning_rate':1.21e-3,'weight_decay':8.86e-5},
          'query_images_or_labels_enter_head_training':False,'query_adaptation':False,'checkpoint_selection':'fixed final steps, none on target labels',
          'augmentation':{'random_resized_crop_scale':[.7,1.],'random_resized_crop_ratio':[.9,1.1],'horizontal_flip_probability':.5,'views':args.support_views,'seed':300000000},
          'head_initialization_seed':700000000,'head_episode_sampling_seed':700000001,
          'source_checkpoint':None,'weights_sha256':wh,'seed':0,
          'features':'CLIP final visual block input after float32 ln_1; 196 patches, no CLS; detached',
          'query_selection':'episode 0, first manifest query per class, seed 0',
          'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
          'git_status':subprocess.check_output(['git','status','--porcelain'],text=True),
          'torch':torch.__version__,'python':sys.version,'cuda_build':torch.version.cuda,
          'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
          'gpu':torch.cuda.get_device_name() if args.device=='cuda' else None,'conditions':[]}
    def save(): (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    def finalize():
        if meta['status']=='running': meta['status']='incomplete'; save()
    def interrupt(signum,frame): raise KeyboardInterrupt(f'Signal {signum}')
    atexit.register(finalize); signal.signal(signal.SIGTERM,interrupt)
    sources=[Path(__file__),Path(__file__).with_name('train_ctx_head.py'),Path(__file__).with_name('cross_transformer.py'),Path(__file__).with_name('diagnose_cross_transformer.py'),Path(base.__file__)]
    meta['code_sha256']={s.name:base.sha256(s) for s in sources}
    for s in sources: (out/s.name).write_bytes(s.read_bytes())
    (out/'git.diff').write_bytes(subprocess.check_output(['git','diff','HEAD']))
    (out/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    if args.device=='cuda': (out/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    save(); print(out,flush=True)
    for dataset in args.datasets:
        for shot in args.shots:
            started=time.monotonic()
            if args.device=='cuda': torch.cuda.reset_peak_memory_stats()
            ip=base.ROOT/'datasets'/dataset/'novel.json'; mp=ip.with_name(f'episodes_{shot}shot_seed0.json')
            index,manifest=base.load_manifest(ip,mp); ep=manifest['episodes'][0]
            audit=json.loads(ip.with_name('audit.json').read_text())
            if not audit.get('image_decode_verified') or audit['index_sha256']!=base.sha256(ip): raise ValueError('Data audit mismatch')
            phrases=base.EUROSAT_PROMPTS if dataset=='EuroSAT' else base.ISIC_PROMPTS if dataset=='ISIC' else index['label_names']
            params=base.baseline_options(shot); params.total_epoch=args.steps
            if args.smoke: params.r=2
            base.set_seed(0)
            backbone=CLIP(32,224,12,64,16,77,49408,64,1,12) if args.smoke else build_model(copy.deepcopy(state))
            apply_lora(params,backbone)
            model=CustomCLIP(params,[phrases[c] for c in ep['class_ids']],backbone,params)
            if args.device=='cpu': model.float(); model.dtype=model.text_encoder.dtype=torch.float32
            model.to(args.device)
            support=base.read_images(index,ep,transform,'support').to(args.device)
            probe_ep=dict(ep,query=[row[:1] for row in ep['query']])
            query=base.read_images(index,probe_ep,transform,'query').to(args.device)
            # Only support image IDs are passed to augmentation/feature-bank creation.
            base.set_seed(300000000)
            views=torch.stack([base.read_images(index,ep,augment,'support') for _ in range(args.support_views)]).to(args.device)
            selected=[i for row in ep['support'] for i in row]+[row[0] for row in ep['query']]
            record={'dataset':base.DATASETS[dataset],'shot':shot,'episode_id':0,'assignments':ep,'probe_assignments':probe_ep,
                    'manifest_sha256':base.sha256(mp),'index_sha256':base.sha256(ip),'audit':audit,
                    'selected_image_sha256':{index['image_names'][i]:base.sha256(index['image_names'][i]) for i in selected},
                    'class_phrases':[phrases[c] for c in ep['class_ids']],
                    'baseline_options':{k:v for k,v in vars(params).items() if k!='aux_container'}}
            for stage in ['initial','adapted']:
                if stage=='adapted':
                    record['baseline_training']=base.train_support(model,params,support,torch.arange(5,device=args.device).repeat_interleave(shot),'joint',args.steps,100000000)
                reference=base.predict(model,params,query,args.batch_size)
                sf=spatial_features(model,params,support,args.batch_size)
                qf=spatial_features(model,params,query,args.batch_size)
                ff=spatial_features(model,params,support.flip(-1),args.batch_size)
                bank=spatial_features(model,params,views.flatten(0,1),args.batch_size).reshape(args.support_views,len(support),sf.shape[1],sf.shape[2])
                assert not bank.requires_grad
                base.set_seed(700000000)
                head=CrossTransformer(sf.shape[-1],128,128).to(args.device)
                labels=torch.arange(5,device=args.device).repeat_interleave(shot)
                # Trainer receives NO model, target query feature, or target query label.
                # Serialize the untrained head for a frozen before/after control.
                torch.save(head.state_dict(),out/f'{dataset}_{shot}shot_{stage}_head_initial.pt')
                with torch.no_grad(): untrained=head(sf,qf,labels)['scores'].cpu().tolist()
                training=train_head(head,bank,shot,args.head_steps,700000001)
                torch.save(head.state_dict(),out/f'{dataset}_{shot}shot_{stage}_head_trained.pt')
                r=measure(head,sf,qf,ff,labels,support,query,out,f'{dataset}_{shot}shot_{stage}')
                r['scores']['ctx_untrained']=untrained; r['scores']['imported_readout']=reference.tolist()
                r['head_training']=training
                # Ensure support-only head training has not mutated the baseline.
                torch.testing.assert_close(base.predict(model,params,query,args.batch_size),reference,rtol=0,atol=0)
                r['baseline_unchanged_check']='passed'
                target=torch.arange(5)  # Evaluation only, after final head weights are fixed.
                r['evaluation']={k:base.metrics(torch.tensor(v),target) for k,v in r['scores'].items()}
                r['predictions']={k:torch.tensor(v).argmax(-1).tolist() for k,v in r['scores'].items()}
                record[stage]=r
                print(json.dumps({'dataset':base.DATASETS[dataset],'shot':shot,'stage':stage,
                                 'head_support_probe_loss_before':training['fixed_support_probe_loss_before'],
                                 'head_support_probe_loss_after':training['fixed_support_probe_loss_after'],
                                 'elapsed_seconds':time.monotonic()-started}),flush=True)
                del head,bank,sf,qf,ff
            record['elapsed_seconds']=time.monotonic()-started
            record['peak_gpu_memory_bytes']=torch.cuda.max_memory_allocated() if args.device=='cuda' else None
            (out/f'{dataset}_{shot}shot_episode0.json').write_text(json.dumps(record,indent=2)+'\n')
            meta['conditions'].append({k:record[k] for k in ['dataset','shot','episode_id','elapsed_seconds','peak_gpu_memory_bytes']}); save()
            del model,backbone,support,query,views,params
            if args.device=='cuda': torch.cuda.empty_cache()
    meta['status']='completed'; save(); print('completed',flush=True)


if __name__=='__main__': main()
