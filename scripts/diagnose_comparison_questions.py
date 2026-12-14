"""Frozen source comparator transfer, with paired initial/joint target baselines."""
import argparse
import atexit
import copy
import gc
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime,timezone
import torch
import torch.nn.functional as F
import compare_adaptation as base
from comparison_questions import ComparisonQuestions
from diagnose_adapted_units import extract
from train_comparison_questions import reduce_tokens
from relation_features import standardize_scores

MODES=('shared','independent','prototype','no_reject')


@torch.no_grad()
def measure(head,model,params,support,query,verify):
    st,sf,_=extract(model,params,support,verify)
    qt,qf,native=extract(model,params,query,verify)
    st,qt=reduce_tokens(st).cuda(),reduce_tokens(qt).cuda()
    labels=torch.arange(5,device='cuda').repeat_interleave(5)
    globals_=qf@F.normalize(sf.reshape(5,5,-1).mean(1),dim=-1).T
    result={'native':native,'global_visual':globals_};pair_reports={}
    for mode in MODES:
        scores,pairs=head(st,qt,labels,mode)
        result[mode]=scores.cpu()
        result['fused_'+mode]=standardize_scores(native)+standardize_scores(scores.cpu())
        pair_reports[mode]={f'{a}_{b}':p.cpu().tolist() for (a,b),p in pairs.items()}
    result['fused_global_visual']=standardize_scores(native)+standardize_scores(globals_)
    checks={'native_forward_parity':'exact match' if verify else 'checked on first episode and smoke'}
    if verify:
        p,d=head.pair(st[:5],st[5:10],qt[:2]);swapped,e=head.pair(st[5:10],st[:5],qt[:2])
        torch.testing.assert_close(p[:,[1,0,2]],swapped,rtol=1e-4,atol=2e-5)
        changed,f=head.pair(st[:5].flip(0),st[5:10],qt[:1])
        torch.testing.assert_close(p[0],changed[0],rtol=1e-4,atol=2e-5)
        torch.testing.assert_close(d['questions_a'],f['questions_a'],rtol=1e-4,atol=2e-5)
        checks.update({'class_swap_parity':'passed','query_independence_and_support_order':'passed',
                       'max_class_swap_error':float((p[:,[1,0,2]]-swapped).abs().max())})
    return result,pair_reports,checks


def evaluate(scores,pairs,qpc):
    target=torch.arange(5).repeat_interleave(qpc)
    old=scores['native'].argmax(-1);result={}
    for name,s in scores.items():
        pred=s.argmax(-1)
        result[name]={'accuracy':float((pred==target).float().mean()*100),'predictions':pred.tolist(),
                      'scores':s.tolist(),'corrected_native':int(((old!=target)&(pred==target)).sum()),
                      'harmed_native':int(((old==target)&(pred!=target)).sum())}
    rejection={}
    for mode,rows in pairs.items():
        member_rejected=member_total=nonmember_rejected=nonmember_total=0
        for pair,p in rows.items():
            a,b=map(int,pair.split('_'));p=torch.tensor(p)
            member=(target==a)|(target==b);rejected=p.argmax(-1)==2
            member_rejected+=int((member&rejected).sum());member_total+=int(member.sum())
            nonmember_rejected+=int((~member&rejected).sum());nonmember_total+=int((~member).sum())
        rejection[mode]={'in_pair_rejected':member_rejected,'in_pair_total':member_total,
                          'out_of_pair_rejected':nonmember_rejected,'out_of_pair_total':nonmember_total}
    return result,rejection


def summarize(records):
    result={'conditions':[],'ci_definition':'1.96 * population episode std / sqrt(N); two episodes/domain exploratory only'}
    for dataset in base.DATASETS.values():
        rows=[r for r in records if r['dataset']==dataset]
        if not rows:continue
        for stage in ['initial','adapted']:
            methods={n:base.mean_ci([r[stage]['evaluation'][n]['accuracy'] for r in rows]) for n in rows[0][stage]['evaluation']}
            comparisons=[('shared',n) for n in ['global_visual','independent','prototype','no_reject']]
            comparisons+=[('fused_'+n,'native') for n in MODES]+[('fused_shared','fused_global_visual')]
            differences={a+'_minus_'+b:base.mean_ci([r[stage]['evaluation'][a]['accuracy']-r[stage]['evaluation'][b]['accuracy'] for r in rows]) for a,b in comparisons}
            result['conditions'].append({'dataset':dataset,'stage':stage,'episodes':len(rows),'methods':methods,
                                         'paired_differences_pp':differences})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--real-smoke',action='store_true')
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--episodes',type=int,default=2)
    p.add_argument('--datasets',nargs='+',choices=base.DATASETS,default=list(base.DATASETS))
    args=p.parse_args()
    if not 1<=args.episodes<=2 or not 1<=args.steps<=100:p.error('Pilot bounds exceeded')
    if args.real_smoke and (args.steps>2 or args.episodes!=1):p.error('Real smoke <=2 steps, one episode')
    if not torch.cuda.is_available():raise RuntimeError('GPU execution environment required')
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(6*1024**3/torch.cuda.get_device_properties(0).total_memory)
    payload=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if not args.real_smoke and (payload['smoke_only'] or payload['training_steps']!=600):raise ValueError('Requires final nonsmoke source checkpoint')
    source_meta=json.loads(args.checkpoint.with_name('metadata.json').read_text())
    if source_meta['status']!='completed' or source_meta['checkpoint_sha256']!=base.sha256(args.checkpoint):raise ValueError('Source provenance mismatch')
    head=ComparisonQuestions(**payload['architecture']).cuda();head.load_state_dict(payload['state_dict']);head.eval();head.requires_grad_(False)
    before={n:v.clone() for n,v in head.state_dict().items()}
    from clip.model import build_model
    from coop_lora_trainer import CustomCLIP
    from loralib.utils import apply_lora
    from data.datamgr import TransformLoader
    weights=base.ROOT/'experiments/weights/ViT-B-16.pt'
    if base.sha256(weights)!=base.OFFICIAL_SHA256:raise ValueError('CLIP hash mismatch')
    state=torch.jit.load(str(weights),map_location='cpu').state_dict()
    transform=TransformLoader(224).get_composed_transform(aug=False)
    started=time.monotonic();records=[]
    out=base.ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_comparison_questions_target');out.mkdir()
    metadata={'status':'running','smoke_only':args.real_smoke,'command':sys.argv,'settings':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        'source_checkpoint':str(args.checkpoint.resolve()),'source_checkpoint_sha256':base.sha256(args.checkpoint),
        'source_run':source_meta,'weights_sha256':base.sha256(weights),
        'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'git_status':subprocess.check_output(['git','status','--porcelain'],text=True),
        'python':sys.version,'torch':torch.__version__,'cuda_build':torch.version.cuda,
        'gpu':torch.cuda.get_device_name(),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
        'query_adaptation':False,'head_target_training':False,'completed':[],'failures':[]}
    config_path=base.ROOT/'experiments/configs/comparison_questions_pilot.json'
    metadata['declared_protocol']=json.loads(config_path.read_text())
    (out/config_path.name).write_bytes(config_path.read_bytes())
    def save():
        metadata['elapsed_seconds']=time.monotonic()-started
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        (out/'summary.json').write_text(json.dumps(summarize(records),indent=2)+'\n')
    def finalize():
        if metadata['status']=='running':metadata['status']='incomplete';save()
    atexit.register(finalize)
    signal.signal(signal.SIGTERM,lambda s,f:(_ for _ in ()).throw(KeyboardInterrupt('Time bound')))
    for name in ['diagnose_comparison_questions.py','comparison_questions.py','train_comparison_questions.py','diagnose_adapted_units.py','compare_adaptation.py','predictive_units.py','content_exchange.py','relation_features.py','diagnose_content_exchange.py']:
        src=Path(__file__).with_name(name);(out/name).write_bytes(src.read_bytes())
    metadata['imported_python_sha256']={str(s.relative_to(base.ROOT)):base.sha256(s) for s in (base.ROOT/'clip_baseline').rglob('*.py')}
    (out/'git.diff').write_bytes(subprocess.check_output(['git','diff','HEAD']))
    (out/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    (out/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    print(out,flush=True);save()
    try:
        for dataset in args.datasets:
            ip=base.ROOT/'datasets'/dataset/'novel.json';mp=ip.with_name('episodes_5shot_seed0.json')
            index,manifest=base.load_manifest(ip,mp);audit=json.loads(ip.with_name('audit.json').read_text())
            if not audit.get('image_decode_verified') or audit['index_sha256']!=base.sha256(ip):raise ValueError('Target data audit mismatch')
            phrases=base.EUROSAT_PROMPTS if dataset=='EuroSAT' else base.ISIC_PROMPTS if dataset=='ISIC' else index['label_names']
            for eid in range(args.episodes):
                if time.monotonic()-started>1770:raise TimeoutError('Target 30 minute bound')
                torch.cuda.reset_peak_memory_stats()
                ep=copy.deepcopy(manifest['episodes'][eid]);epstart=time.monotonic()
                if args.real_smoke:ep['query']=[r[:1] for r in ep['query']]
                support=base.read_images(index,ep,transform,'support').cuda();query=base.read_images(index,ep,transform,'query').cuda()
                base.set_seed(eid);params=base.baseline_options(5);params.total_epoch=args.steps
                backbone=build_model(copy.deepcopy(state));apply_lora(params,backbone)
                model=CustomCLIP(params,[phrases[c] for c in ep['class_ids']],backbone,params).cuda()
                record={'dataset':base.DATASETS[dataset],'episode_id':eid,'assignments':ep,
                    'index_sha256':base.sha256(ip),'manifest_sha256':base.sha256(mp),'audit':audit,
                    'initialization_seed':eid,'adaptation_seed':100000000+eid,
                    'class_phrases':[phrases[c] for c in ep['class_ids']],
                    'baseline_options':{k:v for k,v in vars(params).items() if k!='aux_container'}}
                for stage in ['initial','adapted']:
                    if stage=='adapted':record['training']=base.train_support(model,params,support,torch.arange(5,device='cuda').repeat_interleave(5),'joint',args.steps,100000000+eid)
                    scores,pairs,checks=measure(head,model,params,support,query,eid==0)
                    evaluations,rejections=evaluate(scores,pairs,len(ep['query'][0]))
                    record[stage]={'evaluation':evaluations,'pair_probabilities':pairs,'rejections':rejections,'checks':checks}
                for n,v in head.state_dict().items():torch.testing.assert_close(v,before[n],rtol=0,atol=0)
                ids=[i for split in ['support','query'] for row in ep[split] for i in row]
                record['selected_image_sha256']={index['image_names'][i]:base.sha256(index['image_names'][i]) for i in ids}
                record['elapsed_seconds']=time.monotonic()-epstart;record['peak_gpu_memory_bytes']=torch.cuda.max_memory_allocated()
                file=f'{dataset}_5shot_episode{eid}.json';(out/file).write_text(json.dumps(record,indent=2)+'\n')
                records.append(record);metadata['completed'].append({'dataset':record['dataset'],'episode_id':eid,'file':file});save()
                del model,backbone,params,support,query,scores;gc.collect();torch.cuda.empty_cache()
        metadata['frozen_head_state_check']='all tensors unchanged';metadata['status']='completed';save();print('completed',flush=True)
    except BaseException as exc:
        metadata['status']='incomplete' if isinstance(exc,(TimeoutError,KeyboardInterrupt)) else 'failed'
        metadata['failures'].append({'type':type(exc).__name__,'message':str(exc)});save();raise


if __name__=='__main__':main()
