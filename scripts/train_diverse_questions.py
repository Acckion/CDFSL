"""Three fixed, source-only anti-collapse ablations using verified cached features."""
import argparse
import atexit
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime,timezone
import itertools
import torch
import torch.nn.functional as F
import compare_adaptation as base
from comparison_questions import ComparisonQuestions,pair_loss
from diverse_questions import DiverseQuestions
from train_comparison_questions import sample,validate

SOURCE=base.ROOT/'experiments/runs/20261008T011553_610159Z_comparison_questions_source'


@torch.no_grad()
def diagnose(head,cache,episodes):
    rows=[]
    for e in episodes:
        support=cache['tokens'][e['support_cache_ids']].float().cuda().reshape(5,5,49,768)
        query=cache['tokens'][e['query_cache_ids']].float().cuda()
        for a,b in itertools.combinations(range(5),2):
            _,d=head.pair(support[a],support[b],query)
            questions=d['questions_a'];keys=head.key(torch.cat([support[a],support[b]]))
            if isinstance(head,DiverseQuestions):maps,_=head.attention(keys,questions)
            else:maps=(10*F.normalize(keys,dim=-1)@questions.T).transpose(1,2).softmax(-1)
            off=~torch.eye(len(questions),device='cuda',dtype=torch.bool)
            cosine=(questions@questions.T)[off].mean()
            z=F.normalize(maps,dim=-1);overlap=(z@z.transpose(1,2))[:,off].mean()
            answers=d['slot_probabilities'][...,0]-d['slot_probabilities'][...,1]
            peaks=maps.argmax(-1)
            distinct=sum(len(set(row)) for row in peaks.cpu().tolist())/(len(peaks)*len(questions))
            rows.append({'episode_id':e['episode_id'],'pair':[a,b],'vector_cosine':float(cosine),
                'attention_map_cosine':float(overlap),'answer_std_across_slots':float(answers.std(1,unbiased=False).mean()),
                'distinct_top1_fraction':distinct})
    return {'cases':len(rows),'means':{k:sum(r[k] for r in rows)/len(rows) for k in ['vector_cosine','attention_map_cosine','answer_std_across_slots','distinct_top1_fraction']},'cases_raw':rows}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-smoke',action='store_true');args=parser.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('GPU execution environment required')
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(3*1024**3/torch.cuda.get_device_properties(0).total_memory)
    sm=json.loads((SOURCE/'metadata.json').read_text());caches={}
    for split in ['train','validation']:
        path=SOURCE/(split+'_features.pt');assert base.sha256(path)==sm['cache_sha256'][split]
        caches[split]=torch.load(path,map_location='cpu',weights_only=True)
        ip=base.ROOT/'datasets/miniImageNet_source'/(split+'_dedup_v1.json')
        assert caches[split]['index_sha256']==base.sha256(ip)
    assert not set(caches['train']['class_names'])&set(caches['validation']['class_names'])
    source_validation=json.loads((SOURCE/'source_validation.json').read_text())
    steps=2 if args.real_smoke else 600;cases=source_validation[:1] if args.real_smoke else source_validation
    started=time.monotonic();out=base.ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_diverse_questions');out.mkdir()
    metadata={'status':'running','smoke_only':args.real_smoke,'command':sys.argv,'source_reference':str(SOURCE),
        'source_cache_sha256':sm['cache_sha256'],'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'git_status':subprocess.check_output(['git','status','--porcelain'],text=True),'python':sys.version,'torch':torch.__version__,
        'cuda_build':torch.version.cuda,'gpu':torch.cuda.get_device_name(),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
        'source_validation_only':True,'target_labels_or_features_used':False,'variants':[],'failures':[]}
    config_path=base.ROOT/'experiments/configs/diverse_questions_pilot.json'
    metadata['settings']=json.loads(config_path.read_text());(out/config_path.name).write_bytes(config_path.read_bytes())
    for name in ['train_diverse_questions.py','diverse_questions.py','comparison_questions.py','train_comparison_questions.py','compare_adaptation.py']:
        src=Path(__file__).with_name(name);(out/name).write_bytes(src.read_bytes())
    (out/'git.diff').write_bytes(subprocess.check_output(['git','diff','HEAD']))
    (out/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    (out/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    def save():
        metadata['elapsed_seconds']=time.monotonic()-started
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    def finalize():
        if metadata['status']=='running':metadata['status']='incomplete';save()
    atexit.register(finalize);signal.signal(signal.SIGTERM,lambda s,f:(_ for _ in ()).throw(KeyboardInterrupt('Time bound')))
    print(out,flush=True);save()
    try:
        old_payload=torch.load(SOURCE/'head_final.pt',map_location='cpu',weights_only=True)
        old=ComparisonQuestions(**old_payload['architecture']).cuda();old.load_state_dict(old_payload['state_dict']);old.eval()
        original=diagnose(old,caches['validation'],cases);del old
        (out/'original_diagnostic.json').write_text(json.dumps(original,indent=2)+'\n')
        original_train=json.loads((SOURCE/'training_episodes.json').read_text())
        for variant in ['residual','competitive','diverse']:
            base.set_seed(510);head=DiverseQuestions(variant=variant).cuda()
            optimizer=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=1e-4)
            generator=torch.Generator().manual_seed(710);training=[];labels=torch.arange(5,device='cuda').repeat_interleave(5)
            for step in range(steps):
                if time.monotonic()-started>2370:raise TimeoutError('40 minute source optimization bound')
                s,q,classes=sample(caches['train'],generator)
                assert s==original_train[step]['support_cache_ids'] and q==original_train[step]['query_cache_ids'] and classes==original_train[step]['classes']
                head.train();optimizer.zero_grad(set_to_none=True)
                scores,pairs,reg=head(caches['train']['tokens'][s].float().cuda(),caches['train']['tokens'][q].float().cuda(),labels,return_regularizer=True)
                task=F.cross_entropy(4*scores,labels)+pair_loss(pairs,labels);loss=task+reg
                assert torch.isfinite(loss)
                loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
                torch.nn.utils.clip_grad_norm_(head.parameters(),5.);optimizer.step()
                training.append({'step':step,'loss':float(loss),'task_loss':float(task),'regularizer':float(reg)})
            head.eval();validation=validate(head,caches['validation'],1 if args.real_smoke else 40)
            diagnostic=diagnose(head,caches['validation'],cases)
            record={'variant':variant,'steps':steps,'source_validation_accuracy':sum(r['head_accuracy'] for r in validation)/len(validation),
                    'source_validation_global_accuracy':sum(r['global_accuracy'] for r in validation)/len(validation),
                    'diagnostic':{k:v for k,v in diagnostic.items() if k!='cases_raw'},'first_last_task_loss':[training[0]['task_loss'],training[-1]['task_loss']]}
            directory=out/variant;directory.mkdir()
            torch.save({'state_dict':{n:v.cpu() for n,v in head.state_dict().items()},'architecture':{'width':768,'dim':128,'slots':12,'variant':variant},
                'model_class':'DiverseQuestions','training_steps':steps,'source_audit_sha256':sm['source_audit_sha256'],'smoke_only':args.real_smoke},directory/'head_final.pt')
            receipt={'status':'completed','smoke_only':args.real_smoke,'completed_steps':steps,'checkpoint_sha256':base.sha256(directory/'head_final.pt'),
                'source_audit_sha256':sm['source_audit_sha256'],'source_validation_head_mean':record['source_validation_accuracy'],
                'source_validation_global_mean':record['source_validation_global_accuracy'],'settings':metadata['settings'],'failures':[]}
            (directory/'metadata.json').write_text(json.dumps(receipt,indent=2)+'\n')
            for name,values in [('training.json',training),('validation.json',validation),('diagnostic.json',diagnostic)]:
                (directory/name).write_text(json.dumps(values,indent=2)+'\n')
            metadata['variants'].append(record);save();print(variant+' completed',flush=True)
        primary=metadata['variants'][-1]
        metadata['source_gate_passed']=not args.real_smoke and primary['source_validation_accuracy']>=sm['source_validation_head_mean'] and primary['diagnostic']['means']['attention_map_cosine']<=.8
        metadata['primary']='diverse; fixed in advance, not best-target selection'
        metadata['peak_gpu_memory_bytes']=torch.cuda.max_memory_allocated();metadata['status']='completed';save();print('completed',flush=True)
    except BaseException as exc:
        metadata['status']='incomplete' if isinstance(exc,(TimeoutError,KeyboardInterrupt)) else 'failed'
        metadata['failures'].append({'type':type(exc).__name__,'message':str(exc)});save();raise


if __name__=='__main__':main()
