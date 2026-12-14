"""Two fixed source class-group conditioning ablations with held-out-query tests."""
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
from grouped_questions import GroupedQuestions
from train_comparison_questions import sample,validate

SOURCE=base.ROOT/'experiments/runs/20261008T011553_610159Z_comparison_questions_source'


from train_diverse_questions import diagnose


@torch.no_grad()
def partition_test(head,cache,episodes):
    records=[]
    for episode in episodes:
        support=cache['tokens'][episode['support_cache_ids']].float().cuda().reshape(5,5,49,768)
        for a,b in itertools.combinations(range(5),2):
            ak,bk=head.key(support[a]),head.key(support[b])
            union=torch.cat([ak,bk]);mixed=union.reshape(2,5,49,128).transpose(0,1).flatten(0,1)
            if isinstance(head,GroupedQuestions):
                old=head.group_questions(ak,bk);new=head.group_questions(mixed[:5],mixed[5:])
            else:
                old=head.questions(union);new=head.questions(mixed)
            records.append({'episode_id':episode['episode_id'],'pair':[a,b],
                            'mean_l2':float((old-new).norm(dim=-1).mean()),
                            'max_absolute_change':float((old-new).abs().max())})
    return {'cases':len(records),'mean_l2':sum(r['mean_l2'] for r in records)/len(records),
            'max_absolute_change':max(r['max_absolute_change'] for r in records),'cases_raw':records}


@torch.no_grad()
def validate_mode(head,cache,count,mode):
    generator=torch.Generator().manual_seed(920);records=[]
    for eid in range(count):
        s,q,classes=sample(cache,generator)
        support=cache['tokens'][s].float().cuda();query=cache['tokens'][q].float().cuda()
        labels=torch.arange(5,device='cuda').repeat_interleave(5)
        scores,_=head(support,query,labels,mode)
        records.append({'episode_id':eid,'classes':classes,'support_cache_ids':s,'query_cache_ids':q,
                        'head_accuracy':100*int((scores.argmax(-1)==labels).sum())/len(labels)})
    return records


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
    started=time.monotonic();out=base.ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_grouped_questions');out.mkdir()
    metadata={'status':'running','smoke_only':args.real_smoke,'command':sys.argv,'source_reference':str(SOURCE),
        'source_cache_sha256':sm['cache_sha256'],'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'git_status':subprocess.check_output(['git','status','--porcelain'],text=True),'python':sys.version,'torch':torch.__version__,
        'cuda_build':torch.version.cuda,'gpu':torch.cuda.get_device_name(),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
        'source_validation_only':True,'target_labels_or_features_used':False,'variants':[],'failures':[]}
    config_path=base.ROOT/'experiments/configs/grouped_questions_pilot.json'
    metadata['settings']=json.loads(config_path.read_text());(out/config_path.name).write_bytes(config_path.read_bytes())
    (out/'source_reference_metadata.json').write_bytes((SOURCE/'metadata.json').read_bytes())
    metadata['source_reference_metadata_sha256']=base.sha256(SOURCE/'metadata.json')
    metadata['source_audit_sha256']=sm['source_audit_sha256']
    metadata['clip_weights_sha256']=sm['weights_sha256']
    for name in ['train_grouped_questions.py','grouped_questions.py','train_diverse_questions.py','diverse_questions.py','comparison_questions.py','train_comparison_questions.py','compare_adaptation.py']:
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
        original=diagnose(old,caches['validation'],cases)
        original_grouping=partition_test(old,caches['validation'],cases)
        (out/'original_grouping.json').write_text(json.dumps(original_grouping,indent=2)+'\n');del old
        (out/'original_diagnostic.json').write_text(json.dumps(original,indent=2)+'\n')
        original_train=json.loads((SOURCE/'training_episodes.json').read_text())
        (out/'training_episodes.json').write_text(json.dumps(original_train[:steps],indent=2)+'\n')
        for variant in ['union','grouped']:
            base.set_seed(510);head=GroupedQuestions(grouping=variant).cuda()
            optimizer=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=1e-4)
            generator=torch.Generator().manual_seed(710);training=[];labels=torch.arange(5,device='cuda').repeat_interleave(5)
            for step in range(steps):
                if time.monotonic()-started>1770:raise TimeoutError('30 minute source optimization bound')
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
            grouping=partition_test(head,caches['validation'],cases)
            mixed_validation=validate_mode(head,caches['validation'],1 if args.real_smoke else 40,'regrouped')
            record={'variant':variant,'steps':steps,'source_validation_accuracy':sum(r['head_accuracy'] for r in validation)/len(validation),
                    'source_validation_global_accuracy':sum(r['global_accuracy'] for r in validation)/len(validation),
                    'diagnostic':{k:v for k,v in diagnostic.items() if k!='cases_raw'},
                    'grouping_mean_l2':grouping['mean_l2'],'mixed_generation_accuracy':sum(r['head_accuracy'] for r in mixed_validation)/len(mixed_validation),'first_last_task_loss':[training[0]['task_loss'],training[-1]['task_loss']]}
            directory=out/variant;directory.mkdir()
            torch.save({'state_dict':{n:v.cpu() for n,v in head.state_dict().items()},'architecture':{'width':768,'dim':128,'slots':12,'grouping':variant},
                'model_class':'GroupedQuestions','training_steps':steps,'source_audit_sha256':sm['source_audit_sha256'],'smoke_only':args.real_smoke},directory/'head_final.pt')
            receipt={'status':'completed','smoke_only':args.real_smoke,'completed_steps':steps,'checkpoint_sha256':base.sha256(directory/'head_final.pt'),
                'source_audit_sha256':sm['source_audit_sha256'],'source_validation_head_mean':record['source_validation_accuracy'],
                'source_validation_global_mean':record['source_validation_global_accuracy'],'settings':metadata['settings'],'failures':[]}
            (directory/'metadata.json').write_text(json.dumps(receipt,indent=2)+'\n')
            for name,values in [('training.json',training),('validation.json',validation),('diagnostic.json',diagnostic),('grouping.json',grouping),('mixed_validation.json',mixed_validation)]:
                (directory/name).write_text(json.dumps(values,indent=2)+'\n')
            metadata['variants'].append(record);save();print(variant+' completed',flush=True)
        primary=metadata['variants'][-1]
        metadata['source_gate_passed']=not args.real_smoke and primary['source_validation_accuracy']>=sm['source_validation_head_mean'] and primary['source_validation_accuracy']>metadata['variants'][0]['source_validation_accuracy'] and primary['source_validation_accuracy']>primary['mixed_generation_accuracy'] and primary['grouping_mean_l2']>.001
        metadata['primary']='grouped; fixed in advance, not best-target selection'
        metadata['peak_gpu_memory_bytes']=torch.cuda.max_memory_allocated();metadata['status']='completed';save();print('completed',flush=True)
    except BaseException as exc:
        metadata['status']='incomplete' if isinstance(exc,(TimeoutError,KeyboardInterrupt)) else 'failed'
        metadata['failures'].append({'type':type(exc).__name__,'message':str(exc)});save();raise


if __name__=='__main__':main()
