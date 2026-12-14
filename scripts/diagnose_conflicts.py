"""Bounded replay of 5-shot support descriptors and label-free conflict probes."""
import argparse
import copy
import gc
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
import torch
import torch.nn.functional as F
import compare_adaptation as base
from diagnose_relations import extract
from relation_features import fit_support_pca, project, edges, descriptors, prototype_scores, standardize_scores
from conflict_metrics import pair_diagnostics, auc

REFERENCE = base.ROOT/'experiments/runs/20261006T063715_557564Z_relations'


def conflict_rows(scores, support_desc=None, query_desc=None):
    native, fused = scores['B0_baseline'], scores['fused_B3_organization']
    a, b = native.argmax(-1), fused.argmax(-1)
    ids = torch.where(a!=b)[0]
    rows = [{'query_index': int(i), 'old_class': int(a[i]), 'new_class': int(b[i])} for i in ids]
    normalized = standardize_scores(native)
    score_metrics = {
        'score_negative_native_margin': -(normalized[ids,a[ids]]-normalized[ids,b[ids]]),
        'score_fused_winning_margin': fused[ids,b[ids]]-fused[ids,a[ids]],
        'score_B3_pair_margin': scores['B3_organization'][ids,b[ids]]-scores['B3_organization'][ids,a[ids]],
    }
    for name,v in score_metrics.items():
        for row,value in zip(rows,v.tolist()): row[name]=value
    if support_desc is not None:
        label=torch.arange(5).repeat_interleave(5)
        representations = {'attribute': ('B1_attribute',0), 'covariance_only': ('B2_covariance',64),
                           'organization_only': ('B3_organization',64),
                           'shuffled_only': ('B4_shuffled',64), 'random_graph_only': ('B5_random_graph',64)}
        for name,(key,start) in representations.items():
            metrics=pair_diagnostics(support_desc[key][:,start:],query_desc[key][ids,start:],label,a[ids],b[ids])
            for metric,values in metrics.items():
                for row,value in zip(rows,values): row[name+'_'+metric]=value
    # Labels enter only after all probes are fixed and computed.
    targets=torch.arange(5).repeat_interleave(len(native)//5)
    for row in rows:
        t=int(targets[row['query_index']]);row['target']=t
        row['outcome']='corrected' if row['new_class']==t else 'harmed' if row['old_class']==t else 'both_wrong'
    return rows


def summary(records):
    conditions=[]
    for dataset in base.DATASETS.values():
        for shot in [1,5]:
            selected=[r for r in records if r['dataset']==dataset and r['shot']==shot]
            if not selected: continue
            rows=[q for r in selected for q in r['conflicts']]
            metrics={}
            names=sorted({key for q in rows for key in q if key.startswith(('score_', 'attribute_', 'covariance_', 'organization_', 'shuffled_', 'random_'))})
            for name in names:
                positive=[q[name] for q in rows if q['outcome']=='corrected']
                negative=[q[name] for q in rows if q['outcome']=='harmed']
                within=[]
                for r in selected:
                    value=auc([q[name] for q in r['conflicts'] if q['outcome']=='corrected'],[q[name] for q in r['conflicts'] if q['outcome']=='harmed'])
                    if value is not None: within.append(value)
                metrics[name]={'corrected_mean':sum(positive)/len(positive) if positive else None,
                               'harmed_mean':sum(negative)/len(negative) if negative else None,
                               'pooled_descriptive_auc':auc(positive,negative),
                               'within_episode_auc':base.mean_ci(within) if within else None}
            conditions.append({'dataset':dataset,'shot':shot,'episodes':len(selected),
                               'outcomes':{k:sum(q['outcome']==k for q in rows) for k in ['corrected','harmed','both_wrong']},
                               'metrics':metrics})
    return {'conditions':conditions,'auc_direction':'larger favors correction; chance=.5; no thresholds fitted',
            'ci':'within-episode AUC descriptive normal halfwidth; only episodes containing both outcomes, report selection count',
            'LOO_scope':'descriptor prototypes only; backbone and PCA used all support images; optimistic conditional consistency',
            'classifier_changed':False, 'query_label_tuning':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score-only',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    original=json.loads((REFERENCE/'metadata.json').read_text())
    assert original['status']=='completed' and len(original['completed'])==80
    if args.score_only:
        records=[]
        for item in original['completed']:
            old=json.loads((REFERENCE/item['file']).read_text())
            scores={k:torch.tensor(v['scores']) for k,v in old['adapted']['evaluation'].items()}
            records.append({k:old[k] for k in ['dataset','shot','episode_id']} | {'conflicts':conflict_rows(scores)})
        output=base.ROOT/'experiments/results/conflict_score_diagnostic_20261006.json'
        output.write_text(json.dumps(summary(records),indent=2)+'\n')
        print(output);return
    torch.cuda.set_per_process_memory_fraction(6*1024**3/torch.cuda.get_device_properties(0).total_memory)
    from clip.model import build_model
    from coop_lora_trainer import CustomCLIP
    from data.datamgr import TransformLoader
    from loralib.utils import apply_lora
    weights=base.ROOT/'experiments/weights/ViT-B-16.pt'
    assert base.sha256(weights)==base.OFFICIAL_SHA256
    state=torch.jit.load(str(weights),map_location='cpu').state_dict()
    out=base.ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_conflicts')
    out.mkdir();started=time.monotonic();records=[]
    config_path=base.ROOT/'experiments/configs/conflict_diagnostic_pilot.json'
    metadata={'status':'running','smoke_only':args.smoke,'settings':json.loads(config_path.read_text()),
              'command':sys.argv,'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
              'reference_metadata_sha256':base.sha256(REFERENCE/'metadata.json'),
              'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              'git_status':subprocess.check_output(['git','status','--porcelain'],text=True),
              'torch':torch.__version__,'python':sys.version,'cuda_build':torch.version.cuda,
              'gpu':torch.cuda.get_device_name(),'weights_sha256':base.sha256(weights),'completed':[],'failures':[]}
    for name,digest in original['imported_python_sha256'].items():
        if base.sha256(base.ROOT/name)!=digest: raise ValueError('Imported baseline changed: '+name)
    metadata['imported_python_sha256']=original['imported_python_sha256']
    for name in ['diagnose_conflicts.py','conflict_metrics.py','diagnose_relations.py','relation_features.py','compare_adaptation.py']:
        src=Path(__file__).with_name(name);(out/name).write_bytes(src.read_bytes())
    (out/config_path.name).write_bytes(config_path.read_bytes())
    (out/'git.diff').write_bytes(subprocess.check_output(['git','diff','HEAD']))
    (out/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    (out/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    def save():
        metadata['elapsed_seconds']=time.monotonic()-started
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        (out/'summary.json').write_text(json.dumps(summary(records),indent=2)+'\n')
    signal.signal(signal.SIGTERM,lambda s,f: (_ for _ in ()).throw(KeyboardInterrupt('Time limit or SIGTERM')))
    print(out,flush=True);save()
    try:
        chosen=[r for r in original['completed'] if r['shot']==5]
        if args.smoke: chosen=chosen[:1]
        transform=TransformLoader(224).get_composed_transform(aug=False)
        for item in chosen:
            if time.monotonic()-started>=3600: raise TimeoutError('60 minute budget reached')
            epstart=time.monotonic();torch.cuda.reset_peak_memory_stats()
            old=json.loads((REFERENCE/item['file']).read_text())
            alias=next(k for k,v in base.DATASETS.items() if v==old['dataset'])
            ip=base.ROOT/'datasets'/alias/'novel.json';mp=ip.with_name('episodes_5shot_seed0.json')
            index,manifest=base.load_manifest(ip,mp)
            if base.sha256(ip)!=old['index_sha256'] or base.sha256(mp)!=old['manifest_sha256']: raise ValueError('Data protocol changed')
            if any(base.sha256(path)!=digest for path,digest in old['selected_image_sha256'].items()): raise ValueError('Image changed')
            ep=manifest['episodes'][old['episode_id']]
            if ep!=old['assignments']: raise ValueError('Assignments changed')
            params=base.baseline_options(5);params.total_epoch=2 if args.smoke else 100
            base.set_seed(old['initialization_seed'])
            backbone=build_model(copy.deepcopy(state));apply_lora(params,backbone)
            model=CustomCLIP(params,old['class_phrases'],backbone,params).cuda()
            support=base.read_images(index,ep,transform,'support').cuda()
            query=base.read_images(index,ep,transform,'query').cuda()
            label=torch.arange(5,device='cuda').repeat_interleave(5)
            model.eval()  # Match the initial-stage merge/unmerge lifecycle.
            training=base.train_support(model,params,support,label,'joint',params.total_epoch,old['adaptation_seed'])
            _,sf=extract(model,params,support,8);native,qf=extract(model,params,query,8)
            torch.testing.assert_close(native,base.predict(model,params,query,8),rtol=0,atol=0)
            fit=fit_support_pca(sf);sz,qz=project(sf,fit),project(qf,fit);graph=edges(sf.shape[1]);seed=200000000+old['episode_id']
            sd=descriptors(sz,graph,seed);qd=descriptors(qz,graph,seed+1)
            scores={'B0_baseline':native}
            for name in sd:
                raw=prototype_scores(sd[name],qd[name],label).cpu()
                scores[name]=raw;scores['fused_'+name]=standardize_scores(native)+standardize_scores(raw)
            drift={}
            for name,values in scores.items():
                expected=torch.tensor(old['adapted']['evaluation'][name]['scores'])
                drift[name]={'max_abs':float((values-expected).abs().max()),
                             'prediction_disagreements':int((values.argmax(-1)!=expected.argmax(-1)).sum())}
                if not args.smoke:
                    torch.testing.assert_close(values,expected,rtol=1e-5,atol=1e-5)
                    if drift[name]['prediction_disagreements']: raise ValueError('Replay prediction mismatch: '+name)
            cpu_sd={k:v.cpu() for k,v in sd.items()};cpu_qd={k:v.cpu() for k,v in qd.items()}
            record={k:old[k] for k in ['dataset','shot','episode_id','assignments','manifest_sha256','index_sha256','selected_image_sha256','audit','class_phrases','initialization_seed','adaptation_seed','baseline_options']}
            record.update(training=training,replay_drift=drift,reference_record_sha256=base.sha256(REFERENCE/item['file']),
                          conflicts=conflict_rows(scores,cpu_sd,cpu_qd),elapsed_seconds=time.monotonic()-epstart,
                          peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
                          reference_baseline_accuracy_pct=old['adapted']['evaluation']['B0_baseline']['accuracy_pct'],
                          reference_fused_accuracy_pct=old['adapted']['evaluation']['fused_B3_organization']['accuracy_pct'])
            record['baseline_options']={k:v for k,v in vars(params).items() if k!='aux_container'}
            filename=alias+'_5shot_episode'+str(old['episode_id'])+'.json'
            (out/filename).write_text(json.dumps(record,indent=2)+'\n')
            torch.save({'support':cpu_sd,'query':cpu_qd,'support_labels':label.cpu(),'fit':fit},out/filename.replace('.json','_descriptors.pt'))
            records.append(record);metadata['completed'].append({'file':filename,'dataset':old['dataset'],'episode_id':old['episode_id'],'peak_gpu_memory_bytes':record['peak_gpu_memory_bytes']});save()
            print('completed '+str(len(records)),flush=True)
            del model,backbone,support,query,sf,qf,sz,qz,sd,qd,scores,params
            gc.collect();torch.cuda.empty_cache()
        metadata['status']='completed';save()
        if not args.smoke:
            result=summary(records);result.update(status=metadata['status'],run=str(out.relative_to(base.ROOT)),settings=metadata['settings'],
                elapsed_seconds=metadata['elapsed_seconds'],peak_gpu_memory_gib=max(r['peak_gpu_memory_bytes'] for r in records)/1024**3,
                git_commit=metadata['git_commit'],completed_episodes=len(records))
            (base.ROOT/'experiments/results/conflict_support_diagnostic_20261006.json').write_text(json.dumps(result,indent=2)+'\n')
        print('completed',flush=True)
    except BaseException as exc:
        metadata['status']='incomplete' if isinstance(exc,(KeyboardInterrupt,TimeoutError)) else 'failed'
        metadata['failures'].append({'type':type(exc).__name__,'message':str(exc)});save();raise


if __name__=='__main__': main()
