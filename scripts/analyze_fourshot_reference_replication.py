"""Finite independent-reference coupling families in the exact original4shot states."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import reference_rule_variation as math

ROOT=Path(__file__).resolve().parents[1]
POOLS=['B','C']
CONTROLS=['held_primary','seen_matched','full_native','fold_native_ensemble','train20_ridge_ensemble']
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
write=lambda p,v:p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')


def stats(probs):
    n=probs.shape[1];labels=np.arange(n)//15;y=np.eye(5)[labels];avg=probs.mean(0)
    ind=((probs-y)**2).sum(-1).mean(0);mean=((avg-y)**2).sum(-1)
    dispersion=((probs-avg)**2).sum(-1).mean(0)
    np.testing.assert_allclose(ind,mean+dispersion,atol=1e-12,rtol=0)
    counts=(probs.argmax(-1)==labels).sum(1)
    return {'n':n,'member_correct_counts':counts.tolist(),'mean_correct':int((avg.argmax(-1)==labels).sum()),
            'member_mean_accuracy_pct':float(counts.mean()*100/n),'mean_accuracy_pct':float((avg.argmax(-1)==labels).mean()*100),
            'Brier_member_mean':float(ind.mean()),'Brier_mean':float(mean.mean()),'dispersion':float(dispersion.mean()),
            'identity_max_error':float(abs(ind-mean-dispersion).max())}


def sum_stats(rows):
    n=sum(r['n'] for r in rows);count=np.asarray([r['member_correct_counts'] for r in rows]).sum(0)
    out={'n':n,'member_correct_counts':count.tolist(),'mean_correct':sum(r['mean_correct'] for r in rows),
         'member_mean_accuracy_pct':float(count.mean()*100/n),
         'mean_accuracy_pct':sum(r['mean_correct'] for r in rows)*100/n,
         'identity_max_error':max(r['identity_max_error'] for r in rows)}
    for k in ['Brier_member_mean','Brier_mean','dispersion']:out[k]=sum(r[k]*r['n'] for r in rows)/n
    return out


def summarize(episodes):
    n=sum(e['n'] for e in episodes);pools={}
    controls={k:sum(e['original_correct_counts'][k] for e in episodes) for k in CONTROLS}
    for g in POOLS:
        cyclic=sum_stats([e['pools'][g]['cyclic'] for e in episodes])
        within=[sum_stats([e['pools'][g]['within_encoder'][k] for e in episodes]) for k in range(5)]
        contrasts={k:{'difference_correct':cyclic['mean_correct']-controls[k],
                       'difference_pp':(cyclic['mean_correct']-controls[k])*100/n,
                       'rescued':sum(e['pools'][g]['mean_minus_controls'][k]['rescued'] for e in episodes),
                       'broken':sum(e['pools'][g]['mean_minus_controls'][k]['broken'] for e in episodes)} for k in CONTROLS}
        pools[g]={'cyclic':cyclic,'within_encoder':within,'mean_minus_controls':contrasts,
                  'coupling_averaging_gain_pp':cyclic['mean_accuracy_pct']-cyclic['member_mean_accuracy_pct'],
                  'mean_within_encoder_member_accuracy_pct':float(np.mean([s['member_mean_accuracy_pct'] for s in within])),
                  'mean_within_encoder_probability_mean_accuracy_pct':float(np.mean([s['mean_accuracy_pct'] for s in within])),
                  'mean_within_encoder_dispersion':float(np.mean([s['dispersion'] for s in within])),
                  'frozen_cyclic_max_error':max(e['pools'][g]['frozen_cyclic_max_error'] for e in episodes)}
    return {'n':n,'original_correct_counts':controls,'original_accuracy_pct':{k:v*100/n for k,v in controls.items()},
            'pools':pools,'mean_individual_BC_pool_accuracy_pct':float(np.mean([pools[g]['cyclic']['mean_accuracy_pct'] for g in POOLS]))}


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args();run=args.run.resolve()
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];math.cap(cfg['budget']['CPU_analysis_seconds'])
    assert m['stages']['full']['status']=='completed' and 'analysis' not in m['stages']
    for path,h in m['parent_hashes'].items():assert sha(Path(path))==h,path
    for path,h in m['artifacts'].items():assert sha(run/path)==h,path
    sources=[Path(__file__),ROOT/'scripts/reference_rule_variation.py']
    for source in sources:shutil.copy2(source,run/source.name)
    stage={'status':'running','command':sys.argv,'source_sha256':{str(s.relative_to(ROOT)):sha(s) for s in sources}}
    m['stages']['analysis']=stage;write(run/'metadata.json',m)
    outputs={(r['task_id'],r['fold']):r for s in ['smoke','full'] for r in m['stages'][s]['outputs']};assert len(outputs)==40
    episodes,records=[],[]
    for task in read(run/'tasks.json'):
        with np.load(task['source_output'],allow_pickle=False) as f:frozen=math.unit(f['frozen_F'])
        sigma=float(np.sqrt(np.sum((frozen[:25]-frozen[:25].mean(0))**2)/25))
        assert abs(sigma-task['paired_readout']['sigma_initial_A25'])<1e-12
        with np.load(task['initial_BC_record']['path'],allow_pickle=False) as f:frozen_bc=f['initial_F'][:50].copy()
        fixed_frozen=math.unit(np.vstack([frozen_bc,frozen[25:]]))
        cells=[]
        for row in task['fold_rows']:
            rec=outputs[task['task_id'],row['fold']];assert sha(run/rec['path'])==rec['sha256']
            with np.load(run/rec['path'],allow_pickle=False) as f:bc=f['BC_F'].copy()
            with np.load(row['source_feature_record']['path'],allow_pickle=False) as f:query=f['query_F'].copy()
            x=math.unit(np.vstack([bc,query]))
            cells.append([[math.ridge(x,[g*25+c*5+l for c in range(5)],sigma)[50:] for l in range(5)] for g in range(2)])
        cells=np.asarray(cells).transpose(1,0,2,3,4);cp=math.softmax(cells)
        cyclic=np.array([[cp[g,np.arange(5),(np.arange(5)+d)%5].mean(0) for d in range(5)] for g in range(2)])
        means=cyclic.mean(1);np.testing.assert_allclose(means,cp.mean((1,2)),atol=1e-12,rtol=0)
        frozen_cyclic=[]
        for g in range(2):
            scores=np.array([math.ridge(fixed_frozen,[g*25+c*5+l for c in range(5)],sigma)[50:] for l in range(5)])
            fp=math.softmax(scores);pseudo=np.broadcast_to(fp[None],(5,5,75,5))
            arr=np.array([pseudo[np.arange(5),(np.arange(5)+d)%5].mean(0) for d in range(5)])
            np.testing.assert_allclose(arr,np.broadcast_to(arr[0],arr.shape),atol=1e-12,rtol=0)
            np.testing.assert_array_equal(arr.argmax(-1),np.broadcast_to(arr[0].argmax(-1),(5,75)))
            frozen_cyclic.append(arr)
        with np.load(task['paired_readout']['path'],allow_pickle=False) as f:original={k:f[k].copy() for k in CONTROLS}
        labels=np.arange(75)//15;original_pred={k:v.argmax(-1) for k,v in original.items()}
        ep={'task_id':task['task_id'],'dataset':task['dataset'],'episode_id':task['episode_id'],'n':75,
            'sigma_initial_A25':sigma,'original_correct_counts':{k:int((v==labels).sum()) for k,v in original_pred.items()},'pools':{}}
        for gi,g in enumerate(POOLS):
            pred=means[gi].argmax(-1);mc=pred==labels
            ep['pools'][g]={'cyclic':stats(cyclic[gi]),'within_encoder':[stats(cp[gi,k]) for k in range(5)],
                            'frozen_cyclic_max_error':float(abs(frozen_cyclic[gi]-frozen_cyclic[gi][0]).max()),
                            'mean_minus_controls':{k:{'rescued':int((mc&~(v==labels)).sum()),'broken':int((~mc&(v==labels)).sum())} for k,v in original_pred.items()}}
        path=run/'readouts'/(task['task_id']+'.npz');path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path,BC_cells=cells,BC_cyclic_probabilities=cyclic,BC_mean_probabilities=means,
                            frozen_cyclic_probabilities=np.array(frozen_cyclic),**{'original_'+k:v for k,v in original.items()})
        ep.update(path=str(path.relative_to(run)),sha256=sha(path));episodes.append(ep)
        for qi in range(75):
            records.append({'task_id':task['task_id'],'dataset':task['dataset'],'query_position':qi,
                            'image_key':task['image_keys'][25+qi],'label':qi//15,
                            'original_predictions':{k:int(v[qi]) for k,v in original_pred.items()},
                            'pool_predictions':{g:{'cyclic':cyclic[gi,:,qi].argmax(-1).tolist(),
                                                   'mean':int(means[gi,qi].argmax()),
                                                   'cells':cp[gi,:,:,qi].argmax(-1).tolist()} for gi,g in enumerate(POOLS)}})
    result={'status':'completed_pending_independent_audit','run':str(run.relative_to(ROOT)),
            'episodes':episodes,'summary':summarize(episodes),
            'by_dataset':{d:summarize([e for e in episodes if e['dataset']==d]) for d in cfg['datasets']},
            'query_assignments':len(records),'unique_query_image_keys':len({r['image_key'] for r in records}),
            'GPU_seconds':sum(m['stages'][s]['seconds'] for s in ['smoke','full']),
            'supervision_scope':cfg['supervision_scope'],'data_role':cfg['data_role']}
    assert len(records)==600
    write(run/'results.json',result);(run/'per_query.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    stage.update(status='completed',CPU_seconds=time.monotonic()-start);m['status']='analyzed_pending_independent_audit';write(run/'metadata.json',m)
    print(json.dumps({'status':m['status'],'CPU_seconds':stage['CPU_seconds'],
                      'by_dataset':{d:{g:{'cyclic_accuracies':[c*100/v['n'] for c in v['pools'][g]['cyclic']['member_correct_counts']],
                                         'mean_accuracy':v['pools'][g]['cyclic']['mean_accuracy_pct'],
                                         'coupling_gain_pp':v['pools'][g]['coupling_averaging_gain_pp'],
                                         'coupling_dispersion':v['pools'][g]['cyclic']['dispersion'],
                                         'within_encoder_dispersion':v['pools'][g]['mean_within_encoder_dispersion']} for g in POOLS} for d,v in result['by_dataset'].items()}},ensure_ascii=False))


if __name__=='__main__':main()
