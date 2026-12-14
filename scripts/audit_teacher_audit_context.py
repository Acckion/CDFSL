"""Independent scalar replays of matched audit regions and fixed finite-pool draws."""
import argparse
from pathlib import Path
import itertools
import os
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer

PAIRS=list(itertools.combinations(range(5),2))


def select_scalar(actions,y,regions,ids):
    global_counts=[sum(actions[i,a]==y[i] for i in ids) for a in range(7)]
    gt=[];native=[]
    for g,(aa,bb) in enumerate(PAIRS):
        gt.append(int(np.argmax([sum(actions[i,a]==y[i] for i in ids if y[i] in [aa,bb]) for a in range(7)])))
        native.append(int(np.argmax([sum(actions[i,a]==y[i] for i in ids if regions[i]==g) for a in range(7)])))
    return int(np.argmax(global_counts)),np.array(gt),np.array(native)


def main(run):
    start=time.monotonic();registration=read(run/'registration.json');cfg=registration['config'];timer(cfg['budget']['CPU_audit_seconds'])
    for kind in ['source_hashes','input_hashes']:
        for p,h in registration[kind].items():assert sha(Path(p))==h,p
    marker=read(run/'predictions_frozen_before_new_outcomes.json');assert marker['predictions_sha256']==sha(run/'predictions.npz')
    assert marker['tasks_sha256']==sha(run/'tasks.json')
    z=np.load(run/'predictions.npz');cv=np.load(run/'curve_values.npz');summary=read(run/'summary.json');rows={r['task_id']:r for r in summary['episodes']}
    source=ROOT/cfg['input_run'];old=np.load(source/'scores.npz');fixed_predictions=0;scalar_tables=0
    for ti,t in enumerate(read(run/'tasks.json')):
        tid=t['task_id'];actions=z[tid+'__actions'];regions=z[tid+'__regions']
        np.testing.assert_array_equal(actions,old[tid+'__actions']);np.testing.assert_array_equal(regions,old[tid+'__pair_ids'])
        native=np.argsort(-old[tid+'__native_logits'],axis=1,kind='stable')[:,:2]
        expected_region=np.array([PAIRS.index(tuple(sorted(pair))) for pair in native]);np.testing.assert_array_equal(regions,expected_region)
        for di,direction in enumerate(['B_to_C','C_to_B']):
            train=np.arange(25*di,25*di+25);yy=np.tile(np.repeat(np.arange(5),5),2)
            cg,ct,cn=select_scalar(actions[:50],yy,regions[:50],train);scalar_tables+=1
            assert cg==t['choices'][direction]['global'];np.testing.assert_array_equal(ct,t['choices'][direction]['true_pair']);np.testing.assert_array_equal(cn,t['choices'][direction]['native_pair'])
            for name,ids in [('heldout',np.arange(25,50) if di==0 else np.arange(25)),('query',np.arange(50,125))]:
                expected=np.array([[actions[i,cg],actions[i,ct[regions[i]]],actions[i,cn[regions[i]]]] for i in ids])
                np.testing.assert_array_equal(expected,z[tid+'__'+direction+'__'+name+'__policies']);fixed_predictions+=expected.size
                y=np.repeat(np.arange(5),len(ids)//5);row=rows[tid]['directions'][direction][name]
                for j,field in enumerate(['global_correct','true_pair_correct','native_pair_correct']):assert row[field]==int((expected[:,j]==y).sum())
                for g in range(10):assert row['audit_region_occupancy'][g]==sum(regions[i]==g for i in train)
        # Replay ALL2000 balanced orderings from the recorded RNG,then64 evenly spaced replicas/level by scalar loops.
        order=z[tid+'__partition_order'];rng=np.random.default_rng(np.random.SeedSequence([cfg['finite_pool_precision']['seed'],ti]))
        groups=np.array([np.r_[np.arange(5*c,5*c+5),np.arange(25+5*c,25+5*c+5)] for c in range(5)])
        idx=np.argsort(rng.random(order.shape),axis=2);expected=np.take_along_axis(np.broadcast_to(groups,order.shape),idx,axis=2)
        np.testing.assert_array_equal(expected,order)
        y=np.tile(np.repeat(np.arange(5),5),2)
        for k in cfg['finite_pool_precision']['audit_images_per_class']:
            values=cv[tid+'__k'+str(k)]
            for ri in np.linspace(0,len(order)-1,64,dtype=int):
                train=order[ri,:,:k].reshape(-1);test=order[ri,:,k:].reshape(-1);cg,ct,cn=select_scalar(actions[:50],y,regions[:50],train);scalar_tables+=1
                counts=[sum(actions[i,0]==y[i] for i in test),sum(actions[i,cg]==y[i] for i in test),sum(actions[i,ct[regions[i]]]==y[i] for i in test),sum(actions[i,cn[regions[i]]]==y[i] for i in test)]
                np.testing.assert_array_equal(counts,values[ri,:4])
                occupancy=[sum(regions[i]==g for i in train) for g in range(10)]
                informative=[sum(regions[i]==g and any((actions[i,a]==y[i])!=(actions[i,0]==y[i]) for a in range(7)) for i in train) for g in range(10)]
                assert values[ri,5]==sum(occupancy[regions[i]]==0 for i in test);assert values[ri,6]==sum(informative[regions[i]]==0 for i in test)
    old_summary=read(source/'summary.json')
    for name in ['heldout','query']:
        a=summary['aggregate']['target_all'][name];b=old_summary['aggregate']['target_all'][name]
        assert a['true_pair_correct']==b['pair_correct'] and a['pooled_correct']==b['pooled_correct'] and a['global_correct']==b['global_correct']
    assert not summary['query_labels_for_fitting'] and summary['GPU_seconds']==0 and not summary['goal_complete']
    write(run/'audit.json',dict(status='passed',tasks=8,all_action_and_region_inputs_exact=True,
          fixed_policy_predictions_replayed=fixed_predictions,scalar_audit_table_replays=scalar_tables,
          balanced_partition_orders_replayed=8*2000,scalar_curve_replicas=8*4*64,
          full_curves_saved_but_scalar_sampled=True,original_pooled_global_truepair_results_exact=True,
          summary_sha256=sha(run/'summary.json'),registration_sha256=sha(run/'registration.json'),auditor_sha256=sha(Path(__file__)),
          command=[sys.executable,*sys.argv],CPU_seconds=time.monotonic()-start,GPU_seconds=0,new_neural_fits=0,new_readout_fits=0,new_visual_forwards=0))
    print({'status':'passed','fixed_predictions':fixed_predictions,'scalar_tables':scalar_tables})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';main(ROOT/a.run)
