"""Independently replay class assignments, scalar decisions and bootstrap frequencies."""
import argparse
from datetime import datetime,timezone
import os
import resource
from pathlib import Path
import signal
import time
import numpy as np
from source_ce_kl_objective_control import ROOT,read,create,sha,check,timer
from source_non_target_identity_control import X,P


def main(run):
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    reg=check(run,full=True);cfg=reg['config'];timer(cfg['budget']['CPU_audit_seconds']);a=read(run/'analysis.json')
    process,state=read(run/'process.json'),read(run/'state.json')
    assert process['status']=='completed' and process['CPU_analysis_exit_code']==0 and process['GPU_process_seconds']<=1800 and process['peak_observed_GPU_MiB']<=2816
    assert state['status']=='features_complete' and state['source_conditions_completed']==[P] and state['no_active_GPU_job'] and not state['failures']
    smoke=read(run/'gpu_smoke.json');assert smoke['status']=='passed' and smoke['original_crossed_two_updates_losses_gradients_deltas_bitexact']
    inv=read(run/'GPU_target_invariants.json');assert inv['status']=='passed' and inv['rows']==25600 and inv['FP32_probability_permutation_max_error']<=3e-7 and inv['FP32_entropy_max_error']<=1e-6
    r=read(run/f'source_{P}_record.json');assert r['successful_optimizer_steps_range']==[1024,1024] and r['frozen_parameters_exact'] and r['merged_feature_bitexact'] and len(r['trainable_names'])==72
    assert r['source_query_class_labels_used_for_control_permutation'] and not r['target_query_labels_used']
    np.testing.assert_allclose(np.array(r['label_losses'])+r['teacher_losses'],r['losses'],atol=5e-7,rtol=0)
    for name,h in r['output_hashes'].items():assert sha(run/name)==h
    assert sha(run/r['original_fitter_record'])==r['original_fitter_record_sha256']
    with np.load(run/'non_target_assignments.npz') as z:
        d,dp,idx=z['original_directions'],z['permuted_directions'],z['coordinate_indices'];y=np.arange(5).repeat(5);rng=np.random.default_rng(reg['request']['permutation_seed'])
        replay=np.broadcast_to(np.arange(5),idx.shape).copy()
        for step in range(1024):
            for row,cl in enumerate(y):
                others=[i for i in range(5) if i!=cl];replay[step,row,others]=rng.permutation(others)
        np.testing.assert_array_equal(replay,idx);np.testing.assert_array_equal(np.take_along_axis(d,idx,-1),dp)
        np.testing.assert_array_equal(d[:,np.arange(25),y],dp[:,np.arange(25),y]);np.testing.assert_array_equal(np.sort(d,axis=2),np.sort(dp,axis=2))
    for row in read(run/'features_frozen_before_correctness.json')['banks']:assert sha(run/row['path'])==row['sha256']
    assert sha(run/'scores.npz')==read(run/'scores_frozen_before_correctness_join.json')['sha256']
    assert sha(run/'source_A_scores.npy')==a['source_A_scores_sha256'] and a['independent_SVD_heads']==896 and a['max_primal_dual_error']<1e-9
    parent=ROOT/cfg['parent_run'];ev=ROOT/cfg['evaluation_run'];old=read(parent/'analysis.json');names=list(old['summary']['uniform']['focal']['correct'])+[P]
    counts=np.zeros((2,16,224,26),dtype=np.int16)
    with np.load(parent/'per_unique_query_image_counts.npz') as z:counts[:,:,:,:25]=z['correct']
    tasks=read(ev/'tasks.json');truth=np.arange(5).repeat(224);expected={(t['task_id'],t['mode']):t for t in a['rows']};scalar=0
    with np.load(run/'scores.npz') as z:
        assert len(z.files)==384
        for t in tasks:
            score=z[t['task_id']+'__'+t['mode']+'__'+P]
            good=np.array([max(range(5),key=lambda c:float(s[c]))==int(y) for s,y in zip(score,truth)])
            f=t['focal_local'];sl=slice(224*f,224*(f+1));row=expected[t['task_id'],t['mode']]
            assert good.sum()==row['full']['correct'][P] and good[sl].sum()==row['focal']['correct'][P]
            counts[['uniform','similar'].index(t['mode']),t['focal_class'],:,25]+=good[sl];scalar+=len(good)
    assert scalar==430080
    with np.load(run/'per_unique_query_image_counts.npz') as z:np.testing.assert_array_equal(counts,z['correct']);assert (z['cell_correct'].sum(3)==counts).all()
    with np.load(ev/'image_bootstrap_draws.npz') as z:draws=z['draws']
    boot=np.zeros((2,4000,26))
    for cl in range(16):
        frequency=np.zeros((4000,224),dtype=np.int64);np.add.at(frequency,(np.arange(4000)[:,None],draws[cl]),1)
        for mi in range(2):boot[mi]+=frequency@counts[mi,cl]*100/43008
    intervals=0
    for mi,mode in enumerate(['uniform','similar']):
        for j,n in enumerate(names):assert counts[mi,:,:,j].sum()==a['summary'][mode]['focal']['correct'][n]
        for key,entry in a['summary'][mode]['comparisons'].items():
            delta=sum(w*boot[mi,:,names.index(n)] for n,w in entry['weights'].items())
            mean=sum(w*100*counts[mi,:,:,names.index(n)].sum()/43008 for n,w in entry['weights'].items())
            assert abs(mean-entry['mean_pp'])<1e-10
            np.testing.assert_allclose(np.quantile(delta,[.025,.975]),entry['conditional_image_CI95'],atol=1e-10,rtol=0);intervals+=1
    assert intervals==4
    assert a['primary_uniform_focal']==a['summary']['uniform']['comparisons'][reg['request']['analysis']['primary']]
    table=ROOT/'experiments/results/source_non_target_identity_accuracy_20261025.tsv'
    rows=['mode\tscope\tcondition\tcorrect\tn\taccuracy_percent']
    for mode in ['uniform','similar']:
        for scope in ['focal','full']:
            v=a['summary'][mode][scope]
            for n in names:rows.append('\t'.join(map(str,[mode,scope,n,v['correct'][n],v['n'],v['accuracy_percent'][n]])))
    expected_table='\n'.join(rows)+'\n'
    if table.exists():assert table.read_text()==expected_table
    else:table.write_text(expected_table)
    result=dict(status='independently_curated',UTC=datetime.now(timezone.utc).isoformat(),analysis_sha256=sha(run/'analysis.json'),curator_sha256=sha(Path(__file__).resolve()),
        scalar_new_query_classifications=scalar,old25bank_imagecounts_replayed=True,independent_SVD_heads=896,intervals_replayed=intervals,all25600target_permutations_replayed=True,
        CPU_seconds=time.monotonic()-begin,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_seconds=0,new_fits=0,new_target_fits=0,
        table=str(table.relative_to(ROOT)),table_sha256=sha(table),goal_complete=False)
    create(run/'curation.json',result);signal.setitimer(signal.ITIMER_REAL,0);print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();main((ROOT/args.run).resolve())
