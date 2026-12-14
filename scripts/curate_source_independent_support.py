"""Independent scalar classification, frequency-bootstrap and KL accounting."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import resource
import signal
import time
import numpy as np
from source_ce_kl_objective_control import ROOT,read,create,sha,check,timer
from source_independent_support_control import M,X,N

def main(run):
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';reg=check(run,full=True);cfg=reg['config'];timer(cfg['budget']['CPU_audit_seconds'])
    a=read(run/'analysis.json');r=read(run/'response.json');p=read(run/'process.json');s=read(run/'state.json')
    assert p['status']=='completed' and p['CPU_analysis_exit_code']==0 and p['GPU_process_seconds']<=4500 and p['peak_observed_GPU_MiB']<=2816
    assert s['source_conditions_completed']==[M,X,N] and s['no_active_GPU_job'] and not s['failures']
    assert a['status']=='completed_independent_support_controls' and a['independent_primal_solutions']==2688 and a['max_primal_dual_error']<1e-9
    smoke=read(run/'gpu_smoke.json');assert smoke['status']=='passed' and all(z['two_update_losses_gradients_bitexact'] for z in smoke['original_replays'])
    for n in [M,X,N]:
        d=read(run/f'source_{n}_record.json');assert d['successful_optimizer_steps_range']==[1024,1024] and len(d['trainable_names'])==72
        assert d['frozen_parameters_exact'] and d['merged_feature_bitexact'] and d['teacher_loss_applied']==(n!=N)
        assert not d['target_query_labels_used'] and not d['source_query_class_labels_used_for_target_repair']
        expected=np.array(d['label_losses'])+(np.array(d['teacher_losses']) if n!=N else 0)
        np.testing.assert_allclose(expected,d['losses'],atol=5e-7,rtol=0)
        if n==N:assert d['output_row_L2_normalization'] and d['teacher_diagnostic_KL_not_applied']
        else:assert not d['output_row_L2_normalization'] and d['student_raw_gain']==8
        for f,h in d['output_hashes'].items():assert sha(run/f)==h
        assert sha(run/d['original_fitter_record'])==d['original_fitter_record_sha256']
    with np.load(run/'support_target_directions.npz') as z:np.testing.assert_array_equal(z[M].reshape(512,2,25,5),z[X].reshape(512,2,25,5)[:,::-1])
    with np.load(run/'source_context_assignments.npz') as z:A=z['A'];C=z['C'];classes=z['classes']
    with np.load(run/'source_original_schedule.npz') as z:np.testing.assert_array_equal(A,z['indices'])
    generator=np.random.default_rng(reg['request']['source_protocol']['support_sampling_seed']);replayed=A.copy()
    for j,(row,cl) in enumerate(zip(A,classes)):
        for k,c in enumerate(cl):
            pool=np.setdiff1d(np.arange(32*c,32*c+32),row[25+5*k:30+5*k]);assert len(pool)==27
            replayed[j,5*k:5*k+5]=generator.choice(pool,5,replace=False)
    np.testing.assert_array_equal(C,replayed)
    with np.load(run/'source_schedule.npz') as z:
        rows=z['indices'];np.testing.assert_array_equal(rows[:,25:],np.repeat(A[:,25:],2,axis=0))
        for j in range(512):
            assert {tuple(x) for x in rows[2*j:2*j+2]}=={tuple(A[j]),tuple(C[j])}
            assert len(set(C[j]))==50
    for d in read(run/'features_frozen_before_correctness.json')['banks']:assert sha(run/d['path'])==d['sha256']
    assert sha(run/'scores.npz')==read(run/'scores_frozen_before_correctness_join.json')['sha256']
    parent=ROOT/cfg['parent_run'];ev=ROOT/cfg['evaluation_run'];old=read(parent/'analysis.json');names=list(old['summary']['uniform']['focal']['correct'])+[M,X,N]
    counts=np.zeros((2,16,224,25),dtype=np.int16)
    with np.load(parent/'per_unique_query_image_counts.npz') as z:counts[:,:,:,:22]=z['correct']
    tasks=read(ev/'tasks.json');truth=np.arange(5).repeat(224);expected={(t['task_id'],t['mode']):t for t in a['rows']};scalar=0
    with np.load(run/'scores.npz') as z:
        assert len(z.files)==1152
        for t in tasks:
            mi=['uniform','similar'].index(t['mode']);f=t['focal_local'];sl=slice(224*f,224*(f+1));row=expected[t['task_id'],t['mode']]
            for j,n in enumerate([M,X,N]):
                score=z[t['task_id']+'__'+t['mode']+'__'+n];good=np.array([max(range(5),key=lambda c:float(v[c]))==int(y) for v,y in zip(score,truth)])
                scalar+=len(good);assert good.sum()==row['full']['correct'][n] and good[sl].sum()==row['focal']['correct'][n];counts[mi,t['focal_class'],:,22+j]+=good[sl]
    assert scalar==1290240
    with np.load(run/'per_unique_query_image_counts.npz') as z:np.testing.assert_array_equal(counts,z['correct']);assert (z['cell_correct'].sum(3)==counts).all()
    with np.load(ev/'image_bootstrap_draws.npz') as z:draws=z['draws'].copy()
    boot=np.zeros((2,4000,25))
    for cl in range(16):
        frequency=np.zeros((4000,224),dtype=int);np.add.at(frequency,(np.arange(4000)[:,None],draws[cl]),1)
        for mi in range(2):boot[mi]+=frequency@counts[mi,cl]*100/43008
    intervals=0
    for mi,mode in enumerate(['uniform','similar']):
        for j,n in enumerate(names):assert counts[mi,:,:,j].sum()==a['summary'][mode]['focal']['correct'][n]
        for c in reg['request']['analysis']['primary_uniform_focal']:
            delta=sum(w*boot[mi,:,names.index(n)] for n,w in c['weights'].items());entry=a['summary'][mode]['comparisons'][c['name']]
            np.testing.assert_allclose(np.quantile(delta,[.025,.975]),entry['conditional_image_CI95'],atol=1e-10,rtol=0);intervals+=1
            empirical=sum(w*100*counts[mi,:,:,names.index(n)].sum()/43008 for n,w in c['weights'].items())
            assert abs(empirical-entry['mean_pp'])<1e-10
            if mi==0:np.testing.assert_allclose(np.quantile(delta,[.00625,.99375]),a['primary_uniform_focal'][c['name']]['conditional_image_CI98_75'],atol=1e-10,rtol=0);intervals+=1
    assert intervals==12
    assert r['status']=='independent_support_responses_complete' and r['independent_C_SVD_heads']==3520 and r['max_C_score_error']<1e-9
    assert sha(run/'independent_response_arrays.npz')==r['arrays_sha256'] and sha(run/'independent_response_contributions.npz')==r['contributions_sha256']
    response_values=0;error=0.
    with np.load(run/'independent_response_arrays.npz') as ar,np.load(run/'independent_response_contributions.npz') as co:
        for split in ['source','validation']:
            qa,qc,sa,sc=[ar[split+'_'+k] for k in ['qA','qC','sA','sC']]
            pa=np.exp(8*sa-(8*sa).max(-1,keepdims=True));pa/=pa.sum(-1,keepdims=True);pc=np.exp(8*sc-(8*sc).max(-1,keepdims=True));pc/=pc.sum(-1,keepdims=True)
            direct=.5*(qc[None]*np.log(qc[None]/pa)+qa[None]*np.log(qa[None]/pc)-qa[None]*np.log(qa[None]/pa)-qc[None]*np.log(qc[None]/pc)).sum(-1)
            np.testing.assert_allclose(direct,co[split+'_total'],atol=2e-12,rtol=0);dq=qa-qc;dl=np.log(pa)-np.log(pc);dq-=dq.mean(1,keepdims=True);dl-=dl.mean(2,keepdims=True);center=.5*(dq[None]*dl).sum(-1)
            np.testing.assert_allclose(center,co[split+'_image_specific'],atol=2e-12,rtol=0);response_values+=direct.size+center.size;error=max(error,float(abs(direct-co[split+'_total']).max()))
            y=np.tile(np.arange(5).repeat(5),(512,1)) if split=='source' else np.broadcast_to(ar['validation_focal_local'][:,None],(192,224))
            for j,n in enumerate(r['names']):
                v=r['summaries'][split][n];assert v['correct_A']==int((sa[j].argmax(-1)==y).sum()) and v['correct_C']==int((sc[j].argmax(-1)==y).sum())
                assert abs(v['image_specific_coupling']-center[j].mean())<2e-12
            if split=='validation':
                cc=np.zeros((16,224,5));np.add.at(cc,ar['validation_focal_class'],center.transpose(1,2,0));np.testing.assert_allclose(cc,co['per_image_coupling'],atol=2e-12,rtol=0)
    assert response_values==558080;bb=np.zeros((4000,5))
    for cl in range(16):
        frequency=np.zeros((4000,224),dtype=int);np.add.at(frequency,(np.arange(4000)[:,None],draws[cl]),1);bb+=frequency@cc[cl]/43008
    for key,v in r['novel_image_specific_contrasts'].items():
        left,right=key.split('__minus__');np.testing.assert_allclose(np.quantile(bb[:,r['names'].index(left)]-bb[:,r['names'].index(right)],[.025,.975]),v['conditional_image_CI95'],atol=2e-12,rtol=0)
    rows=['mode\tscope\tcondition\tcorrect\tn\taccuracy_percent']
    for mode in ['uniform','similar']:
        for scope in ['focal','full']:
            v=a['summary'][mode][scope]
            for n in names:rows.append('\t'.join(map(str,[mode,scope,n,v['correct'][n],v['n'],v['accuracy_percent'][n]])))
    table=ROOT/'experiments/results/source_independent_support_accuracy_20261025.tsv';assert not table.exists();table.write_text('\n'.join(rows)+'\n')
    output=dict(status='independently_curated',UTC=datetime.now(timezone.utc).isoformat(),analysis_sha256=sha(run/'analysis.json'),response_sha256=sha(run/'response.json'),curator_sha256=sha(Path(__file__).resolve()),
        scalar_new_query_classifications=scalar,old22bank_imagecounts_replayed=True,independent_primal_solutions=2688,independent_C_SVD_heads=3520,
        accuracy_intervals_replayed=12,response_intervals_replayed=4,response_scalar_contributions=response_values,response_KL_max_error=error,
        CPU_seconds=time.monotonic()-begin,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_seconds=0,new_fits=0,new_target_fits=0,table=str(table.relative_to(ROOT)),table_sha256=sha(table),goal_complete=False)
    create(run/'curation.json',output);signal.setitimer(signal.ITIMER_REAL,0);print(output,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();main((ROOT/args.run).resolve())
