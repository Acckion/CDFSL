"""Independent raw-feature calculus, microbatch sums, precision and statistics."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def state_hash(state):
    h=hashlib.sha256()
    for name in sorted(state):
        a=state[name].contiguous();h.update(name.encode());h.update(str(a.dtype).encode());h.update(a.numpy().tobytes())
    return h.hexdigest()
def loss_gradient(x,target):
    n=len(x);ii,jj=np.triu_indices(n,1);z=np.eye(n)[ii]+np.eye(n)[jj];p=z@np.linalg.pinv(z)
    def center(a):
        edge=a[ii,jj];edge-=p@edge;b=np.zeros((n,n));b[ii,jj]=edge;b[jj,ii]=edge;return b
    x=np.array(x,dtype=np.float64);norm=np.linalg.norm(x,axis=1,keepdims=True);f=x/norm;h=center(f@f.T);hn=np.linalg.norm(h);k=h/hn;e=k-target;dg=center((e-np.sum(e*k)*k)/hn);df=(dg+dg.T)@f;g=(df-np.sum(df*f,axis=1,keepdims=True)*f)/norm
    return float(.5*np.sum(e*e)),g
def metric(a,b):
    a=np.array(a,dtype=np.float64);b=np.array(b,dtype=np.float64);an=np.linalg.norm(a);bn=np.linalg.norm(b);return dict(contrast=float(np.linalg.norm(a-b)/(an+bn)),plus_norm=float(an),minus_norm=float(bn),cosine=float(np.sum(a*b)/(an*bn)))

def audit(run):
    started=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='computed_pending_audit'
    def stop(*_):raise TimeoutError('FixedCPUauditbudget')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,135);torch.set_num_threads(2)
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(ROOT/m['weights'])==m['weights_sha256'];assert m['stages']['smoke']['completed_states']==4 and m['stages']['full']['completed_states']==16;assert m['stages']['full']['new_states']==12 and m['stages']['full']['reused_smoke_states']==4
    tasks={t['task_id']:t for t in read(run/'tasks.json')};parent={r['task_id']:r for r in read(ROOT/cfg['source_run']/'summary.json')['episodes']};all_metrics={};max_grad=0.;max_chain=0.;max_feature=0.;max_contrast=0.;states=0
    for stage in ['smoke','full']:
        for r in rows(run/f'{stage}_records.jsonl'):
            assert sha(run/r['path'])==r['sha256'];t=tasks[r['task_id']];state=r['state'];assert r['training_support_rows']==list(range(25)) and r['query_rows_used']==[] and r['steps']==0;assert r['parameters_unchanged'] and r['no_assigned_gradients'] and r['deterministic_AMP_repeat_bitexact'] and r['LoRA_functional_differentiable_merge'] and r['native_reference_raw_bitexact'] and r['native_reference_restore_exact'] and not r['query_inputs_used'];assert r['parameter_hash_before']==r['parameter_hash_after'];assert r['peak_GPU_reserved_bytes']<=5*1024**3
            archive=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True);wanted=archive['initial' if state=='frozen' else 'trained'];assert state_hash(wanted)==r['checkpoint_state_sha256'];meta=r['parameter_metadata'];assert len(meta)==72 and sum(np.prod(v['shape']) for v in meta)==884736 and all(v['name'].startswith('image_encoder.') and 'lora_' in v['name'] and v['dtype']=='torch.float32' for v in meta)
            with np.load(t['interaction_target']['path']) as z:plus=z['plus'].copy();minus=z['minus'].copy()
            with np.load(t['cached']['output']) as z:old=z['frozen_F' if state=='frozen' else 'adapted_F'][:25].astype(np.float64)
            old/=np.linalg.norm(old,axis=1,keepdims=True)
            with np.load(run/r['path']) as z:
                raw=z['raw'];assert raw.shape==(25,512) and raw.dtype==np.float32;np.testing.assert_array_equal(raw,z['native_reference_raw']);unit=raw.astype(np.float64);norm=np.linalg.norm(unit,axis=1,keepdims=True);unit/=norm;np.testing.assert_array_equal(unit,z['unit']);np.testing.assert_array_equal(plus,z['plus_target']);np.testing.assert_array_equal(minus,z['minus_target']);lp,gp=loss_gradient(raw,plus);lm,gm=loss_gradient(raw,minus);error=max(float(np.max(abs(gp-z['raw_plus_gradient']))),float(np.max(abs(gm-z['raw_minus_gradient']))));max_grad=max(max_grad,error);assert error<1e-9
                assert abs(lp-r['losses']['plus'])<1e-12 and abs(lm-r['losses']['minus'])<1e-12;bp=z['batch_plus'];bm=z['batch_minus'];assert bp.shape==bm.shape==(5,884736) and bp.dtype==bm.dtype==np.float32;assert np.isfinite(bp).all() and np.isfinite(bm).all();a=bp.astype(np.float64).sum(0);b=bm.astype(np.float64).sum(0);np.testing.assert_array_equal(a,z['parameter_plus']);np.testing.assert_array_equal(b,z['parameter_minus'])
                computed={'unit_feature_metric':metric(gp*norm,gm*norm),'raw_output_metric':metric(gp,gm),'parameter_metric':metric(a,b)}
                for key,v in computed.items():
                    for name,value in v.items():assert abs(value-r[key][name])<1e-9*max(1,abs(value))
                fe=float(np.max(np.linalg.norm(unit-old,axis=1)));ce=abs(computed['unit_feature_metric']['contrast']-parent[t['task_id']]['states'][state]['contrast']);assert abs(fe-r['unit_feature_L2_discrepancy'])<1e-12 and abs(ce-r['unit_feature_contrast_discrepancy'])<1e-10;max_feature=max(max_feature,fe);max_contrast=max(max_contrast,ce);assert fe<=.01 and ce<=.02
                if stage=='smoke':
                    direct=z['smoke_direct_parameter_gradient'].astype(np.float64);chain=z['smoke_chain_parameter_gradient'].astype(np.float64);err=float(np.linalg.norm(direct-chain)/np.linalg.norm(direct));max_chain=max(max_chain,err);assert abs(err-r['direct_chain_relative_L2_error'])<1e-12 and err<=2e-4;loss,gg=loss_gradient(z['smoke_raw'],z['smoke_target']);np.testing.assert_allclose(gg,z['smoke_local_gradient'],atol=1e-9,rtol=1e-9);assert abs(loss-r['direct_chain_loss'])<1e-12
                if stage=='full':all_metrics[t['task_id'],state]=computed
            states+=1
    summary=read(run/'summary.json');ds=cfg['datasets'];draw=np.random.default_rng(83760).integers(2,size=(4000,4,2));ordered=list(tasks.values());metrics={}
    def stat(fn):
        a=np.array([[fn(t) for t in ordered if t['dataset']==d] for d in ds]);boot=np.stack([a[j][draw[:,j]].mean(1) for j in range(4)]).mean(0);return float(a.mean()),np.quantile(boot,[.025,.975]),{d:float(a[j].mean()) for j,d in enumerate(ds)}
    def compare(calculated,ref):
        mean,ci,by=calculated;assert abs(mean-ref['mean'])<1e-10;np.testing.assert_allclose(ci,ref['CI95'],atol=1e-10,rtol=0)
        for d in ds:assert abs(by[d]-ref['by_dataset'][d])<1e-10
    for key in ['unit_feature_metric','raw_output_metric','parameter_metric']:
        for state in cfg['states']:compare(stat(lambda t:all_metrics[t['task_id'],state][key]['contrast']),summary['metrics'][key][state])
    gap=stat(lambda t:all_metrics[t['task_id'],'frozen']['parameter_metric']['contrast']-all_metrics[t['task_id'],'native']['parameter_metric']['contrast']);compare(gap,summary['frozen_minus_native_parameter']);ratios={t['task_id']:all_metrics[t['task_id'],'native']['parameter_metric']['contrast']/all_metrics[t['task_id'],'frozen']['parameter_metric']['contrast'] for t in ordered}
    for r in summary['ratios']:assert abs(r['native_over_frozen']-ratios[r['task_id']])<1e-10
    eligible=sum(v<=.5 for v in ratios.values());checks=[eligible>=6,sum(v>0 for v in gap[2].values())>=3,gap[1][0]>0,True];assert eligible==summary['attenuated_episodes'] and list(summary['gates'].values())==checks and summary['mechanism_gate_passed']==all(checks)
    failed=ROOT/cfg['technical_continuation']['failed_run'];fm=read(failed/'metadata.json');used=sum(v['elapsed_seconds'] for v in fm['stages'].values());assert abs(used-cfg['technical_continuation']['GPU_seconds_already_used'])<1e-9
    gpu=used+sum(v['elapsed_seconds'] for v in m['stages'].values());assert gpu<=300;elapsed=time.monotonic()-started;cpu=fm['CPU_prepare_seconds']+m['CPU_prepare_seconds']+m['CPU_summary_seconds']+elapsed;assert cpu<=240
    report=dict(status='passed',state_records=states,unique_states=16,reused_smoke_states=4,raw_feature_gradient_records_replayed=40,microbatch_parameter_vector_records_summed=200,smoke_chain_rule_comparisons=4,max_raw_gradient_error=max_grad,max_smoke_chain_relative_L2_error=max_chain,max_native_value_unit_feature_discrepancy=max_feature,max_unit_feature_contrast_discrepancy=max_contrast,parameters_unchanged_online=True,native_reference_forward_bitexact=True,query_images_features_or_labels_used=False,new_neural_training=0,metrics_intervals_gates_replayed=True,GPU_phase_wall_seconds_including_failed_attempt=gpu,failed_attempt_GPU_seconds=used,peak_GPU_reserved_bytes_recorded_states=max(r['peak_GPU_reserved_bytes'] for stage in ['smoke','full'] for r in rows(run/f'{stage}_records.jsonl')),CPU_audit_seconds=elapsed,CPU_total_stage_wall_seconds=cpu,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],limits='Independentrawfeaturederivatives,batchsumarithmetic/checkpoints/numericbounds/statistics. VJPcorrectnesssmoketestedbydirectGPUbackprop;noindependentfullencoderbackwardrerun. FunctionalAMPforwardbitmatchesordinarymergednativeatbatch5;stillnotstochasticAdamWtrainingtrajectory. FailedFP32statessavedbutnotmixedintosuccessfulresults. Failedphasepeaknotrecorded;reportedpeakisacrossrecordedexactcontinuationstates,noaccuracyclaim.')
    write(run/'audit.json',report);m['status']='completed_audited';m['audit_sha256']=sha(run/'audit.json');write(run/'metadata.json',m);summary['status']='completed_audited';write(run/'summary.json',summary);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
