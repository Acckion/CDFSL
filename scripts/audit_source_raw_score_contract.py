"""Source-only exact feature-interface feasibility for a common raw-score softmax."""
import os
from datetime import datetime, timezone
from pathlib import Path
import platform
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from source_seen_comparison_audit import ROOT, read, write, sha


def softmax(z):
    p=np.exp(z-z.max(-1,keepdims=True));return p/p.sum(-1,keepdims=True)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    started=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('90s CPU source contract cap')))
    signal.alarm(90)
    parent=ROOT/'experiments/runs/20261024T172712_205034Z_source_relation_preserving_repair_control'
    reg=read(parent/'registration.json')
    assert read(parent/'completed_research_unit_receipt.json')['status']=='completed_and_curated'
    ar=read(ROOT/reg['request']['mathematical_audit']);target=ROOT/ar['run']/'conditional_control_targets.npz'
    baseline=Path(reg['baseline_features']);assert sha(baseline)==reg['input_hashes'][str(baseline)]
    seen=ROOT/'experiments/runs/20261024T155044_229303Z_source_seen_comparison_audit/seen_comparison_scores.npz'
    paths=[parent/'registration.json',parent/'completed_research_unit_receipt.json',parent/'source_schedule.npz',
        baseline,target,seen,ROOT/'scripts/source_task_direction_kd.py',ROOT/'scripts/source_seen_comparison_audit.py',
        ROOT/'clip_baseline/coop_lora_trainer.py',Path(__file__).resolve()]
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_raw_score_contract')
    run.mkdir();(run/'source_code').mkdir();shutil.copy2(Path(__file__),run/'source_code'/Path(__file__).name)
    registration=dict(status='registered_before_source_only_feasibility_calculation',UTC=datetime.now(timezone.utc).isoformat(),
        posthoc=True,trigger='The completed norm-4 repair control exposed a score-family incompatibility. No new neural fitting is authorized by this CPU audit.',
        design='Keep image-feature normalization and support-only mean/RMS ridge(lambda1,prior.2). Drop only output row L2 normalization. For common scalar g, logits are g*((v_query-mu)/sigma)@B. At fixed support, solve B.T@v = sigma*center(log target)/g+B.T@mu. A unit feature exists iff its minimum-norm solution has norm<=1; complete it in the head nullspace.',
        calibration_rule='Use source TRAINING targets and frozen initial source-support features only. Families are PS teacher targets, original-relations repaired teacher targets, and each equal CE+KL effective target (onehot+q)/2. Compute each exact minimum feasible positive g. One common candidate g is the smallest power of two >= max(4,all minimum g). No neural or validation/target outcomes enter the rule. Same-class shuffling only permutes target rows within a fixed task/head and cannot change its maximum requirement.',
        boundary='This proves per-comparison feasibility at a frozen feature/head interface. It does not show one shared LoRA encoder can realize all constructed query features or that optimization/novel-class utility will improve. No synthetic feature is used as a measured prediction.',
        CPU_cap_seconds=90,CPU_threads=2,host_RSS_cap_GiB=3,GPU_seconds=0,
        input_and_source_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,platform=platform.platform(),
        target_or_validation_inputs_opened=False,new_neural_fits=0,new_visual_forwards=0)
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    write(run/'registration.json',registration)
    with np.load(baseline) as z:features=z['train_X'].copy()
    assert features.shape==(2048,512) and np.isfinite(features).all()
    with np.load(parent/'source_schedule.npz') as z:ids=z['indices'].copy();perms=z['permutations'].copy()
    with np.load(seen) as z:old=z['baseline'].copy()
    with np.load(target) as z:ps=z['PS'].copy();keep=z['corrected_mass_original_relations'].copy()
    y=np.arange(5).repeat(5);onehot=np.eye(5)[y]
    families={'PS':ps,'keep_relations':keep,'CE_KL_effective_PS':(onehot[None]+ps)/2,
        'CE_KL_effective_keep':(onehot[None]+keep)/2}
    for f in families.values():assert f.shape==(512,25,5) and np.all(f>0)
    names=list(families);heads=[];minimum=np.empty((512,25,4));ranks=[]
    max_old_error=max_direct_error=max_projection_error=0.
    for step,selected in enumerate(ids):
        assert np.array_equal(y[perms[step]],y)
        v=np.array(features[selected],dtype=np.float64);v/=np.linalg.norm(v,axis=1,keepdims=True)
        mu=v[:25].mean(0);sigma=np.sqrt(np.mean(np.sum((v[:25]-mu)**2,axis=1)))
        x=(v-mu)/sigma;Y=onehot-.2;coef=np.linalg.solve(x[:25]@x[:25].T+np.eye(25),Y)
        B=x[:25].T@coef
        direct=x[25:]@B+.2;dual=x[25:]@x[:25].T@coef+.2
        max_direct_error=max(max_direct_error,float(abs(direct-dual).max()))
        max_old_error=max(max_old_error,float(abs(direct-old[step]).max()))
        u,s,vt=np.linalg.svd(B.T,full_matrices=False);rank=int((s>s.max()*1e-10).sum());assert rank==4
        P=(vt[:rank].T/s[:rank])@u[:,:rank].T
        a=P@(B.T@mu);A=float(a@a);assert A<1-1e-12
        null=np.zeros(512);null[0]=1;null-=P@(B.T@null);null/=np.linalg.norm(null)
        heads.append((B,P,mu,sigma,a,null));ranks.append(rank)
        for j,name in enumerate(names):
            h=np.log(families[name][step]);h-=h.mean(-1,keepdims=True)
            b=sigma*h@P.T;bb=np.sum(b*b,axis=1);ab=b@a
            root=np.sqrt(ab*ab+bb*(1-A))
            g=np.where(ab>=0,(ab+root)/(1-A),bb/(root-ab))
            assert np.isfinite(g).all() and (g>0).all();minimum[step,:,j]=g
            residual=b@B-sigma*h
            max_projection_error=max(max_projection_error,float(abs(residual).max()))
    assert max_old_error<1e-12 and max_direct_error<1e-12 and max_projection_error<1e-12
    required=float(minimum.max());gain=float(2**np.ceil(np.log2(max(4.,required))))
    assert np.isfinite(gain)
    maxima=dict(feature_norm=0.,target_probability=0.,conditional_probability=0.)
    wrong=ps.argmax(-1)!=np.tile(y,(512,1))
    assert not wrong.any()
    for step,(B,P,mu,sigma,a,null) in enumerate(heads):
        for j,name in enumerate(names):
            q=families[name][step];h=np.log(q);h-=h.mean(-1,keepdims=True)
            base=a+sigma*h@P.T/gain;remaining=1-np.sum(base*base,axis=1)
            assert remaining.min()>-1e-12
            witness=base+np.sqrt(np.maximum(remaining,0))[:,None]*null
            actual=softmax(gain*((witness-mu)/sigma)@B)
            maxima['feature_norm']=max(maxima['feature_norm'],float(abs(np.sum(witness*witness,axis=1)-1).max()))
            maxima['target_probability']=max(maxima['target_probability'],float(abs(actual-q).max()))
            mask=np.eye(5)[y].astype(bool);rr=q[~mask].reshape(25,4);ss=actual[~mask].reshape(25,4)
            maxima['conditional_probability']=max(maxima['conditional_probability'],float(abs(rr/rr.sum(1,keepdims=True)-ss/ss.sum(1,keepdims=True)).max()))
            np.testing.assert_array_equal(actual.argmax(1),y)
    assert max(maxima.values())<1e-12
    out=dict(status='completed_source_only_raw_score_contract',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)),posthoc=True,source_tasks=512,source_comparisons=12800,
        target_families=names,common_gain_calibrated_from_source_targets=gain,maximum_minimum_feasible_gain=required,
        original_gain4_feasible_counts={n:int((minimum[:,:,j]<=4+1e-12).sum()) for j,n in enumerate(names)},
        candidate_gain_feasible_counts={n:int((minimum[:,:,j]<=gain+1e-12).sum()) for j,n in enumerate(names)},
        minimum_gain_quantiles={n:np.quantile(minimum[:,:,j],[0,.5,.9,.99,1]).tolist() for j,n in enumerate(names)},
        source_support_head_ranks=sorted(set(ranks)),archived_baseline_score_max_error=max_old_error,
        same_class_shuffle_maximum_gain_invariant=True,
        primal_dual_score_max_error=max_direct_error,target_head_projection_max_error=max_projection_error,
        feature_witness_max_errors=maxima,new_classifier_reconstructions=512,new_head_pseudoinverses=512,
        new_neural_fits=0,new_visual_forwards=0,GPU_seconds=0,target_or_validation_inputs_opened=False,
        CPU_seconds=time.monotonic()-started,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        interpretation='All four full-distribution targets are realizable per comparison by unit query features under the same frozen support head and the one source-calibrated raw-score gain. Exact full conditional relations and corrected confidence need not be weakened to ranks/directions. Shared encoder feasibility and finite training remain unproved; this is an analytical witness, not a new prediction or accuracy gain.',
        new_method_claim=False,new_theorem_claim=False,major_progress_claim=False,goal_complete=False)
    assert out['peak_RSS_bytes']<=3*1024**3
    np.savez_compressed(run/'source_minimum_gain.npz',minimum_gain=minimum,family_names=np.array(names))
    write(run/'result.json',out);write(ROOT/'experiments/results/source_raw_score_contract_20261025.json',out)
    signal.alarm(0);print({k:out[k] for k in ['status','common_gain_calibrated_from_source_targets','maximum_minimum_feasible_gain','original_gain4_feasible_counts','CPU_seconds']},flush=True)


if __name__=='__main__':main()
