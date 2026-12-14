"""Support-only localization of a label-mixed response target's distortion."""
from datetime import datetime,timezone
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import numpy as np
from run_response_order_compatibility import read,write,sha,prob,timer

ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT/'experiments/runs/20261021T080736_952095Z_response_order_compatibility'
ACTIVE=ROOT/'experiments/runs/20261021T090520_839328Z_response_target_recovery'


def main():
    started=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';timer(60)
    parent=read(PARENT/'registration.json');assert read(PARENT/'summary.json')['audit']['status']=='passed'
    active=read(ACTIVE/'metadata.json');assert not active['formal_outcomes_opened'] and not (ACTIVE/'summary.json').exists()
    # No neural state, outcome or target changes are made to ACTIVE.
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_response_label_axis');run.mkdir()
    shutil.copyfile(__file__,run/'source.py');registry=read(PARENT/'inputs.json');write(run/'inputs.json',registry)
    reg=dict(registered_UTC=datetime.now(timezone.utc).isoformat(),status='support_only_algebra_after_finite_registration_before_outcomes',
        source_sha256=sha(__file__),parent_registration_sha256=sha(PARENT/'registration.json'),inputs_sha256=sha(run/'inputs.json'),
        hypothesis='Label mixing changes only theoriginal-label coordinate before classcentering,and onlyoriginal-label versusrest mass in softmax response targets. Nonlabel conditional responses areidentical. It neednot uniformly attenuate a classpair margin.',
        scope='Same1600development support assignments and3200views;noquerylabels orqueryoutputs. This is a target identity anddescriptive size audit,not acausal classification claim or a newoperator. No change tothe ongoing finite design.',
        budget=dict(CPU_seconds=60,CPU_threads=1,host_GiB=1,GPU_seconds=0,new_fits=0),command=[sys.executable,*sys.argv])
    write(run/'registration.json',reg);episodes=[];checks=0;maximum=0.;ratio_n=0
    for item in registry:
        teacher=Path(item['teacher']);assert sha(teacher)==parent['parent_hashes'][str(teacher)]
        i=np.arange(25);y=np.eye(5)[i//5]
        with np.load(teacher) as t:q0=prob(t['original'][i%5,i]);qv=prob(t['changed'][i%5,i])
        pure=np.log(qv)-np.log(q0)[:,None];mixed=np.log(.5*y[:,None]+.5*qv)-np.log(.5*y+.5*q0)[:,None]
        true0=q0[i,i//5];truev=qv[i,:,i//5]
        change=np.log(truev)-np.log(true0)[:,None];shrunk=np.log1p(truev)-np.log1p(true0)[:,None];epsilon=shrunk-change
        expected=epsilon[:,:,None]*y[:,None];error=float(abs((mixed-pure)-expected).max());assert error<1e-14;maximum=max(maximum,error)
        centered=mixed-pure;centered-=centered.mean(-1,keepdims=True);predicted=epsilon[:,:,None]*(y[:,None]-.2)
        error=float(abs(centered-predicted).max());assert error<1e-14;maximum=max(maximum,error)
        a=prob(pure);b=prob(mixed);nontarget=1-y[:,None]
        ac=a*nontarget;ac/=ac.sum(-1,keepdims=True);bc=b*nontarget;bc/=bc.sum(-1,keepdims=True)
        error=float(abs(ac-bc).max());assert error<1e-14;maximum=max(maximum,error)
        assert np.all(epsilon*(truev-true0[:,None])<=1e-14)
        valid=abs(change)>1e-12;ratio=shrunk[valid]/change[valid];assert np.all(ratio>=-1e-8) and np.all(ratio<=.5+1e-8);ratio_n+=int(valid.sum())
        # Explicitly compare each of10classpairs onbothviews for every image.
        label_errors=[];nonlabel_errors=[]
        for image in range(25):
            for view in range(2):
                for first in range(5):
                    for second in range(first+1,5):
                        delta=(mixed[image,view,first]-mixed[image,view,second])-(pure[image,view,first]-pure[image,view,second])
                        expected_delta=epsilon[image,view]*(int(first==image//5)-int(second==image//5))
                        assert abs(delta-expected_delta)<1e-14;checks+=1
                        (label_errors if image//5 in [first,second] else nonlabel_errors).append(float(delta*delta))
        episodes.append(dict(task_id=item['task_id'],dataset=item['dataset'],support_n=25,views=50,
            true_logprob_ratio_n=int(valid.sum()),true_logprob_ratio_sum=float(ratio.sum()),true_logprob_ratio_min=float(ratio.min()) if len(ratio) else None,true_logprob_ratio_max=float(ratio.max()) if len(ratio) else None,
            label_pair_increment_MSE=float(np.mean(label_errors)),nonlabel_pair_increment_MSE=float(np.mean(nonlabel_errors)),
            centered_full_increment_MSE=float(np.mean(centered**2)),epsilon_square_mean=float(np.mean(epsilon**2)),
            response_label_mass_absolute_difference=float(np.mean(abs(a[i,:,i//5]-b[i,:,i//5])))))
    domains={}
    for d in ['CropDiseases','EuroSAT RGB','ISIC 2018 Task 3','ChestX']:
        e=[v for v in episodes if v['dataset']==d];assert len(e)==16
        domains[d]=dict(true_logprob_increment_ratio=sum(v['true_logprob_ratio_sum'] for v in e)/sum(v['true_logprob_ratio_n'] for v in e),
            label_pair_increment_MSE=float(np.mean([v['label_pair_increment_MSE'] for v in e])),nonlabel_pair_increment_MSE=float(np.mean([v['nonlabel_pair_increment_MSE'] for v in e])),
            response_label_mass_absolute_difference=float(np.mean([v['response_label_mass_absolute_difference'] for v in e])))
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;assert peak<1024**3 and sha(__file__)==reg['source_sha256']
    for item in registry:assert sha(item['teacher'])==parent['parent_hashes'][item['teacher']]
    write(run/'episodes.json',episodes)
    result=dict(status='completed_arithmetic_audited',date='2026-10-21',run=str(run.relative_to(ROOT)),registration=reg,registration_sha256=sha(run/'registration.json'),episodes_sha256=sha(run/'episodes.json'),
        by_dataset=domains,true_logprob_ratio_n=ratio_n,macro_true_logprob_increment_ratio=float(np.mean([v['true_logprob_increment_ratio'] for v in domains.values()])),
        macro_label_pair_increment_MSE=float(np.mean([v['label_pair_increment_MSE'] for v in domains.values()])),
        audit=dict(status='passed',classpair_view_identities=checks,maximum_identity_error=maximum,nonlabel_conditional_response_unchanged=True),
        interpretation='All ideal mixed-versus-pure centered log-score target discrepancy lies along theoriginal-label axis;response targets retain identical conditional nonlabel distributions. The label log-probability component shrinks,not necessarily everypairmargin. This is known target/rest structure in aninput-change setting,not novelDKD or a proven classification cause. The finite experiment is unchanged.',
        resources=dict(CPU_seconds=time.monotonic()-started,peak_host_RSS_bytes=peak,GPU_seconds=0,new_fits=0))
    write(run/'summary.json',result)
    curated=ROOT/'experiments/results/response_label_axis_20261021.json';assert not curated.exists();write(curated,result)
    print(__import__('json').dumps(dict(result=str(curated.relative_to(ROOT)),by_dataset=domains,audit=result['audit'],resources=result['resources']),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
