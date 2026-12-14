"""Independent scalar conditional fidelity and frequency bootstrap scope audit."""
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261024T220713_136764Z_source_lora_support_scope'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();read=lambda p:json.loads(p.read_text());r=read(RUN/'result.json');reg=read(RUN/'registration.json');cfg=reg['config']
    for p,h in reg['input_and_code_sha256'].items():assert sha(ROOT/p)==h,p
    assert sha(RUN/'scores.npz')==read(RUN/'scores_frozen_before_summaries.json')['sha256']
    paired=ROOT/cfg['matched_support_run']
    with np.load(paired/'matched_assignments.npz') as z:
        old=z['original'].copy();new=z['replaced'].copy();np.testing.assert_array_equal(old[:,25:],new[:,25:]);np.testing.assert_array_equal(old//32,new//32)
    with np.load(paired/'frozen_arrays.npz') as z:qq={'original_support':z['original__q'].copy(),'replaced_support':z['replaced__q'].copy()}
    truth=np.tile(np.arange(5).repeat(5),512);wrong=qq['original_support'].argmax(1)!=truth;assert wrong.sum()==382
    kls={};scalar_predictions=0;scalar_KL=0
    with np.load(RUN/'scores.npz') as z:
        for frame in qq:
            kls[frame]={};q=qq[frame]
            for method in cfg['protocol']['methods']:
                score=z[frame+'__'+method];good=0;kl=np.zeros(12800)
                for j,row in enumerate(score.tolist()):
                    good+=int(max(range(5),key=lambda c:row[c])==int(truth[j]));scalar_predictions+=1
                    if wrong[j]:
                        yy=int(truth[j]);mean=math.fsum(row)/5;logits=[8*(v-mean) for v in row]
                        rest=[c for c in range(5) if c!=yy];den=math.fsum(float(q[j,c]) for c in rest)
                        top=max(logits[c] for c in rest);ld=top+math.log(math.fsum(math.exp(logits[c]-top) for c in rest))
                        kl[j]=math.fsum((float(q[j,c])/den)*(math.log(float(q[j,c])/den)-logits[c]+ld) for c in rest);scalar_KL+=1
                ref=r['summary'][frame][method]
                assert abs(100*good/12800-ref['accuracy_percent'])<1e-12
                assert abs(float(kl[wrong].mean())-ref['conditional_KL_fixed382'])<1e-11
                kls[frame][method]=kl
    assert scalar_predictions==204800 and scalar_KL==6112
    contrasts=read(RUN/'contrast_definitions.json');image=old[:,25:].reshape(-1);den=np.zeros(2048)
    for j in np.flatnonzero(wrong):den[image[j]]+=1
    weights={};boots={}
    for frame in qq:
        weights[frame]={};boots[frame]={}
        for label,(method,ref) in contrasts.items():
            gain=kls[frame][ref]-kls[frame][method];arr=np.zeros(2048)
            for j in np.flatnonzero(wrong):arr[image[j]]+=gain[j]
            weights[frame][label]=arr;boots[frame][label]=np.zeros(4000)
    rng=np.random.default_rng(20261114);bd=np.zeros(4000)
    for c in range(64):
        draw=rng.integers(0,32,(4000,32));freq=np.zeros((4000,32),dtype=np.int32)
        np.add.at(freq,(np.arange(4000)[:,None],draw),1);sl=slice(32*c,32*(c+1));bd+=freq@den[sl]
        for frame in qq:
            for label in contrasts:boots[frame][label]+=freq@weights[frame][label][sl]
    assert np.all(bd>0)
    maxci=0.
    for label in contrasts:
        ci=np.quantile((boots['replaced_support'][label]-boots['original_support'][label])/bd,[.025,.975])
        ref=r['paired_conditional_fidelity'][label]['conditional_query_image_CI95']
        maxci=max(maxci,float(np.abs(ci-ref).max()));np.testing.assert_allclose(ci,ref,atol=1e-12,rtol=0)
    elapsed=time.monotonic()-start;assert elapsed+r['resources']['CPU_wall_seconds']<120
    out=dict(status='independently_curated',UTC=datetime.now(timezone.utc).isoformat(),run=str(RUN.relative_to(ROOT)),
       all_registered_and_score_hashes_passed=True,all_classes_and_queries_exact=True,
       scalar_predictions=scalar_predictions,scalar_conditional_KL_rows=scalar_KL,frequency_bootstrap_contrasts=10,draws_per_contrast=4000,
       maximum_bootstrap_CI_error=maxci,CPU_curation_seconds=elapsed,GPU_seconds=0,new_fits=0,new_target_fits=0,
       result_sha256=sha(RUN/'result.json'),curator_sha256=sha(Path(__file__).resolve()))
    with (RUN/'curation.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(out))


if __name__=='__main__':main()
