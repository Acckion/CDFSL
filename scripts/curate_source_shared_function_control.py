"""Independent frozen-score counts and integer bootstrap verification."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261024T211644_887173Z_source_shared_function_control'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();read=lambda p:json.loads(p.read_text())
    reg=read(RUN/'registration.json');result=read(RUN/'result.json');cfg=reg['config']
    for p,h in reg['input_and_code_sha256'].items():assert sha(ROOT/p)==h,p
    frozen=read(RUN/'all_endpoints_frozen_before_validation.json')
    for a,h in frozen['endpoint_sha256'].items():assert sha(RUN/f'endpoint_{a}.npz')==h
    score_freeze=read(RUN/'validation_scores_frozen_before_correctness.json')
    assert sha(RUN/'validation_scores.npz')==score_freeze['sha256']
    ev=ROOT/cfg['evaluation_run'];tasks=[t for t in read(ev/'tasks.json') if t['mode']=='uniform']
    arms=['identity','keep','shuffle','CE'];correct={a:np.zeros(4096,dtype=np.int64) for a in arms}
    counts=np.zeros(4096,dtype=np.int64);transitions={a:dict(rescued=0,damaged=0) for a in ['identity','CE','shuffle']}
    per_episode={t['task_id']:t for t in read(RUN/'per_episode_validation.json')}
    with np.load(RUN/'validation_scores.npz') as z:
        for t in tasks:
            f=t['focal_local'];images=t['query'][f];good={}
            for a in arms:
                scores=z[t['task_id']+'__'+a]
                good[a]=np.array([max(range(5),key=lambda c:float(scores[224*f+j,c]))==f for j in range(224)])
                assert int(good[a].sum())==per_episode[t['task_id']]['correct'][a]
                for image,hit in zip(images,good[a].tolist()):correct[a][image]+=int(hit)
            for image in images:counts[image]+=1
            for a in transitions:
                transitions[a]['rescued']+=int((good['keep']&~good[a]).sum())
                transitions[a]['damaged']+=int((~good['keep']&good[a]).sum())
    assert counts.sum()==43008 and np.all(counts[counts>0]==12)
    with np.load(RUN/'per_image_validation_counts.npz') as z:
        np.testing.assert_array_equal(counts,z['counts'])
        for a in arms:np.testing.assert_array_equal(correct[a],z[a])
    for a in arms:assert abs(100*correct[a].sum()/43008-result['validation_focal_accuracy_percent'][a])<1e-12
    with np.load(ev/'image_bootstrap_draws.npz') as z:draws=z['draws'].copy()
    bootstrap={a:np.zeros(4000,dtype=np.int64) for a in transitions}
    delta={a:(correct['keep']-correct[a]).reshape(16,256)[:,32:] for a in transitions}
    for c in range(16):
        freq=np.zeros((4000,224),dtype=np.int32)
        np.add.at(freq,(np.arange(4000)[:,None],draws[c]),1)
        assert np.all(freq.sum(1)==224)
        for a in transitions:bootstrap[a]+=freq@delta[a][c]
    intervals={}
    for a in transitions:
        values=100*bootstrap[a]/43008
        ci=np.quantile(values,[.025,.975])
        np.testing.assert_allclose(ci,result['paired_development_image_CI']['keep_minus_'+a]['CI95_pp'],atol=1e-12,rtol=0)
        assert transitions[a]['rescued']-transitions[a]['damaged']==correct['keep'].sum()-correct[a].sum()
        intervals[a]=dict(CI95_pp=ci.tolist(),**transitions[a])
    elapsed=time.monotonic()-start
    assert elapsed+result['resources']['CPU_wall_seconds']<480
    out=dict(status='independently_curated',UTC=datetime.now(timezone.utc).isoformat(),run=str(RUN.relative_to(ROOT)),
             all_registered_hashes_passed=True,all_endpoints_and_scores_frozen_hashes_passed=True,
             scalar_focal_predictions=172032,independent_integer_bootstrap_contrasts=3,bootstrap_draws_per_contrast=4000,
             paired_per_allocation_transitions=intervals,CPU_curation_seconds=elapsed,GPU_seconds=0,
             result_sha256=sha(RUN/'result.json'),curator_sha256=sha(Path(__file__).resolve()),
             new_target_fits=0,independent_confirmation=False,new_method_claim=False)
    with (RUN/'curation.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(out))


if __name__=='__main__':main()
