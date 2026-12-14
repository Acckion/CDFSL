"""Independent scalar endpoint accounting; no fits or new data access."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261024T210627_597621Z_source_shared_role_feature_control'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    started=time.monotonic()
    read=lambda p:json.loads(p.read_text())
    reg=read(RUN/'registration.json')
    out=read(RUN/'result.json')
    for name,h in reg['input_and_code_sha256'].items():
        assert sha(ROOT/name)==h,name
    with np.load(RUN/'endpoint_arrays.npz') as z:
        feature=z['feature'].copy();score=z['score'].reshape(-1,5)
        original=z['original'].reshape(-1,5);effective=z['effective'].reshape(-1,5)
        ids=z['indices'].copy();wrong=z['wrong'].copy();trace=z['objective_trace'].copy()
    assert sha(RUN/'endpoint_arrays.npz')==out['endpoint_arrays_sha256']
    assert len(trace)==512 and np.isfinite(trace).all()
    norm_error=float(np.abs(np.linalg.norm(feature,axis=1)-1).max())
    assert norm_error<1e-12
    kl=[];cond=[];errors=[];copied=correct=0
    for j,sc in enumerate(score.tolist()):
        yy=(j%25)//5
        mean=math.fsum(sc)/5
        logits=[8*(v-mean) for v in sc]
        top=max(logits)
        ld=top+math.log(math.fsum(math.exp(v-top) for v in logits))
        lp=[v-ld for v in logits]
        kl.append(math.fsum(float(m)*(math.log(float(m))-v) for m,v in zip(effective[j],lp)))
        errors.append(max(abs(math.exp(v)-float(m)) for m,v in zip(effective[j],lp)))
        pred=max(range(5),key=lambda c:logits[c])
        correct+=int(pred==yy)
        if bool(wrong[j]):
            rest=[c for c in range(5) if c!=yy]
            den=math.fsum(float(original[j,c]) for c in rest)
            tt=max(logits[c] for c in rest)
            rld=tt+math.log(math.fsum(math.exp(logits[c]-tt) for c in rest))
            cond.append(math.fsum((float(original[j,c])/den)*(math.log(float(original[j,c])/den)-logits[c]+rld) for c in rest))
            copied+=int(pred==int(original[j].argmax()))
    assert len(cond)==382 and copied==0 and correct==12800
    assert abs(math.fsum(cond)/382-out['endpoint']['original_conditional_KL_on_teacher_errors'])<1e-11
    assert abs(math.fsum(kl)/12800-out['endpoint']['mean_effective_target_KL'])<1e-12
    assert abs(max(errors)-out['endpoint']['maximum_absolute_probability_error'])<1e-12
    fit=out['endpoint']['original_conditional_KL_on_teacher_errors']
    before=out['before']['original_conditional_KL_on_teacher_errors']
    elapsed=time.monotonic()-started
    assert elapsed+out['resources']['CPU_wall_seconds']<240
    result=dict(status='independently_scalar_verified',UTC=datetime.now(timezone.utc).isoformat(),
                run=str(RUN.relative_to(ROOT)),curator_sha256=sha(Path(__file__).resolve()),
                result_sha256=sha(RUN/'result.json'),endpoint_arrays_sha256=sha(RUN/'endpoint_arrays.npz'),
                all_registered_input_code_hashes_passed=True,scalar_full_probability_rows=12800,
                scalar_teacher_error_conditional_rows=382,copied_teacher_errors=copied,
                source_training_correct=correct,maximum_unit_norm_error=norm_error,
                original_conditional_KL_relative_reduction=1-fit/before,
                effective_target_KL_quantiles=np.quantile(kl,[0,.5,.9,.99,1]).tolist(),
                teacher_error_conditional_KL_quantiles=np.quantile(cond,[0,.5,.9,.99,1]).tolist(),
                CPU_curation_seconds=elapsed,GPU_seconds=0,no_new_encoder_or_target_fits=True,
                strong_approximate_witness=out['strong_approximate_witness'],
                exact_feasibility_proved=False,new_image_classification_gain=False)
    with (RUN/'curation.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))


if __name__=='__main__':main()
