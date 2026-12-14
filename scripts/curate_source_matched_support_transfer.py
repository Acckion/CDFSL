"""Independent same-query checks, scalar KL and weighted paired bootstrap."""
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261024T213638_436029Z_source_matched_support_transfer'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();read=lambda p:json.loads(p.read_text());r=read(RUN/'result.json');reg=read(RUN/'registration.json')
    previous=read(ROOT/reg['config']['context_diagnostic']/'registration.json')
    for p,h in reg['input_and_code_sha256'].items():
        assert sha(ROOT/p)==h,p
        if p in previous['input_and_code_sha256']:assert h==previous['input_and_code_sha256'][p],p
    assert sha(RUN/'frozen_arrays.npz')==read(RUN/'scores_frozen_before_summaries.json')['sha256']
    assert sha(RUN/'matched_assignments.npz')==read(RUN/'assignments_frozen_before_outputs.json')['sha256']
    with np.load(RUN/'matched_assignments.npz') as z:old=z['original'];new=z['replaced'];classes=z['classes']
    np.testing.assert_array_equal(old[:,25:],new[:,25:]);assert len(old)==512
    for a,b,cls in zip(old.tolist(),new.tolist(),classes.tolist()):
        assert not set(b[:25])&set(a) and len(set(b))==50
        assert [x//32 for x in a]==[x//32 for x in b]
    kl={};truth=np.tile(np.arange(5).repeat(5),512);counted=0
    with np.load(RUN/'frozen_arrays.npz') as z:
        wrong=z['original__q'].argmax(1)!=truth;assert wrong.sum()==382
        for condition in ['original','replaced']:
            q=z[condition+'__q'];m=z[condition+'__m'];kl[condition]={}
            for arm in ['identity','keep','shuffle','CE']:
                cc=[];full=[];correct=0
                for j,scores in enumerate(z[condition+'__'+arm].tolist()):
                    yy=int(truth[j]);mean=math.fsum(scores)/5;logits=[8*(v-mean) for v in scores]
                    rest=[c for c in range(5) if c!=yy];den=math.fsum(float(q[j,c]) for c in rest)
                    top=max(logits[c] for c in rest);ld=top+math.log(math.fsum(math.exp(logits[c]-top) for c in rest))
                    cc.append(math.fsum((float(q[j,c])/den)*(math.log(float(q[j,c])/den)-logits[c]+ld) for c in rest))
                    top=max(logits);la=top+math.log(math.fsum(math.exp(v-top) for v in logits))
                    full.append(math.fsum(float(mm)*(math.log(float(mm))-v+la) for mm,v in zip(m[j],logits)))
                    correct+=int(max(range(5),key=lambda c:logits[c])==yy)
                cc=np.array(cc);kl[condition][arm]=cc;counted+=len(q)
                ref=r['summaries'][condition]
                assert abs(float(cc[wrong].mean())-ref['fixed_original_teacher_error_stratum'][arm]['conditional_KL'])<1e-11
                assert abs(math.fsum(full)/12800-ref['methods'][arm]['mean_effective_target_KL'])<1e-11
                assert abs(100*correct/12800-ref['methods'][arm]['accuracy_percent'])<1e-12
    gain={c:kl[c]['identity']-kl[c]['keep'] for c in kl};effect=gain['replaced']-gain['original']
    image=old[:,25:].reshape(-1);num=np.zeros(2048);den=np.zeros(2048)
    for j in np.flatnonzero(wrong):num[image[j]]+=effect[j];den[image[j]]+=1
    rng=np.random.default_rng(20261111);bn=np.zeros(4000);bd=np.zeros(4000)
    for c in range(64):
        draw=rng.integers(0,32,(4000,32));freq=np.zeros((4000,32),dtype=np.int32)
        np.add.at(freq,(np.arange(4000)[:,None],draw),1);sl=slice(32*c,32*(c+1))
        bn+=freq@num[sl];bd+=freq@den[sl]
    assert np.all(bd>0);ci=np.quantile(bn/bd,[.025,.975])
    np.testing.assert_allclose(ci,r['paired_effect']['conditional_query_image_CI95'],atol=1e-12,rtol=0)
    assert ci[1]<-reg['config']['protocol']['material_loss_margin_nats']
    assert counted==102400 and r['resources']['peak_RSS_bytes']<3*1024**3
    elapsed=time.monotonic()-start;assert elapsed+r['resources']['CPU_wall_seconds']<180
    out=dict(status='independently_curated',UTC=datetime.now(timezone.utc).isoformat(),run=str(RUN.relative_to(ROOT)),
        all_registered_and_overlapping_parent_hashes_passed=True,all_classes_and_query_images_exact=True,
        all512replacement_support_sets_disjoint=True,scalar_method_query_metrics=counted,frequency_bootstrap_draws=4000,
        effect_CI95=ci.tolist(),fraction_of_original_improvement_retained=float(gain['replaced'][wrong].mean()/gain['original'][wrong].mean()),
        CPU_curation_seconds=elapsed,GPU_seconds=0,result_sha256=sha(RUN/'result.json'),curator_sha256=sha(Path(__file__).resolve()),
        new_fits=0,new_target_fits=0)
    with (RUN/'curation.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(out))


if __name__=='__main__':main()
