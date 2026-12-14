"""Independent scalar source metrics and frequency-weighted bootstrap replay."""
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261024T212840_032004Z_source_function_context_transfer'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();read=lambda p:json.loads(p.read_text())
    reg=read(RUN/'registration.json');result=read(RUN/'result.json')
    for p,h in reg['input_and_code_sha256'].items():assert sha(ROOT/p)==h,p
    assert sha(RUN/'frozen_context_arrays.npz')==read(RUN/'scores_and_targets_frozen_before_summaries.json')['sha256']
    counted=0;replayed={}
    with np.load(RUN/'frozen_context_arrays.npz') as arrays:
        for cohort,size in [('seen',32),('source_new_context',32),('novel_class',16)]:
            q=arrays[cohort+'__q'];m=arrays[cohort+'__m'];ids=arrays[cohort+'__query_images']
            wrong=q.argmax(1)!=np.tile(np.arange(5).repeat(5),len(q)//25)
            kls={};goods={}
            for arm in ['identity','keep','shuffle','CE']:
                conditional=[];full=[];good=[];copied=0
                for j,sc in enumerate(arrays[cohort+'__'+arm].tolist()):
                    yy=(j%25)//5;mean=math.fsum(sc)/5;z=[8*(v-mean) for v in sc]
                    top=max(z);ld=top+math.log(math.fsum(math.exp(v-top) for v in z));lp=[v-ld for v in z]
                    rest=[c for c in range(5) if c!=yy];den=math.fsum(float(q[j,c]) for c in rest)
                    rr=[float(q[j,c])/den for c in rest];top=max(z[c] for c in rest)
                    rd=top+math.log(math.fsum(math.exp(z[c]-top) for c in rest))
                    conditional.append(math.fsum(r*(math.log(r)-z[c]+rd) for r,c in zip(rr,rest)))
                    full.append(math.fsum(float(mm)*(math.log(float(mm))-v) for mm,v in zip(m[j],lp)))
                    pred=max(range(5),key=lambda c:z[c]);good.append(pred==yy)
                    if wrong[j]:copied+=int(pred==int(q[j].argmax()))
                conditional=np.array(conditional);good=np.array(good);counted+=len(q)
                ref=result['summaries'][cohort]['methods'][arm]
                assert abs(float(conditional[wrong].mean())-ref['original_conditional_KL_on_teacher_errors'])<1e-11
                assert abs(math.fsum(full)/len(q)-ref['mean_effective_target_KL'])<1e-11
                assert abs(100*sum(good.tolist())/len(q)-ref['accuracy_percent'])<1e-12
                assert copied==ref['copied_teacher_errors']
                kls[arm]=conditional;goods[arm]=good
            # Frequency matrices independently replay all4000ratio-bootstrap draws.
            nimage=(int(ids.max())//size+1)*size
            perwrong=np.zeros(nimage);percount=np.zeros(nimage);perkl=np.zeros(nimage)
            for j,image in enumerate(ids.tolist()):
                percount[image]+=1;perwrong[image]+=int(wrong[j])
                if wrong[j]:perkl[image]+=kls['identity'][j]-kls['keep'][j]
            num=np.zeros(4000);den=np.zeros(4000);accden=np.zeros(4000)
            rng=np.random.default_rng(20261109)
            for c in range(nimage//size):
                draws=rng.integers(0,size,size=(4000,size))
                freq=np.zeros((4000,size),dtype=np.int32)
                np.add.at(freq,(np.arange(4000)[:,None],draws),1)
                sl=slice(c*size,(c+1)*size)
                num+=freq@perkl[sl];den+=freq@perwrong[sl];accden+=freq@percount[sl]
            assert np.all(den>0) and np.all(accden>0)
            ci=np.quantile(num/den,[.025,.975])
            ref=result['conditional_query_image_bootstrap'][cohort]['identity_minus_keep_conditional_KL']['CI95']
            np.testing.assert_allclose(ci,ref,atol=1e-12,rtol=0)
            replayed[cohort]=dict(teacher_errors=int(wrong.sum()),conditional_KL_gain_CI95=ci.tolist(),ratio_bootstrap_draws=4000)
    assert counted==73600
    elapsed=time.monotonic()-start;assert elapsed+result['resources']['CPU_wall_seconds']<240
    out=dict(status='independently_curated',UTC=datetime.now(timezone.utc).isoformat(),run=str(RUN.relative_to(ROOT)),
        all_registered_hashes_passed=True,frozen_arrays_hash_passed=True,scalar_method_query_metrics=counted,
        frequency_bootstrap_replays=replayed,CPU_curation_seconds=elapsed,GPU_seconds=0,
        curator_sha256=sha(Path(__file__).resolve()),result_sha256=sha(RUN/'result.json'),new_fits=0,new_target_fits=0)
    with (RUN/'curation.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(out))


if __name__=='__main__':main()
