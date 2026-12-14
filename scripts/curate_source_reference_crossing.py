"""Independent raw-score scalar KL and linear-contrast bootstrap verification."""
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261024T221651_372094Z_source_reference_crossing'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def logcond(row,j):
    yy=(j%25)//5;rest=[c for c in range(5) if c!=yy]
    zz=[8*float(row[c]) for c in rest];top=max(zz)
    den=top+math.log(math.fsum(math.exp(v-top) for v in zz))
    return [v-den for v in zz]


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();read=lambda p:json.loads(p.read_text());reg=read(RUN/'registration.json');r=read(RUN/'result.json');cfg=reg['config']
    for p,h in reg['input_and_code_sha256'].items():assert sha(ROOT/p)==h,p
    assert sha(RUN/'crossed_arrays.npz')==read(RUN/'crossed_arrays_frozen_before_summaries.json')['sha256']
    sr=ROOT/cfg['source_scope_run'];mr=ROOT/cfg['matrix_run'];hr=ROOT/cfg['matched_support_run']
    with np.load(sr/'scores.npz') as z:actual={f:{n:z[f+'__'+n].copy() for n in ['original','raw_ce_kd_real','raw_ce_labels','raw_ce_kd_relation_preserving_repair']} for f in ['original_support','replaced_support']}
    with np.load(mr/'source_scores.npz') as z:matrix={f:{n:z[f+'__'+n].reshape(-1,5).copy() for n in ['identity','fixed_keep','resampled_keep']} for f in ['seen','held']}
    R='raw_ce_kd_real';K='raw_ce_kd_relation_preserving_repair';CE='raw_ce_labels'
    pairs={
      'actual_R_vs_original':([actual[f][R] for f in actual],[actual[f]['original'] for f in actual]),
      'actual_Keep_vs_CE':([actual[f][K] for f in actual],[actual[f][CE] for f in actual]),
      'actual_Keep_vs_original':([actual[f][K] for f in actual],[actual[f]['original'] for f in actual]),
      'matrix_fixedKeep_vs_identity':([matrix[f]['fixed_keep'] for f in matrix],[matrix[f]['identity'] for f in matrix]),
      'matrix_resampledKeep_vs_identity':([matrix[f]['resampled_keep'] for f in matrix],[matrix[f]['identity'] for f in matrix])}
    with np.load(RUN/'crossed_arrays.npz') as z:
        ids=z['query_images'].copy();wrong=z['wrong'].copy();rr=[z['r0'].copy(),z['r1'].copy()]
        stored={name:z[name+'__grid'].copy() for name in pairs}
    assert wrong.sum()==382
    with np.load(hr/'frozen_arrays.npz') as z:
        for i,key in enumerate(['original__q','replaced__q']):
            q=z[key];yy=np.tile(np.arange(5).repeat(5),512);mask=np.eye(5)[yy].astype(bool)
            rest=q[~mask].reshape(-1,4);rest/=rest.sum(1,keepdims=True);np.testing.assert_allclose(rest,rr[i],atol=1e-14,rtol=0)
    grids={};scalar_cells=0
    for name,(methods,refs) in pairs.items():
        g=np.zeros((12800,4))
        for j in range(12800):
            for s in range(2):
                pm=logcond(methods[s][j],j);pb=logcond(refs[s][j],j)
                for t in range(2):
                    kl_b=math.fsum(float(v)*(math.log(float(v))-b) for v,b in zip(rr[t][j],pb))
                    kl_m=math.fsum(float(v)*(math.log(float(v))-a) for v,a in zip(rr[t][j],pm))
                    col=t+2*s;g[j,col]=kl_b-kl_m;scalar_cells+=1
        np.testing.assert_allclose(g,stored[name],atol=1e-12,rtol=0);grids[name]=g
    assert scalar_cells==256000
    coefficients={
       'T0_S0':[1,0,0,0],'T1_S0':[0,1,0,0],'T0_S1':[0,0,1,0],'T1_S1':[0,0,0,1],
       'teacher_change_at_S0':[-1,1,0,0],'teacher_change_at_S1':[0,0,-1,1],
       'student_change_at_T0':[-1,0,1,0],'student_change_at_T1':[0,-1,0,1],
       'interaction':[1,-1,-1,1],'symmetric_teacher_allocation':[-.5,.5,-.5,.5],
       'symmetric_student_allocation':[-.5,-.5,.5,.5],'matched_total_change':[-1,0,0,1]}
    masks={'original_teacher_errors':wrong,'all_queries':np.ones(12800,dtype=bool)}
    weights={};den={};boot={};bd={s:np.zeros(4000) for s in masks}
    for s,selected in masks.items():
        den[s]=np.bincount(ids,weights=selected,minlength=2048);weights[s]={};boot[s]={}
        for name,g in grids.items():
            weights[s][name]=np.stack([np.bincount(ids,weights=g[:,c]*selected,minlength=2048) for c in range(4)],axis=1)
            boot[s][name]=np.zeros((4000,4))
    rng=np.random.default_rng(20261115)
    for c in range(64):
        draw=rng.integers(0,32,(4000,32));freq=np.zeros((4000,32),dtype=np.int32)
        np.add.at(freq,(np.arange(4000)[:,None],draw),1);sl=slice(32*c,32*(c+1))
        for s in masks:
            bd[s]+=freq@den[s][sl]
            for name in grids:boot[s][name]+=freq@weights[s][name][sl]
    ci_count=0
    for s,selected in masks.items():
        for name,g in grids.items():
            samples=boot[s][name]/bd[s][:,None]
            for key,coef in coefficients.items():
                a=np.array(coef);v=g[selected].mean(0)@a;interval=np.quantile(samples@a,[.025,.975])
                ref=r['summary'][s][name][key]
                assert abs(v-ref['mean'])<1e-12
                np.testing.assert_allclose(interval,ref['conditional_query_image_CI95'],atol=1e-12,rtol=0);ci_count+=1
    elapsed=time.monotonic()-start;assert elapsed+r['resources']['CPU_wall_seconds']<90
    out=dict(status='independently_curated',UTC=datetime.now(timezone.utc).isoformat(),run=str(RUN.relative_to(ROOT)),
       all_registered_and_array_hashes_passed=True,scalar_raw_score_KL_difference_cells=scalar_cells,
       independent_linear_contrast_bootstrap_intervals=ci_count,draws_per_interval=4000,CPU_curation_seconds=elapsed,GPU_seconds=0,
       result_sha256=sha(RUN/'result.json'),curator_sha256=sha(Path(__file__).resolve()),new_fits=0,new_target_fits=0)
    with (RUN/'curation.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(out))


if __name__=='__main__':main()
