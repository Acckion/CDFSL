"""Alternate plane-coefficient construction and primal-SVD null readout audit."""
import time
import numpy as np
from source_visual_relation_kd import ROOT,read,write,sha,timer
from audit_source_kd_teacher_origin import primal


def alternate(x,r,s):
    values=[np.asarray(v,dtype=np.float64) for v in [x,r,s]]
    x,r,s=[v/np.sqrt(np.einsum('nd,nd->n',v,v))[:,None] for v in values]
    cr=np.clip(np.einsum('nd,nd->n',x,r),-1,1);cs=np.clip(np.einsum('nd,nd->n',x,s),-1,1)
    ar=np.arccos(cr);asf=np.arccos(cs)
    assert np.all(np.sin(asf)>1e-12)
    coefficient=np.sin(ar)/np.sin(asf)
    n=(np.cos(ar)-coefficient*cs)[:,None]*x+coefficient[:,None]*s
    norm_error=float(np.max(np.abs(np.einsum('nd,nd->n',n,n)-1)))
    displacement_error=float(np.max(np.abs(np.square(n-x).sum(1)-np.square(r-x).sum(1))))
    assert max(norm_error,displacement_error)<1e-10
    return n,max(norm_error,displacement_error)


def main():
    timer(180);start=time.monotonic()
    run=ROOT/'experiments/runs/20261023T045809_125768Z_source_visual_relation_kd';result=read(run/'displacement_null.json');cfg=result['config']
    parent=read(run/'registration.json')['config'];source=ROOT/cfg['source_teacher_run']
    with np.load(ROOT/parent['source_run']/'source_features.npz') as z:base={sp:z[sp+'_X'].copy() for sp in ['train','validation']}
    arms={}
    for arm in ['real','shuffle']:
        with np.load(run/f'source_{arm}_features.npz') as z:arms[arm]={sp:z[sp].copy() for sp in base}
    with np.load(run/'displacement_null_predictions.npz') as z:archive={k:z[k].copy() for k in z.files}
    max_error=0.0;null={}
    for split in base:
        null[split],error=alternate(base[split],arms['real'][split],arms['shuffle'][split]);max_error=max(max_error,error)
    source_rows={r['task_id']:r for r in result['source_rows']};source_truth=np.repeat(np.arange(5),5)
    for task in read(source/'tasks.json'):
        pred=primal(null[task['split']][task['assignments']['rows']])[25:].argmax(1)
        assert np.array_equal(pred,archive['source__'+task['task_id']])
        assert sum(int(p==y) for p,y in zip(pred,source_truth))==sum(c['correct']['N'] for c in source_rows[task['task_id']]['cells'].values())
    records={(r['task_id'],r['condition']):r for r in read(run/'target_records.json')}
    target_rows={r['task_id']:r for r in result['target_rows']};truth=np.repeat(np.arange(5),15)
    for task in read(run/'tasks.json'):
        with np.load(task['cached']['output']) as z:x=z['frozen_F'].copy()
        values={}
        for arm in ['real','shuffle']:
            record=records[task['task_id'],arm];p=run/record['output'];assert sha(p)==record['output_sha256']
            with np.load(p) as z:values[arm]=z['frozen_features'].copy()
        n,error=alternate(x,values['real'],values['shuffle']);max_error=max(max_error,error)
        pred=primal(n)[25:].argmax(1)
        assert np.array_equal(pred,archive['target__'+task['task_id']])
        assert sum(int(a==b) for a,b in zip(pred,truth))==target_rows[task['task_id']]['counts']['N']
    domains=parent['datasets'];tasks=read(run/'tasks.json');draws=np.random.default_rng(20261027).integers(0,20,size=(4000,4,20))
    for name,control in [('null_minus_real','K'),('null_minus_baseline','F'),('null_minus_shuffle','SF')]:
        values=[[target_rows[t['task_id']]['counts']['N']-target_rows[t['task_id']]['counts'][control] for t in tasks if t['dataset']==d] for d in domains]
        bootstrap=[]
        for draw in draws:
            total=sum(values[di][int(i)] for di in range(4) for i in draw[di])
            bootstrap.append(total/60)
        ci=np.quantile(bootstrap,[.025,.975]);assert np.max(np.abs(ci-result['target_contrasts'][name]['descriptive_CI95_pp']))<1e-10
    audit=dict(status='passed_alternate_plane_primal_SVD_and_bootstrap_audit',source_tasks=224,target_tasks=80,
               fixed_ridge_audit_replays=304,alternate_invariant_max_error=max_error,all304predictions_bitexact=True,
               three_contrast_intervals_replayed=True,result_sha256=sha(run/'displacement_null.json'),script_sha256=sha(__file__),
               CPU_seconds=time.monotonic()-start,GPU_seconds=0,new_neural_fits=0,new_method_claim=False,goal_complete=False)
    write(run/'displacement_null_audit.json',audit);print(audit)


if __name__=='__main__':main()
