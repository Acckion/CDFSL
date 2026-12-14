"""Independent SVD/cache and complete count audit for source teacher coverage."""
import sys
import time
from pathlib import Path
import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha, timer
from teacher_reference_span import hwm


def softmax(x):
    p=np.exp(x-x.max(-1,keepdims=True));return p/p.sum(-1,keepdims=True)


def normalized(x):
    x=x-x.mean(-1,keepdims=True);return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def svd_readout(x,idx):
    x=np.asarray(x,float);x=x/np.linalg.norm(x,axis=1,keepdims=True)
    mu=x[idx].mean(0);c=x[idx]-mu;u,s,vh=np.linalg.svd(c,full_matrices=False)
    w=vh.T@((s/(s*s+.8*np.mean(np.sum(c*c,1))))[:,None]*(u.T@(np.eye(5)[idx//5]-.2)))
    return .8+4*(x-mu)@w


def check_counts(a,b,y,saved):
    v={k:int(x.sum()) for k,x in dict(base_correct=a==y,fusion_correct=b==y,changes=a!=b,
        rescues=(a!=y)&(b==y),breaks=(a==y)&(b!=y),outside_pair=(a!=b)&(a!=y)&(b!=y)).items()}
    assert all(saved[k]==n for k,n in v.items())
    assert len(y)==saved['scored_records']
    assert v['changes']==v['rescues']+v['breaks']+v['outside_pair']
    assert v['fusion_correct']-v['base_correct']==v['rescues']-v['breaks']


def main():
    start=time.monotonic();run=Path(sys.argv[1]);reg=read(run/'registration.json');cfg=reg['config']
    timer(cfg['budget']['CPU_audit_seconds']);result=read(run/'summary.json')
    write(run/'audit_registration.json',dict(command=[sys.executable,*sys.argv],summary_sha256=sha(run/'summary.json'),
        auditor_sha256=sha(__file__),scope='16SVDfunctions,all448profiles/counts,96uniformendpointarrays,source/target ranges'))
    assert read(run/'smoke.json')['status']=='passed'
    for p,s in reg['source_hashes'].items():assert sha(run/'source'/Path(p).name)==s
    if (run/'recovery_registration.json').exists():
        recovery=read(run/'recovery_registration.json')
        for p,s in recovery['source_hashes'].items():assert sha(p)==sha(run/'recovery_source'/Path(p).name)==s
    else:
        for p,s in reg['source_hashes'].items():assert sha(p)==s
    for p,s in reg['input_hashes'].items():assert sha(p)==s
    assert sha(run/'scores.npz')==result['scores_sha256']==read(run/'scores_frozen_before_source_query_outcomes.json')['scores_sha256']
    pr=ROOT/cfg['paired_tasks_run'];tasks=read(pr/'tasks.json');tt={t['task_id']:t for t in tasks}
    with np.load(ROOT/cfg['qwen_run']/'source_qwen_features.npz',allow_pickle=False) as z:v={k:z[k] for k in z.files}
    with np.load(ROOT/cfg['source_features_run']/'source_features.npz',allow_pickle=False) as z:x={k:z[k] for k in ['train_X','validation_X']}
    with np.load(run/'scores.npz',allow_pickle=False) as z:bank={k:z[k] for k in z.files}
    maxerr=0.;nt=nf=0
    selected=[t for split in ['train','validation'] for t in [t for t in tasks if t['split']==split][:4]]
    for t in selected:
        for mode in ['uniform','similar']:
            rows=np.array(t[mode]['rows']);key=t['task_id']+'__'+mode
            for name,mat in [('teacher',v[t['split']+'_V'][rows]),('frozen',x[t['split']+'_X'][rows])]:
                for f in range(5):
                    idx=np.flatnonzero(np.arange(25)%5!=f)
                    e=float(np.max(np.abs(svd_readout(mat,idx)-bank[key+'__'+name][f])))
                    assert e<1e-10;maxerr=max(maxerr,e)
                    if name=='teacher':nt+=1
                    else:nf+=1
            e=float(np.max(np.abs(svd_readout(x[t['split']+'_X'][rows],np.arange(25))-bank[key+'__full'])))
            assert e<1e-10;maxerr=max(maxerr,e);nf+=1
    assert nt==80 and nf==96
    expected_pairs={}
    sourcevalue=read(ROOT/cfg['source_value_result']);vr=ROOT/sourcevalue['run']
    with np.load(vr/'predictions.npz',allow_pickle=False) as z:
        for t in tasks:
            if t['split']=='validation':expected_pairs[t['task_id']]=(z[t['task_id']+'__A'],z[t['task_id']+'__B'])
    for r in result['episodes']:
        key=r['task_id']+'__'+r['mode'];t=tt[r['task_id']];q=bank[key+'__teacher'];b=bank[key+'__frozen'];full=bank[key+'__full']
        rows=np.arange(25);hq=q[rows%5,rows];hb=b[rows%5,rows];truth=np.repeat(np.arange(5),5)
        tp=softmax(q).mean(0);a=full.argmax(-1);f=(normalized(full)+normalized(np.log(tp))).argmax(-1)
        assert abs(r['teacher_OOF_accuracy']-(hq.argmax(1)==truth).mean())<1e-12
        assert abs(r['frozen_OOF_accuracy']-(hb.argmax(1)==truth).mean())<1e-12
        assert abs(r['teacher_query_accuracy']-(tp[25:].argmax(1)==truth).mean())<1e-12
        assert abs(r['teacher_mean_head_query_accuracy']-(q[:,25:].argmax(-1)==truth[None]).mean())<1e-12
        check_counts(a[25:],f[25:],truth,r['full_query'])
        fc=t[r['mode']]['focal_local'];ii=np.arange(25+fc*5,30+fc*5)
        check_counts(a[ii],f[ii],np.full(5,fc),r['focal_query'])
        assert abs(r['focal_teacher_accuracy']-(tp[ii].argmax(1)==fc).mean())<1e-12
        assert abs(r['focal_fusion_gain']-r['focal_query']['gain'])<1e-12
        check_counts(hb.argmax(1),(normalized(hb)+normalized(hq)).argmax(1),truth,r['OOF_fusion'])
        if r['split']=='validation' and r['mode']=='uniform':
            np.testing.assert_array_equal(a[25:],expected_pairs[r['task_id']][0]);np.testing.assert_array_equal(f[25:],expected_pairs[r['task_id']][1])
    profiles=read(result['target_support_profile_source'])
    for split in ['train','validation']:
        for mode in ['uniform','similar']:
            rr=[r for r in result['episodes'] if r['split']==split and r['mode']==mode]
            z=np.array([r['teacher_OOF_accuracy'] for r in rr]);saved=result['aggregate'][split]['modes'][mode]
            assert saved['tasks']==len(rr) and saved['teacher_OOF_min']==min(z)
            assert abs(saved['teacher_OOF_mean']-z.mean())<1e-12
            for name in ['full_query','focal_query','OOF_fusion']:
                for k in ['scored_records','base_correct','fusion_correct','changes','rescues','breaks','outside_pair']:
                    assert sum(r[name][k] for r in rr)==saved[name][k]
            for d in cfg['datasets']:
                assert saved['target_support_profiles_below_source_min'][d]==sum(p['dataset']==d and p['profiles']['teacher_accuracy']<z.min()-1e-12 for p in profiles.values())
    assert reg['target_query_outcomes_read']==result['target_query_outcomes_read']==False
    write(run/'audit.json',dict(status='passed',SVD_max_error=maxerr,teacher_SVD_heads=nt,frozen_SVD_heads=nf,
        function_paths_replayed=len(result['episodes']),uniform_validation_pair_arrays_bitexact=96,
        all_source_and_input_hashes_verified=True,target_only_support_profiles=True,
        CPU_wall_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm()))
    print(read(run/'audit.json'))


if __name__=='__main__':main()
