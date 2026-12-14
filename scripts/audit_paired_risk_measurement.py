"""Independent count, finite-assignment histogram and FFT-convolution audit."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def normalized(v):
    v=np.asarray(v,float)
    mean=np.sum(v)/5
    w=v-mean
    return w/np.sqrt(np.dot(w,w))


def moments(w):
    # Explicit ordered-distinct image products, independent of the main covariance formula.
    mu,var=0.,0.
    for c in range(5):
        v=w[:,c].astype(float);m=v.mean(1).sum()
        second=(v*v).mean(1).sum()
        for f in range(5):
            for g in range(5):
                if f!=g:second+=(v[f].sum()*v[g].sum()-np.dot(v[f],v[g]))/(15*14)
        mu+=m;var+=second-m*m
    return float(mu),float(var)


def main():
    start=time.monotonic();run=ROOT/sys.argv[1]
    reg=read(run/'registration.json');cfg=reg['config'];summary=read(run/'summary.json')
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('audit CPU cap')))
    signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_wall_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert reg['input_hashes']=={p:sha(ROOT/p) for p in reg['input_hashes']}
    assert reg['source_hashes']=={p:sha(ROOT/p) for p in reg['source_hashes']}
    assert read(run/'predictions_frozen_before_truth_join.json')['predictions_sha256']==sha(run/'predictions.npz')
    nr=ROOT/cfg['native_run'];tr=ROOT/cfg['teacher_run'];fs=ROOT/cfg['fold_source']
    tasks=read(fs/'tasks.json');rec={(r['task_id'],r['fold']):r for r in read(nr/'records.json')}
    for oldname in cfg['older_query_runs']:
        old=ROOT/oldname
        assert sha(old/'images.json')==sha(fs/'images.json')
        meta=read(old/'metadata.json')
        if 'within5shot' in oldname:
            assert meta['parent_hashes'][str(fs/'full_conditions.jsonl')]==sha(fs/'full_conditions.jsonl')
        else:
            oldrec=[json.loads(x) for x in (old/'full_models.jsonl').read_text().splitlines()]
            for r in oldrec:
                assert r['source_adapters_sha256']==rec[r['task_id'],r['fold']]['parent_adapters_sha256']
                assert sha(old/r['output'])==r['output_sha256']
    first4=np.fromiter(itertools.chain.from_iterable(itertools.permutations(range(15),4)),dtype=np.uint8).reshape(-1,4)
    used=np.zeros((len(first4),15),bool)
    np.put_along_axis(used,first4,True,axis=1)
    remaining=np.where(~used)[1].reshape(len(first4),11)
    choices=np.column_stack([np.repeat(first4,11,axis=0),remaining.ravel()])
    assert choices.shape==(360360,5)
    max_hist=0;max_fft=0.;max_moment=0.;cells_checked=0;cache_checked=0
    permutations=np.array(list(itertools.permutations(range(5))))
    y=np.repeat(np.arange(5),15)
    with np.load(nr/'native_score_bank.npz') as ns,np.load(tr/'profiles_and_scores.npz') as ts,np.load(run/'outputs.npz') as out,np.load(run/'predictions.npz') as frozen:
        for row in summary['episodes']:
            tid=row['task_id'];n=ns[tid+'__native4_query'];t=ts[tid+'__teacher_logits'][:,25:]
            a=n.argmax(-1);te=t.argmax(-1);fc=np.zeros((5,5),int);b=np.zeros((5,5,75),int)
            for h in range(5):
                for f in range(5):
                    for i in range(75):b[h,f,i]=np.argmax(normalized(n[h,i])+normalized(t[f,i]))
                    aa=a[h]==y;tt=te[f]==y;bb=b[h,f]==y
                    expected=dict(n=75,native_correct=int(aa.sum()),teacher_correct=int(tt.sum()),fusion_correct=int(bb.sum()),
                        rescues=int((~aa & bb).sum()),breaks=int((aa & ~bb).sum()),native_wrong_teacher_right=int((~aa & tt).sum()),
                        native_right_teacher_wrong=int((aa & ~tt).sum()),both_wrong=int((~aa & ~tt).sum()),
                        both_wrong_fusion_correct=int((~aa & ~tt & bb).sum()),both_correct_fusion_wrong=int((aa & tt & ~bb).sum()))
                    assert expected==row['cell_counts'][h][f]
                    fc[h,f]=int(bb.sum());cells_checked+=1
            np.testing.assert_array_equal(b,out[tid+'__pair_predictions'])
            for suffix,arr in [('pair_predictions',b),('native_predictions',a),('teacher_predictions',te)]:
                np.testing.assert_array_equal(frozen[tid+'__'+suffix],arr)
            pc=np.array([sum(fc[h,p[h]] for h in range(5)) for p in permutations])
            np.testing.assert_array_equal(pc,out[tid+'__permutation_correct'])
            assert int(fc.trace())==row['coupling']['diagonal_fusion_correct']
            assert abs(pc.mean()-row['coupling']['all_pairing_expected_fusion_correct'])<1e-12
            aa=(a==y).astype(int).reshape(5,5,15)
            dd=(b[np.arange(5),np.arange(5)]==y).astype(int).reshape(5,5,15)-aa
            product=np.ones((26,26),complex)
            for c in range(5):
                av=np.zeros(len(choices),int);dv=np.zeros_like(av)
                for f in range(5):
                    av+=aa[f,c,choices[:,f]];dv+=dd[f,c,choices[:,f]]
                hist=np.zeros((6,11),np.int64);np.add.at(hist,(av,dv+5),1)
                max_hist=max(max_hist,int(np.max(np.abs(hist-out[tid+'__audit_class_histograms'][c]))))
                product*=np.fft.rfft2(hist/360360,s=(26,51))
            independent=np.fft.irfft2(product,s=(26,51))
            max_fft=max(max_fft,float(np.max(np.abs(independent-out[tid+'__audit_joint']))))
            for name,w in [('native',aa),('gain',dd),('fusion',aa+dd)]:
                mean,var=moments(w);saved=row['audit_moments'][name]
                max_moment=max(max_moment,abs(mean-saved['expected_count']),abs(var-saved['variance_count']))
                np.testing.assert_allclose([mean,var],[saved['expected_count'],saved['variance_count']],atol=1e-10,rtol=0)
            joint=out[tid+'__audit_joint'];dg=np.arange(-25,26)
            ref=row['audit_reference'];dm=joint.sum(0);sd=ref['support_fusion_gain_count'];sa=ref['support_native_correct']
            for key,value in [('reference_mass_gain_at_or_below_observed',dm[dg<=sd].sum()),
                              ('reference_mass_gain_at_or_above_observed',dm[dg>=sd].sum()),
                              ('reference_mass_native_at_or_above_observed',joint[sa:,:].sum()),
                              ('reference_mass_gain_opposite_sign',dm[dg*row['audit_moments']['gain']['expected_count']<0].sum()),
                              ('reference_mass_zero_gain',dm[dg==0].sum())]:
                assert abs(ref[key]-value)<1e-12
        for r in summary['cache_inventory']:
            old=ROOT/r['old_run'];tid=r['task_id'];f=r['fold'];k='query_logits' if 'support_subbagging' in r['old_run'] else 'query_native'
            with np.load(old/'full_outputs'/f'{tid}_fold{f}.npz') as z:oldscore=z[k].astype(float)
            new=ns[tid+'__native4_query'][f];t=ts[tid+'__teacher_logits'][f,25:]
            op=np.array([np.argmax(normalized(v)+normalized(w)) for v,w in zip(oldscore,t)])
            np_=out[tid+'__pair_predictions'][f,f]
            assert int((op!=np_).sum())==r['fusion_prediction_changes']
            assert int((oldscore.argmax(-1)!=new.argmax(-1)).sum())==r['native_prediction_changes']
            for name,val in [('old_native_correct',(oldscore.argmax(-1)==y).sum()),('new_native_correct',(new.argmax(-1)==y).sum()),
                             ('old_fusion_correct',(op==y).sum()),('new_fusion_correct',(np_==y).sum())]:assert int(val)==r[name]
            assert abs(np.max(np.abs(oldscore-new))-r['score_max_absolute_error'])<1e-12
            cache_checked+=1
    assert max_hist==0 and max_fft<1e-12 and max_moment<1e-10 and cells_checked==200 and cache_checked==64
    hwm=int(next(s.split()[1] for s in Path('/proc/self/status').read_text().splitlines() if s.startswith('VmHWM:')))*1024
    assert hwm<=cfg['budget']['host_memory_MiB']*1024**2
    report=dict(status='passed',command=[sys.executable,*sys.argv],source_sha256=sha(Path(__file__)),summary_sha256=sha(run/'summary.json'),
        outputs_sha256=sha(run/'outputs.npz'),input_hashes_verified=len(reg['input_hashes']),
        fixed_pair_cells_verified=cells_checked,permutations_verified=960,exact_class_histograms_verified=40,
        cache_comparisons_verified=cache_checked,class_integer_histogram_max_error=max_hist,independent_FFT_convolution_max_error=max_fft,
        explicit_distinct_pair_moment_max_error=max_moment,checkpoint_provenance_and_input_identity_verified=True,
        CPU_wall_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm,GPU_seconds=0,new_fits=0,independent_confirmation=False)
    (run/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
