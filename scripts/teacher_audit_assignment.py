"""Posthoc audit-design control: one independent image per class per fixed fold."""
from datetime import datetime,timezone
import itertools
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

from paired_risk_measurement import ROOT,read,write,sha,finite_distribution


def main():
    begin=time.monotonic();run=ROOT/sys.argv[1];mode=sys.argv[2]
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('40second audit-design control cap')))
    signal.setitimer(signal.ITIMER_REAL,40)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if mode=='run':
        assert not (run/'audit_assignment_registration.json').exists()
        write(run/'audit_assignment_registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
            status='registered_before_assignment_distribution',source_sha256=sha(Path(__file__)),parent_summary_sha256=sha(run/'summary.json'),
            parent_predictions_sha256=sha(run/'predictions.npz'),posthoc=True,prior_outcomes_known=True,
            question='Does usingallfivefunctions onB/Cmeanresults conceal thevariationofthe original25-imageonefold/imageauditdesign?',
            design='Keep everyB/Cimage andallfivefunctions fixed; eachclass hasfiveimages assigned bijectively tofivefolds. Enumerateall120assignments/class andconvolvefiveclasshistograms. All16task/pools retained;never choose anassignmentfromlabels.',
            falsifier='Awideassignmentrange limits interpretingthe125rowmean as a typical25imageaudit. AconsistentmeanmismatchwithQisstillafinitepoolfinding,notCVbiasornovelty.',
            CPU_cap_seconds=40,new_fits=0,GPU_seconds=0,query_label_fitting=False,new_method_claim=False))
        permutations=np.array(list(itertools.permutations(range(5))),np.uint8)
        paths=[];bank={};sy=np.repeat(np.arange(5),5)
        with np.load(run/'predictions.npz') as z:
            for d in read(run/'prediction_descriptors.json'):
                if d['pool'] not in ['B','C']:continue
                key=d['key'];a=(z[key+'__native'].reshape(5,25)==sy).astype(np.int8).reshape(5,5,5)
                b=(z[key+'__fused'].reshape(5,25)==sy).astype(np.int8).reshape(5,5,5)
                joint,hist,moments=finite_distribution(a,b-a,permutations)
                bank[key+'__joint']=joint;bank[key+'__histograms']=hist
                mean=next(r['fusion_gain_pp'] for r in read(run/'summary.json')['paths'] if r['key']==key)
                np.testing.assert_allclose(moments['gain']['expected_percent'],mean,atol=1e-12,rtol=0)
                p=joint.sum(0);grid=np.arange(-25,26)
                paths.append(dict(**d,moments=moments,negative_gain_mass=float(p[grid<0].sum()),zero_gain_mass=float(p[grid==0].sum()),positive_gain_mass=float(p[grid>0].sum())))
        np.savez_compressed(run/'audit_assignment.npz',**bank)
        write(run/'audit_assignment.json',dict(status='completed_pending_independent_recount',paths=paths,CPU_seconds=time.monotonic()-begin,posthoc=True,new_fits=0,GPU_seconds=0,new_method_claim=False))
        print({r['key']:r['moments']['gain'] for r in paths if r['task_id']=='ISIC_ep01'},flush=True)
    elif mode=='audit':
        reg=read(run/'audit_assignment_registration.json');assert reg['source_sha256']==sha(Path(__file__))
        assert reg['parent_summary_sha256']==sha(run/'summary.json') and reg['parent_predictions_sha256']==sha(run/'predictions.npz')
        result=read(run/'audit_assignment.json');first4=np.array(list(itertools.permutations(range(5),4)))
        choices=np.column_stack([first4,10-first4.sum(1)]);y=np.repeat(np.arange(5),5);maxerr=0.
        with np.load(run/'predictions.npz') as z,np.load(run/'audit_assignment.npz') as out:
            for r in result['paths']:
                key=r['key'];a=(z[key+'__native'].reshape(5,25)==y).astype(int).reshape(5,5,5)
                d=(z[key+'__fused'].reshape(5,25)==y).astype(int).reshape(5,5,5)-a
                fft=np.ones((26,26),complex)
                for c in range(5):
                    hist=np.zeros((6,11),int)
                    for perm in choices:
                        ac=sum(a[f,c,perm[f]] for f in range(5));dc=sum(d[f,c,perm[f]] for f in range(5))
                        hist[ac,dc+5]+=1
                    np.testing.assert_array_equal(hist,out[key+'__histograms'][c])
                    fft*=np.fft.rfft2(hist/120,s=(26,51))
                independent=np.fft.irfft2(fft,s=(26,51));maxerr=max(maxerr,float(np.max(np.abs(independent-out[key+'__joint']))))
                grid=np.arange(-25,26);p=out[key+'__joint'].sum(0);cdf=np.cumsum(p)
                expected=float(p@grid);variance=float(p@(grid-expected)**2)
                saved=r['moments']['gain'];np.testing.assert_allclose([expected,variance],[saved['expected_count'],saved['variance_count']],atol=1e-11,rtol=0)
                assert saved['central95_reference_count']==[int(grid[np.searchsorted(cdf,q)]) for q in [.025,.975]]
        assert len(result['paths'])==16 and maxerr<1e-12
        report=dict(status='passed',source_sha256=sha(Path(__file__)),result_sha256=sha(run/'audit_assignment.json'),
            outputs_sha256=sha(run/'audit_assignment.npz'),exact_class_histograms_verified=80,independent_FFT_convolution_max_error=maxerr,
            CPU_seconds=time.monotonic()-begin,posthoc=True,new_fits=0,GPU_seconds=0)
        write(run/'audit_assignment_audit.json',report);print(report,flush=True)
    else:raise ValueError(mode)


if __name__=='__main__':main()
