"""Scope-correct the comparison encoding and curate the cached contract audit."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261021T072956_634432Z_response_contract_audit'
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def main():
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU reporting cap30seconds')));signal.setitimer(signal.ITIMER_REAL,30)
    reg=read(RUN/'registration.json');s=read(RUN/'summary.json');ep=read(RUN/'episodes.json');old={e['task_id']:e for e in ep}
    assert s['status']=='completed_arithmetic_audited' and s['audit']['status']=='passed' and sha(RUN/'episodes.json')==s['episodes_sha256']
    assert sha(RUN/'registration.json')==s['registration_sha256'] and sha(RUN/'source.py')==s['source_sha256']
    corrected=[];checks=0;max_coefficient_error=0.
    for item in read(RUN/'inputs.json'):
        with np.load(item['teacher']) as t:pair=t['pair'];d=t['direction'];z=t['original']
        preferred=np.where(d>0,pair[:,0],pair[:,1]);opponent=np.where(d>0,pair[:,1],pair[:,0])
        actual={(int(a),int(b)) for a,b in zip(preferred[:25],opponent[:25])}
        legacy={(int(a),int(b),int(c)) for (a,b),c in zip(pair[:25],d[:25])}
        n=sum((int(a),int(b)) not in actual for a,b in zip(preferred[25:],opponent[25:]))
        raw=sum((int(a),int(b),int(c)) not in legacy for (a,b),c in zip(pair[25:],d[25:]))
        assert raw==old[item['task']['task_id']]['query_unseen_oriented_pair'] and n<=raw
        active=z.mean(0);active[:25]=z[np.arange(25)%5,np.arange(25)];margin=active[np.arange(100),pair[:,0]]-active[np.arange(100),pair[:,1]]
        tie=margin==0;swapped=np.where(-margin>=0,1.,-1.)
        np.testing.assert_array_equal(swapped[~tie],-d[~tie])
        if item['task']['task_id'] in ['CropDiseases_ep04','ChestX_ep04']:
            with np.load(item['head']) as h:
                for i,(a,b) in enumerate(pair):
                    fs=[i%5] if i<25 else range(5)
                    first=d[i]*sum((h['w'][f,:,a]-h['w'][f,:,b])/h['scale'][f] for f in fs)/len(fs)
                    second=-d[i]*sum((h['w'][f,:,b]-h['w'][f,:,a])/h['scale'][f] for f in fs)/len(fs)
                    error=float(np.max(abs(first-second)));max_coefficient_error=max(max_coefficient_error,error);assert error<1e-14;checks+=1
        corrected.append(dict(task_id=item['task']['task_id'],dataset=item['task']['dataset'],in_finite16=item['in_finite16'],
            legacy_unseen_anchor_tuples=raw,canonical_unseen_teacher_preferred_opponent_pairs=n,teacher_margin_ties=int(tie.sum())))
    coverage={name:dict(query_n=75*len(v),legacy_unseen_anchor_tuples=sum(e['legacy_unseen_anchor_tuples'] for e in v),
        canonical_unseen_teacher_oriented_pairs=sum(e['canonical_unseen_teacher_preferred_opponent_pairs'] for e in v),teacher_margin_ties=sum(e['teacher_margin_ties'] for e in v))
        for name,v in [('replication64',corrected),('finite16',[e for e in corrected if e['in_finite16']])]}
    write(RUN/'canonical_coverage_episodes.json',corrected)
    report=dict(status='completed_arithmetic_audited',source_sha256=sha(__file__),parent_summary_sha256=sha(RUN/'summary.json'),
        correction='Legacy query_unseen_oriented_pair counts ordered(native,alternative,direction) encodings. Equivalent encodings are now grouped by (teacher-preferred class,opponent). Legacy values remain preserved;conditional MSEs,groups and intervals are unchanged.',
        algebra='The token coefficient d*(w_a-w_b),oriented margin and uniform offset are unchanged by (a,b,d)->(b,a,-d). Thus the selected masks and pixel strengths are unchanged for the same preferred/opponent classes. Recomputing the preference at an exact tie can change it;ties are retained and counted.',
        coverage=coverage,canonical_coverage_episodes_sha256=sha(RUN/'canonical_coverage_episodes.json'),swapped_coefficient_checks=checks,max_swapped_coefficient_error=max_coefficient_error,
        CPU_seconds=time.monotonic()-begin,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        budget=dict(CPU_seconds=30,GPU_seconds=0,new_fits=0),command=[sys.executable,*sys.argv])
    assert report['peak_host_RSS_bytes']<2*1024**3
    shutil.copyfile(__file__,RUN/'reporting_source.py');write(RUN/'reporting.json',report)
    cohorts={}
    for name,c in s['cohorts'].items():
        cohorts[name]=dict(episodes=c['episodes'],support_native_correct=c['support_native_correct'],support_n=c['support_n'],
             query_native_correct=c['query_native_correct'],query_n=c['query_n'],query_trueclass_in_pair=c['query_trueclass_in_pair'],coverage=coverage[name],
             groups={g:dict(n=v['n'],by_dataset_counts=v['by_dataset_counts'],metrics={condition:ms for condition,ms in v['metrics'].items() if condition in ['response','common_reference','probability_normmatched']}) for g,v in c['groups'].items()})
    record=dict(date='2026-10-21',status='completed_arithmetic_audited',run=str(RUN.relative_to(ROOT)),config=reg['config'],cohorts=cohorts,audit=s['audit'],
        reporting=report,resources=dict(**s['resources'],CPU_reporting_seconds=report['CPU_seconds']),
        provenance=dict(source_sha256=s['source_sha256'],registration_sha256=sha(RUN/'registration.json'),summary_sha256=sha(RUN/'summary.json'),
            reporting_sha256=sha(RUN/'reporting.json'),reporting_source_sha256=sha(__file__),episodes_sha256=sha(RUN/'episodes.json'),git_commit=reg['git_commit'],environment=reg['environment']),
        interpretation=dict(
            construction='The executed selector uses native argmax plus highest teacher score excluding it;teacher scores orient the contrast. Contributions use the own excluded fold on support,mean coefficients on query. The loss uses full5class responses,not native-anchor identities. No query truth enters these construction functions.',
            training_scope='Native is correct on all1600archived support images but3159/4800query assignments. This is a real distribution difference;the student uses all support labels andviews,so support responseMSE remains training fit despite image-excluded teacher functions.',
            restricted_falsifier='In3159native-correct queries,oldresponse probability gainoverzero-1.45969,CI95[-1.63654,-1.29384];common gain-.19931,[-.25171,-.14804]. Wrong-native role selection is therefore not necessary for the gap.',
            teacher_correct_case='In2242native-and-allteacher-correct queries,oldresponse probabilityMSE2.10015versuszero.96695,gain-1.13321,[-1.37165,-.91059]. CommonMSE1.15093versuszero1.00064,gain-.15029,[-.23075,-.07169]. Original-label mistakes alone cannot explain this response deficit. These are descriptive conditional results,not causal shares.',
            finite_scope='The overlapping16task common-reference model also has negative native-correct group gain. Its575consensus group has31empty-domain bootstrap draws,so its interval is undefined under the fixed rule;no draws were discarded. Do not claim precise575group effects or independent replication.',
            question_identity='Swapping class order and flipping the teacher direction is the same physical question. Native-correct versusnative-wrong doesnot byitself mean a different probe role;the actual preferred/opponent pair can still change. Legacy encoding counts are not evidence of missing semantic questions.',
            limits='Label-conditioned common/logodds diagnostics remain distinct from pure probability increments,in which the label prior cancels. Fold averaging and original-decision strata do not prove neural response attainability,clinical grounding or a unique generalization mechanism.',
            decision='Keep the existing evidence chain. Do not add wrong-case augmentation or a new loss solely from native support/query accuracy mismatch. First establish what response constraints can transfer when the physical comparison question is fixed. No new training registered.'))
    dest=ROOT/'experiments/results/response_contract_audit_20261021.json';write(dest,record)
    state=read(ROOT/'experiments/results/kd_evidence_chain_20261020.json');state['status']='response_contract_audited_correct_decision_gap_persists'
    state['response_contract_audit']=dict(result=str(dest.relative_to(ROOT)),sha256=sha(dest),run=str(RUN.relative_to(ROOT)),status=record['status'],interpretation=record['interpretation'])
    state['single_active_question']='Why do evidence-change constraints fail on new images even when the original native and teacher decisions are correct? Comparison identities must be canonicalized by teacher-preferred/opponent classes; native-anchor role mismatch alone is insufficient. No new finite intervention registered.'
    write(ROOT/'experiments/results/kd_evidence_chain_20261020.json',state);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(status=record['status'],coverage=coverage,coefficient_checks=checks,max_coefficient_error=max_coefficient_error,CPU_seconds=report['CPU_seconds']),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
