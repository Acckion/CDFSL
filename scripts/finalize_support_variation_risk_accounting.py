"""Finalize the audited cache-only diagnostic after manual interpretation and Page readback."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'experiments/runs/20261025T052350_796799Z_support_variation_risk_accounting'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save(p, value):
    with p.open('x') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')


def main():
    start=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU metadata cap')))
    signal.setitimer(signal.ITIMER_REAL,10)
    reg,a,audit,review,page=[read(RUN/f) for f in ['registration.json','analysis.json','audit.json','interpretation_review.json','page_receipt.json']]
    for name,h in reg['input_and_code_sha256'].items():assert sha(ROOT/name)==h,name
    assert a['status']=='completed_cache_only_risk_accounting'
    assert audit['status']=='independently_audited' and audit['analysis_sha256']==sha(RUN/'analysis.json')
    assert audit['row_metric_vectors_checked']==334848 and audit['intervals_replayed']==30 and audit['max_metric_error']<2e-12
    assert a['resources']['CPU_seconds']<120 and audit['CPU_seconds']<120
    assert a['resources']['peak_RSS_bytes']<2*1024**3 and audit['peak_RSS_bytes']<2*1024**3
    assert a['resources']['GPU_seconds']==audit['GPU_seconds']==0
    assert review['status']=='reviewed_audited_cache_risk_accounting' and review['analysis_sha256']==sha(RUN/'analysis.json')
    assert sha(ROOT/review['additional_reading_scope'])==review['additional_reading_scope_sha256']
    assert page['kind']=='completed_support_variation_risk_accounting' and page['readback_exact']
    assert page['page_id']=='page_6ac3de6c4d6481918242dc9b30133dbe'
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            args=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
            assert not any(Path(x).name=='support_variation_risk_accounting.py' for x in args),p.name
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
    table=ROOT/'experiments/results/support_variation_risk_accounting_20261025.tsv'
    with table.open('xb') as f:f.write((RUN/'summary.tsv').read_bytes())
    assert sha(table)==a['summary_table_sha256']
    now=datetime.now(timezone.utc).isoformat()
    resources=dict(CPU_compute_seconds=a['resources']['CPU_seconds'],CPU_compute_cap_seconds=120,
                   CPU_audit_seconds=audit['CPU_seconds'],CPU_audit_cap_seconds=120,CPU_metadata_cap_seconds=10,
                   peak_RSS_bytes=max(a['resources']['peak_RSS_bytes'],audit['peak_RSS_bytes']),
                   GPU_seconds=0,new_fits=0,new_target_fits=0,no_live_workers=True)
    out=ROOT/'experiments/results/support_variation_risk_accounting_20261025.json'
    note=ROOT/'experiments/results/support_variation_risk_mechanism_note_20261025.json'
    save(out,dict(UTC=now,status='completed_and_independently_audited',run=str(RUN.relative_to(ROOT)),
        primary=a['primary'],comparisons=a['comparisons'],summary=a['summary'],metrics=a['metrics'],
        audit=audit,interpretation=review['interpretation'],resources=resources,page_record=page,
        table=str(table.relative_to(ROOT)),table_sha256=sha(table),literature=reg['config']['literature'],
        additional_reading_scope=review['additional_reading_scope'],independent_confirmation=False,
        causal_mediation=False,new_method_claim=False,major_progress_claim=False,goal_complete=False))
    save(note,dict(UTC=now,status='reviewed_mean_risk_and_variation_accounting',result=str(out.relative_to(ROOT)),
        primary=review['primary'],interpretation=review['interpretation'],resources=resources,page_record=page,
        current_hypothesis_status='The observed two-support mean also improves;do not attribute the gain solely to the measured supportvariation cost or automatically add a stability penalty.',
        goal_complete=False))
    artifacts=[RUN/f for f in ['registration.json','analysis.json','audit.json','interpretation_review.json','page_receipt.json']]
    artifacts += [ROOT/reg['config']['literature'],ROOT/review['additional_reading_scope'],out,note,table,Path(__file__).resolve()]
    receipt=dict(UTC=now,status='completed_and_curated',run=str(RUN.relative_to(ROOT)),
        evidence=str(note.relative_to(ROOT)),artifact_sha256={str(p.relative_to(ROOT)):sha(p) for p in artifacts},
        resources=resources,command=[sys.executable,*sys.argv],metadata_seconds_before_write=time.monotonic()-start,
        page_record=page,no_live_workers=True,goal_complete=False)
    save(RUN/'completed_research_unit_receipt.json',receipt)
    path=ROOT/'experiments/results/kd_evidence_chain_20261020.json';ledger=read(path)
    aliases={k:ledger[k] for k in ['single_main_question','active_question','single_active_question','single_active_mechanism_question']}
    assert len(set(aliases.values()))==1
    previous=ledger['latest_goal_turn_audit'];ledger['support_variation_risk_precompletion_goal_audit_20261025']=previous
    unit=dict(name='support_variation_risk_accounting',status='completed_and_curated',run=str(RUN.relative_to(ROOT)),
              resources=resources,GPU_session_id=None,CPU_session_id=None,no_live_workers=True,goal_complete=False)
    ledger['active_research_unit']=unit
    ledger['last_completed_research_unit']={**unit,'completion_receipt':str((RUN/'completed_research_unit_receipt.json').relative_to(ROOT))}
    ledger['latest_interpretation']=str(note.relative_to(ROOT))
    ledger['support_variation_risk_accounting_completed_20261025']=dict(result=str(out.relative_to(ROOT)),mechanism_note=str(note.relative_to(ROOT)),
        receipt=str((RUN/'completed_research_unit_receipt.json').relative_to(ROOT)),page_record=page,goal_complete=False)
    ledger['latest_goal_turn_audit']=dict(UTC=now,classification='progress',previous_goal_turn_classification=previous['classification'],
        new_evidence='Independently audited334848existing-output metricvectors and30conditional intervals. The crossed advantage remains in the two-support probabilitymean;the measured zero-onevariation-cost contribution is smaller anduncertain. RecheckedLastShot/FS-BANsupport access andloss differences,limiting an independence novelty claim.',
        evidence=str(note.relative_to(ROOT)),no_live_workers=True,new_target_fits=0,major_progress_claim=False,goal_complete=False)
    ledger['pending_mechanism_control']={**unit,'config':'experiments/configs/support_variation_risk_accounting.json',
        'next_safe_action':'Consolidate why meanfunction changes improve some judgments but retain teacher-error costs;discriminate teacher-specific class evidence from matched-objective regularization before selecting another intervention. No automatic fit,filter,weight,seed,horizon or targetadaptation.'}
    ledger['page_record']=page;ledger['latest_page_record']=page;ledger['pending_page_sync']=None;ledger['as_of_UTC']=now
    assert {k:ledger[k] for k in aliases}==aliases
    tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(ledger,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(status='completed_and_curated',resources=resources,goal_complete=False)),flush=True)


if __name__=='__main__':main()
