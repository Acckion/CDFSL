"""Curated tables for two completed transport diagnostics, with no new fit."""
import csv,json,hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUNS={'teacher_readout_transport':'20261022T215510_163870Z_teacher_readout_transport','native_fold_query_transport':'20261022T220115_189152Z_native_fold_query_transport'}
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')


def main():
    index={}
    for name,folder in RUNS.items():
        run=ROOT/'experiments/runs'/folder;s=read(run/'summary.json');a=read(run/'audit.json');assert s['status']=='completed_checked' and a['status']=='passed'
        per=s['episodes'] if name=='teacher_readout_transport' else s['paths'];rows=[]
        for e in per:
            common={k:e[k] for k in ['task_id','dataset','episode_id','cohort','program','path','n','base_correct','changes','draws','native8'] if k in e}
            for method,counts in e['methods'].items():rows.append(dict(**common,method=method,**counts))
        table=ROOT/f'experiments/results/{name}_episodes_20261023.tsv';fields=list(dict.fromkeys(k for r in rows for k in r))
        with table.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,delimiter='\t');w.writeheader();w.writerows(rows)
        result={k:v for k,v in s.items() if k not in ['paths'] and (k!='episodes' or name=='native_fold_query_transport')}
        artifacts=[p for p in run.iterdir() if p.suffix=='.json' and p.name in ['summary.json','audit.json','registration.json','state.json','records.json','analysis_registration.json','gpu_registration.json','analysis_predictions_frozen_before_truth_join.json','predictions_frozen_before_truth_join.json','audit_registration.json','posthoc_profile_transport.json','page_receipt.json']]
        result.update(date='2026-10-23',run=str(run.relative_to(ROOT)),audit=a,registration=read(run/'registration.json'),
            artifact_hashes={str(p.relative_to(ROOT)):sha(p) for p in artifacts},per_episode_table=str(table.relative_to(ROOT)),per_episode_table_sha256=sha(table),table_rows=len(rows),
            independent_confirmation=False,goal_complete=False)
        if name=='native_fold_query_transport':
            e=s['episodes'];na=np.array([100*r['support_native4_accuracy'] for r in e]);nq=np.array([100*r['query_native4_accuracy'] for r in e]);ga=np.array([r['fusion_gains_pp']['support_N4_Tsingle'] for r in e]);gq=np.array([r['fusion_gains_pp']['query_N4_Tsingle'] for r in e])
            profile=dict(posthoc_characterization=True,tasks=8,native_support_accuracy_pct=float(na.mean()),native_matched_query_accuracy_pct=float(nq.mean()),native_mean_support_minus_query_pp=float((na-nq).mean()),
                native_mean_absolute_episode_difference_pp=float(np.abs(na-nq).mean()),fusion_support_gain_pp=float(ga.mean()),fusion_matched_query_gain_pp=float(gq.mean()),fusion_mean_absolute_episode_difference_pp=float(np.abs(ga-gq).mean()),
                nonzero_support_gain_tasks=int(np.sum(ga!=0)),opposite_observed_sign_tasks=[r['task_id'] for r,x,y in zip(e,ga,gq) if x*y<0],
                scope='Finite held-support versus query observations under identical fold-specific teacher/student functions. Query error is not population truth; near-equal pooled means do not prove unbiasedness or calibration. No estimator or gate selected.')
            result['posthoc_profile_transport']=profile;write(run/'posthoc_profile_transport.json',profile)
            result['resource_scope']='GPU-stage wall time211.19s includes restore and data handling. Allocator peak reserved memory is recorded exactly; nvidia-smi process maximum is observed after each checkpoint, not a continuously sampled process peak. No new training/checkpoint. Query predictions were not independently forwarded a second time; all200 held-support predictions matched bit-exactly and CPU replay audited every decision.'
            result['literature_scope']='docs/literature/native_fold_query_transport_20261023.json'
            result['literature_scope_sha256']=sha(ROOT/result['literature_scope'])
        if (run/'page_receipt.json').exists():
            page=read(run/'page_receipt.json');result['page_record']=dict(page_id=page['page_id'],sequence=page['sequence'],receipt=str((run/'page_receipt.json').relative_to(ROOT)),receipt_sha256=sha(run/'page_receipt.json'),markdown_readback_exact=page['markdown_readback_exact'])
        p=ROOT/f'experiments/results/{name}_20261023.json';write(p,result);index[name]=dict(result=str(p.relative_to(ROOT)),sha256=sha(p),table=str(table.relative_to(ROOT)),table_sha256=sha(table))
    doc=ROOT/'experiments/results/teacher_risk_transport_20261023.md';idx=dict(date='2026-10-23',studies=index,summary_document=str(doc.relative_to(ROOT)),summary_document_sha256=sha(doc),curation_source_sha256=sha(Path(__file__)),goal_complete=False)
    native=read(ROOT/'experiments/results/native_fold_query_transport_20261023.json')
    if 'page_record' in native:idx['page_record']=native['page_record']
    write(ROOT/'experiments/results/teacher_risk_transport_20261023.json',idx)
    print(json.dumps(index,ensure_ascii=False))


if __name__=='__main__':main()
