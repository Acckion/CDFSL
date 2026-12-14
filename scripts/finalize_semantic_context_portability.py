"""Correct an audit report's condition-count label; preserve raw audit and all values."""
import argparse
import json
from pathlib import Path
import shutil
import compare_adaptation as base

def main(run):
    result=base.ROOT/'experiments/results/semantic_context_portability_20261019.json'
    a=json.loads((run/'audit.json').read_text());c=json.loads(result.read_text());m=json.loads((run/'metadata.json').read_text())
    assert a['status']=='passed' and a.pop('all1600_saved_condition_logits_replayed_bitexact') is True
    assert m['status']=='completed_audited'
    shutil.copy2(run/'audit.json',run/'audit_v2_raw.json');shutil.copy2(result,run/'curated_v2_raw.json')
    a.update(all1280_factorial_condition_logits_replayed_bitexact=True,archived_native_initial_conditions_checked_bitexact=160,ridge_conditions_independently_checked_atol_2e_minus12=160)
    correction=dict(reason='The v2 audit report counted all20conditions/task as bitexact. Its actual code checks16factorial GPU conditions plus2archived logit controls bitexact, and2ridge controls within2e-12. Correct count labels only; no data, values, calculations or gates changed.',raw_audit_sha256=base.sha256(run/'audit_v2_raw.json'),raw_curated_sha256=base.sha256(run/'curated_v2_raw.json'),finalizer_sha256=base.sha256(__file__))
    c['audit']=a;c['audit_reporting_correction']=correction
    def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
    write(run/'audit.json',a);write(run/'audit_reporting_correction.json',correction);write(result,c)
    shutil.copy2(__file__,run/Path(__file__).name);m['reporting_finalizer_sha256']=correction['finalizer_sha256'];write(run/'metadata.json',m)
    print(json.dumps(dict(status='passed',GPU_seconds=c['GPU_seconds'],primary_gain_pp=c['summary']['primary_deltas']['native']['mean_pp'],utility_gate=c['summary']['utility_gate_passed'],secondary_gate=c['summary']['secondary_interesting_portability_signal'],report_labels_corrected=True)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args();main(a.run.resolve())
