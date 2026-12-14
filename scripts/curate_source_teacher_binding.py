"""Curate all registered source binding corners; no new fit or statistical test."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def create(p,v):
    assert not p.exists(),p
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')


def main():
    pa=argparse.ArgumentParser();pa.add_argument('--run',required=True);args=pa.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    started=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('60s curation cap')))
    signal.alarm(60);r=(ROOT/args.run).resolve()
    proc=read(r/'process.json');assert proc['status']=='completed' and proc['CPU_analysis_exit_code']==0
    a=read(r/'analysis.json');reg=read(r/'registration.json');recovery=read(r/'recovery_registration.json')
    assert a['independent_primal_solutions']==768 and a['legacy_count_rescue_damage_replays']==13824
    assert a['legacy_unique_image_counts_and_all8cells_bitexact'] and a['primary_bootstrap_integer_scalar_replayed']
    assert a['max_primal_dual_error']<1e-9 and max(a['scalar_replay_max_errors'].values())<1e-10
    for p,h in reg['source_hashes'].items():assert sha(Path(p))==h,p
    for condition in reg['config']['source']['conditions']:
        x=read(r/f'source_{condition}_record.json')
        assert x['successful_optimizer_steps_range']==[512,512]
        assert x['frozen_parameters_exact'] and x['merged_feature_bitexact']
        for p,h in x['output_hashes'].items():assert sha(r/p)==h,p
    erratum=read(r/'metadata_erratum.json')
    assert erratum['correct_setting_for_both_hybrids'] is True and not erratum['target_query_labels_used']
    prior_runs=recovery.get('prior_runs',[recovery['original_run']])
    history=[read(ROOT/p/'process.json') for p in prior_runs]
    old=history[0]
    cumulative=sum(p['GPU_process_seconds'] for p in history)+proc['GPU_process_seconds']
    assert cumulative<=1800
    for p in [*history,proc]:
        assert p['peak_child_RSS_bytes']<=6*1024**3 and p['peak_observed_GPU_MiB']<=2.75*1024
    table=ROOT/'experiments/results/source_teacher_binding_accuracy_20261024.tsv';assert not table.exists()
    rows=[];account={}
    for mode in ['uniform','similar']:
        for scope in ['focal','full']:
            x=a['summary'][mode][scope];n=x['query_allocations']
            for method,count in x['correct'].items():
                rows.append(dict(context=mode,scope=scope,method=method,query_allocations=n,
                    correct=count,accuracy_percent=100*count/n,
                    native_error_rescues=x['rescues'][method],native_success_damage=x['damage'][method]))
        x=a['summary'][mode]['focal'];cells=x['cells'];n=x['query_allocations']
        contrasts={}
        for left in reg['config']['source']['conditions']:
            for right in ['ce_kd_real','ce_kd_shuffle','ce_kd_self','ce_labels']:
                net=x['correct'][left]-x['correct'][right]
                extra_rescue=x['rescues'][left]-x['rescues'][right]
                extra_damage=x['damage'][left]-x['damage'][right]
                assert net==extra_rescue-extra_damage
                by_cell={k:v['correct'][left]-v['correct'][right] for k,v in cells.items()}
                assert sum(by_cell.values())==net
                contrasts[left+'_minus_'+right]=dict(net_correct=net,mean_pp=100*net/n,
                    additional_native_error_rescues=extra_rescue,additional_native_success_damage=extra_damage,
                    net_correct_by_all8cells=by_cell)
        repair_keys=['B0_L1_T0','B0_L1_T1']
        repaired_n=sum(cells[k]['n'] for k in repair_keys)
        account[mode]=dict(contrasts=contrasts,
            CE_label_native_error_repairs=dict(n_allocations=repaired_n,
                retained_correct={m:sum(cells[k]['correct'][m] for k in repair_keys) for m in x['correct']}),
            teacher_exclusive_fixed_cell=cells['B0_L0_T1'],
            teacher_correct_label_repair_fixed_cell=cells['B0_L1_T1'])
    assert len(rows)==32
    with table.open('x') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');writer.writeheader();writer.writerows(rows)
    out=dict(status='completed_and_curated_source_binding_controls',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(r.relative_to(ROOT)),primary_uniform_focal=a['primary_uniform_focal'],
        accuracy_percent={mode:a['summary'][mode]['focal']['accuracy_percent'] for mode in ['uniform','similar']},
        mechanism_accounting=account,
        secondary_registered_contrasts={mode:a['summary'][mode]['secondary'] for mode in ['uniform','similar']},
        resources=dict(original_failed_GPU_seconds=old['GPU_process_seconds'],recovery_GPU_seconds=proc['GPU_process_seconds'],
            prior_attempts=[dict(run=path,GPU_process_seconds=p['GPU_process_seconds']) for path,p in zip(prior_runs,history)],
            cumulative_GPU_seconds=cumulative,registered_total_GPU_seconds=1800,
            max_GPU_MiB=max(p['peak_observed_GPU_MiB'] for p in [*history,proc]),
            max_host_RSS_bytes=max(p['peak_child_RSS_bytes'] for p in [*history,proc]),CPU_analysis_seconds=a['CPU_seconds']),
        original_source_replay=read(r/'original_source_replay.json'),
        all768_primal_and_both_scalar_audits_passed=True,
        metadata_erratum=erratum,metadata_erratum_sha256=sha(r/'metadata_erratum.json'),
        accuracy_table=str(table.relative_to(ROOT)),accuracy_table_sha256=sha(table),
        curator_sha256=sha(Path(__file__).resolve()),
        claim_boundaries=[
            'Same exposed source-validation classes/images and one source training seed;conditional descriptive intervals are not independent confirmation.',
            'Original and reassigned true-class masses/conditional relations define the intervention. Hybrids change entropy and teacher-logit norms;no pure semantic-information mediator is established.',
            'All8B/L/Tcells are retrospective oracle diagnostics,not a query-time gate. Teacher-correct validation cases do not identify source-training causes.',
            'These are frozen visual source classifiers;no final jointCoOp+LoRA target gain or four-domain improvement is claimed.',
            'First numeric failure and its62.295s remain charged to the30min cap. No threshold relaxation,data or seed change occurred.',
        ],curation_CPU_seconds=time.monotonic()-started,new_target_fits=0,new_method_claim=False,
        major_progress_claim=False,goal_complete=False)
    create(r/'curation.json',out)
    create(ROOT/'experiments/results/source_teacher_binding_interpretation_20261024.json',out)
    signal.alarm(0)
    print(json.dumps(dict(status=out['status'],primary=out['primary_uniform_focal'],
        accuracy_percent=out['accuracy_percent'],resources=out['resources']),ensure_ascii=False))


if __name__=='__main__':main()
