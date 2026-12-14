"""Preserve support-only target compatibility results and their limited scope."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'experiments/runs/20261021T080736_952095Z_response_order_compatibility'
RESULT = ROOT / 'experiments/results/response_order_compatibility_20261021.json'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    begin = time.monotonic()
    assert not RESULT.exists(), 'Preserve any prior curated report rather than overwrite it.'
    summary = read(RUN / 'summary.json')
    reg = read(RUN / 'registration.json')
    episodes = read(RUN / 'episodes.json')
    assert summary['status'] == 'completed_arithmetic_audited'
    assert summary['audit']['status'] == 'passed'
    assert sha(RUN / 'episodes.json') == summary['episodes_sha256']
    assert sha(RUN / 'registration.json') == summary['registration_sha256']
    assert len(episodes) == 64
    groups = summary['cohorts']['replication64']
    assert sum(e['groups']['all_support']['n'] for e in episodes) == 1600
    assert sum(e['groups']['all_support']['conflicts'] for e in episodes) == 100
    assert sum(e['groups']['primary']['n'] for e in episodes) == 901
    assert sum(e['groups']['primary']['conflicts'] for e in episodes) == 27
    actual = {}
    for condition in ['native', 'RAW_full', 'response']:
        selected = [e['students'][condition]['groups']['primary'] for e in episodes]
        actual[condition] = {
            k: sum(x[k] for x in selected) for k in [
                'teacher_nonzero_n', 'teacher_order_disagreements',
                'ideal_conflicts', 'actual_disagreements_in_ideal_conflicts',
                'mixed_aligned_in_ideal_conflicts'
            ]
        }
    assert actual['response']['teacher_order_disagreements'] == 55
    assert actual['response']['actual_disagreements_in_ideal_conflicts'] == 25
    interpretation = {
        'construction': 'At an exact original mixed point m0=.5y+.5q0, both old additive-response and common-reference constraints imply mv=.5y+.5qv. For a class pair containing the label, changing the pair probability mass can reverse low-minus-high conditional preference, even while every endpoint retains the label argmax. This is a target-construction compatibility fact, not a discovered defect of the imported baseline.',
        'occurrence': '100/1600 support assignments have an ideal-order conflict; four-domain macro6.25%,CI95[5.1875,7.3125]. The affected absolute teacher-gap mass is macro1.8678%,CI95[1.4145,2.3852]. These are changes in a teacher comparison statistic, not fractions of class information, MSE or accuracy explained.',
        'primary': 'Among901teacher-original-correct support assignments with absolute teacher gap>=.005,27conflict. The four-domain macro conflict rate is4.3639%,CI95[2.5154,6.6041]; its gap-mass share1.1474%,CI95[.6475,1.7805]. Pooled27/901 and equal-domain macro4.3639% have different denominators. All are development-data descriptions.',
        'finite_support_behavior': 'The old response model disagrees with teacher order on55/901primary assignments;25ofthese are in27ideal conflicts. In contrast, native andRAW_full have substantially more order disagreements. The conflict contributes appreciably to the small remaining support disagreement count, so its low absolute gap share does not show it is behaviorally irrelevant. Counts and overlap are not a causal attribution.',
        'uncertainty': 'The macro share of actual response disagreements overlapping ideal conflicts is54.1084%,but its registered bootstrap interval is undefined because19/8000draws have an empty domain denominator. Alignment in ideal conflicts also has an undefined interval because2808draws are empty. No draws were discarded and no alternative interval was substituted.',
        'existing_extension': 'The already known normalize(m0*qv/q0) extension preserves pair order; fixed-pair-mass substitution does too, by algebra. Neither is a new method or an empirical neural repair. Earlier0/400argmax flips did not test high-versus-low ordering.',
        'unresolved': 'This support-only check does not explain the original pure-probability query-response deficit, identify a semantic common part, establish a classification cause or show that ordinal supervision will transfer. The overlapping finite16subset is not independent replication. No query rows, query predictions or query labels entered calculations.',
        'decision': 'Keep one chain about transfer of support-derived class evidence. Record the local target incompatibility without promoting it to the dominant failure or a new loss. No additional GPU intervention, threshold search or broad-route rejection follows automatically.'
    }
    report = dict(summary)
    report.update({
        'date': '2026-10-21', 'as_of_UTC': datetime.now(timezone.utc).isoformat(),
        'run': str(RUN.relative_to(ROOT)), 'summary_sha256': sha(RUN / 'summary.json'),
        'support_primary_pooled_counts': actual, 'interpretation': interpretation,
        'git_commit': reg['git_commit'], 'source_sha256': reg['source_sha256'],
        'config_sha256': reg['config_sha256'], 'literature': reg['config']['literature'],
        'prior_sources_unchanged': True, 'new_method_claim': False,
    })
    for path, expected in reg['parent_hashes'].items():
        assert sha(Path(path)) == expected
    report['resources']['CPU_reporting_seconds'] = time.monotonic() - begin
    assert sum(v for k, v in report['resources'].items() if k.startswith('CPU_')) < 90
    write(RESULT, report)
    chain_path = ROOT / 'experiments/results/kd_evidence_chain_20261020.json'
    chain = read(chain_path)
    chain['status'] = 'local_target_order_conflicts_quantified_query_transfer_unresolved'
    chain['as_of_UTC'] = report['as_of_UTC']
    chain['response_order_compatibility'] = {
        'result': str(RESULT.relative_to(ROOT)), 'sha256': sha(RESULT),
        'run': report['run'], 'status': report['status'], 'interpretation': interpretation,
    }
    chain['single_active_question'] = 'Which support constraints determine a transferable class comparison on new images? Useful external evidence and support acquisition have been established within their scope; local target-order conflicts are real but do not establish the query-transfer mechanism. No new finite intervention registered.'
    chain['goal_complete'] = False
    if reg['config']['literature'] not in chain['literature_scope_files']:
        chain['literature_scope_files'].append(reg['config']['literature'])
    write(chain_path, chain)
    print(json.dumps({'result': str(RESULT.relative_to(ROOT)), 'status': report['status'],
                      'primary_pooled': actual['response'], 'resources': report['resources']}))


if __name__ == '__main__':
    main()
