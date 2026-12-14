"""Close the completed diagnostic without selecting a new teacher method."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path('/home2/fbohan/CDFSL')
OUT = ROOT / 'experiments/results/teacher_soft_audit_20261023'
RUN = ROOT / 'experiments/runs/20261023T033555_374263Z_teacher_soft_audit'
DATASETS = ['CropDiseases', 'EuroSAT RGB', 'ISIC 2018 Task 3', 'ChestX']


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p, x): Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')


assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
reg = read(RUN / 'registration.json')
for category in ['input_hashes', 'source_hashes']:
    for p, h in reg[category].items():
        assert sha(p) == h, p
result = read(OUT.with_suffix('.json')); s = read(RUN / 'summary.json')
assert result['aggregate'] == s['aggregate'] and result['statistics'] == s['statistics']
assert reg['config']['datasets'] == DATASETS
assert read(RUN / 'aggregate_audit.json')['independently_replayed_contrast_intervals'] == 30
for name in ['audit.json', 'aggregate_audit.json']:
    assert read(RUN / name)['status'] == 'passed'
for n, h in result['source_pins'].items():
    if n != 'audit.json':
        assert sha(RUN / n) == h, n
if sha(RUN / 'audit.json') != result['source_pins']['audit.json']:
    result['reaudit_after_curation'] = dict(previous_audit_sha256=result['source_pins']['audit.json'],
        current_audit_sha256=sha(RUN / 'audit.json'), reason='Original auditor rerun exit0 after curation; numeric replays unchanged, runtime metadata refreshed.',
        observed_tool_wall_seconds=0.256684738, observed_exit_code=0)
    audit = read(RUN / 'audit.json')
    assert audit['tasks'] == 8 and audit['region_tables_replayed'] == 160
    assert audit['policy_predictions_replayed'] == 4800 and audit['max_probability_error'] == 0
    result['source_pins']['audit.json'] = sha(RUN / 'audit.json')
    write(OUT.with_suffix('.json'), result)

# Independently verify the region-constant oracle by vectorized per-action tallies.
post = read(RUN / 'action_space_accounting.json')
tasks = read(RUN / 'tasks.json'); checked = 0
with np.load(RUN / 'predictions.npz') as z:
    for t, row in zip(tasks, post['episodes']):
        assert t['task_id'] == row['task_id']
        tid = t['task_id']; a = z[tid + '__hard_actions']; regions = z[tid + '__regions']
        for direction in ['B_to_C', 'C_to_B']:
            for pool in ['heldout', 'query']:
                idx = np.arange(25, 50) if direction == 'B_to_C' else np.arange(25)
                if pool == 'query': idx = np.arange(50, 125)
                correct = a[idx] == np.repeat(np.arange(5), len(idx) // 5)[:, None]
                el = 0; full = 0
                for g, table in enumerate(t['directions'][direction]['audit_regions']):
                    scores = correct[regions[idx] == g].sum(axis=0)
                    eligible = np.array(table['eligible'], dtype=bool)
                    el += int(scores[eligible].max()); full += int(scores.max())
                v = row['directions'][direction][pool]
                assert el == v['region_constant_eligible_oracle_correct']
                assert full == v['region_constant_full_oracle_correct']; checked += 1
write(RUN / 'action_space_region_audit.json', dict(status='passed', region_constant_oracle_pool_replays=checked,
    action_space_sha256=sha(RUN / 'action_space_accounting.json'), source_sha256=sha(__file__),
    command=[sys.executable, *sys.argv], GPU_seconds=0))

receipt = read(RUN / 'page_receipt.json')
ids = receipt['edit_receipt']['operation_results'][0]['created_block_ids']
assert receipt['markdown_readback_exact']
assert '\n\n'.join(b['markdown'] for b in receipt['readback']['content']['blocks'] if b['id'] in ids) == receipt['intended_markdown']
memo = ROOT / 'docs/NATIVE_DECISION_TRANSFER.md'; body = memo.read_text()
heading = '## 软分数审核与硬最优动作的纠错空间'
if heading not in body:
    body += '\n\n' + heading + '\n\n2026年10月23日。固定8旧任务、原教师／学生与7动作，只在相同硬正确率最优集合中用Brier破平局，并与原优先级和区域内标签置换期望Brier比较。另一池400条：平均279、硬规则277、Brier277、置换期望279；Q600条两策略均值426／423.5／422.5／422。Brier分数改善与分类收益分开，固定温度1的单位动作softmax未经校准验证。未据局部Q正向结果选择方法。额外B/C标签仅机制诊断，无新训练／前向或GPU。\n\n事后动作空间核算：Q中516/600条在硬最优动作间预测相同，84条有分歧；H错误中集合内仍有22.5条可纠正，另13条正确动作仅在被排除集合。每区域固定动作真值oracle为437，放开硬集合为444；逐图oracle446／459。Brier实际纠错9、改错10。这些上界并非可从support学习的规则；既不能说动作空间已无机会，也不能把所有失败归于硬过滤。原表／概率／策略与全部30个区间独立复核，区域oracle另作向量化审核。详见`experiments/results/teacher_soft_audit_20261023.md`。\n\n10月13日《Narrowing the Collaboration Gap, Probably》提供概率通信与接收者条件校准的启发，但其总体最优、可逆偏差假设及100迷宫标签不等于5-shot条件。其97%动作先验与边际频率对照也限制了“提分来自额外信息”的解释。我们已有源域联合风险模型、真实接收端OOF和同函数迁移对照，不能将又一个校准头当作新idea；此次未选择新模块。论文与本地对照边界见`docs/literature/teacher_probability_collaboration_20261023.json`。单学生四域稳定提升、独立确认及具体可迁移机制均未建立。\n'
    memo.write_text(body)

chain_path = ROOT / 'experiments/results/kd_evidence_chain_20261020.json'; chain = read(chain_path)
question = chain['single_main_question']
aliases = ['single_main_question', 'active_question', 'single_active_question', 'single_active_mechanism_question']
assert all(chain[k] == question for k in aliases)
archive = ['status', 'current_research_card', 'active_research_unit', 'last_completed_research_unit',
           'latest_goal_turn_audit', 'pending_mechanism_requirement', 'latest_page_record', 'page_record', 'current_intervention']
chain.setdefault('before_teacher_soft_audit_20261023', {k: chain.get(k) for k in archive})
chain['previous_goal_turn_classification'] = 'no_progress: preceding literature-answer turn rechecked already-recorded teacher coverage without changing authoritative results or the next action. Revalidated stopped cached work and completed its missing accounting this turn.'
chain['status'] = 'active_teacher_value_research_soft_audit_completed'
chain['last_completed_research_unit'] = 'soft_score_qualification_and_fixed_action_reachability'
chain['active_research_unit'] = dict(name='teacher_soft_audit', run=str(RUN.relative_to(ROOT)),
    curated_file=str(OUT.with_suffix('.json').relative_to(ROOT)), curated_sha256=sha(OUT.with_suffix('.json')),
    status='completed_independently_audited', process_status='CPU_curation_exit0_and_original_auditor_recheck_exit0',
    GPU_seconds=0, new_neural_fits=0, new_readout_fits=0, new_visual_forwards=0, goal_complete=False)
chain['current_intervention'] = dict(kind='completed_frozen_action_mechanism_diagnostic', name='Brier_tie_break_and_posthoc_reachability',
    new_method_selected=False, changed_predictions_after_freeze=False)
chain['teacher_soft_audit'] = dict(curated_file=str(OUT.with_suffix('.json').relative_to(ROOT)),
    main_result='Brier tie-break heldout277 equals hard277 and below pooled279;Qmean422.5 versus423.5/426. No classification gain established.',
    posthoc='Q84/600eligible prediction variation;22.5further corrections available within eligibility,13only outside;region-constant eligible oracle437 versushard423.5. Bounds are not learnable rules.',
    source_pins=result['source_pins'], page_sequence=receipt['sequence'], goal_complete=False)
chain['current_research_card'] = dict(question=question, document=str(memo.relative_to(ROOT)),
    status='soft_tie_break_does_not_recover_action_value_but_remaining_space_is_not_exhausted',
    specific_failure='On the same real teacher/student functions, finite-label regional selection loses its audit advantage. Soft Brier resolves many action-ID ties but yields no net independent-image classification benefit in these old development pools.',
    distinguishable_explanations=[
        'Most eligible actions agree on class;confidence-score improvement can occur without decision improvement. The remaining eligible space still has finite-set correction opportunities.',
        'Hard eligibility excludes some later correct actions but does not exhaust all still-available corrections;it is not established as the sole bottleneck.',
        'Fixed score-link misspecification,finite regional label noise,shared-support reference bias and genuinely image-specific utility remain different mechanisms.',
        'Source joint-risk and receiver-OOF controls already showed source gains need not transfer;conditional calibration is not a new generic solution.',
        'Selection/extra query-time teacher use and actual finite single-student execution remain separate stages.'],
    targeted_modification='No new intervention selected. Reconcile conditional probability meaning and exact teacher/student function coverage with the existing source-risk controls before proposing another calibrator or loss. Do not search temperatures,eligibility thresholds or alternative selectors on these outcomes.',
    falsifiers=[
        'Lower proper score without net new-image class corrections does not establish useful decision transfer.',
        'Equivalent marginal-frequency,confidence-only or native-ranked control gains undermine an extra teacher-information claim.',
        'Per-image or region-wise oracle opportunities alone do not prove support-identifiable rules.',
        'Small reused-task estimates cannot refute the broader teacher route or certify independent generalization.'],
    qualified_new_method=False, goal_complete=False)
lit = ROOT / 'docs/literature/teacher_probability_collaboration_20261023.json'
chain['teacher_probability_collaboration_reading'] = dict(path=str(lit.relative_to(ROOT)), sha256=sha(lit),
    implication='Probabilities require conditional meaning and honest labeled estimation;current fixed-Brier selection is not a reproduction or rejection of conversation calibration. Old source-risk controls must be preserved.')
chain['cross_field_teacher_rule_hypothesis'] = read(lit)['candidate_mechanism_card']
chain['current_research_card']['cross_field_hypothesis_not_selected_as_method'] = dict(
    question='Do overlapping reference heads fail to cover support-compatible,independently plausible class-pair explanations?',
    source='Learning When to Stop,arXiv2605.09183v2;author listsNeurIPS2026',
    condition='A meaningful alternative-rule family must be specified without target evaluation labels. Arbitrary high-dimensional disagreement is vacuous;expert imitation is not true classification.',
    existing_counterevidence='Old support-span controls preserve many genuine corrections,so missing unseen directions cannot be assumed dominant.',
    no_new_intervention_selected=True)
chain['pending_mechanism_requirement'] = 'One real-function chain: identify information beyond teacher/native score confidence and shared-support reference uncertainty that predicts net new-image corrections. Compare any conditional-calibration proposal with existing source-risk/native-OOF controls at matched label and function budgets before fitting it. No new gate/loss chosen. Fair actual single-student four-domain gain and fresh confirmation remain required.'
record = dict(page_id=receipt['page_id'], sequence=receipt['sequence'], receipt=str((RUN / 'page_receipt.json').relative_to(ROOT)),
    receipt_sha256=sha(RUN / 'page_receipt.json'), markdown_readback_exact=True)
chain['latest_page_record'] = record; chain['page_record'] = record; chain['pending_page_sync'] = False
chain['research_memo'] = dict(path=str(memo.relative_to(ROOT)), sha256=sha(memo)); chain['research_memo_sha256'] = sha(memo)
unfinished = ['Specific transferable failure mechanism and targeted remedy', 'Stable identification using the original support budget',
    'Actual finite single-student gain on CropDiseases,EuroSAT RGB,ISIC 2018 Task 3,and ChestX', 'Fresh independent confirmation']
chain['latest_goal_turn_audit'] = dict(classification='progress', evidence=str(OUT.with_suffix('.json').relative_to(ROOT)),
    changed_action='Hard-score coarsening is not repaired by this fixed soft tie-break;remaining eligible correction space prevents an action-exhaustion rejection. Conditional calibration must be reconciled with existing controls,not launched by default.',
    GPU_seconds=0, completion_unproven=True, unfinished=unfinished)
chain['goal_complete'] = False; chain['as_of_UTC'] = datetime.now(timezone.utc).isoformat()
assert all(chain[k] == question for k in aliases); write(chain_path, chain)
curation = read(RUN / 'curation_record.json')
assert curation['source_sha256'] == sha(ROOT / 'scripts/finalize_teacher_soft_audit.py')
curation['artifacts'] = {str(OUT.with_suffix(ext).relative_to(ROOT)): sha(OUT.with_suffix(ext)) for ext in ['.json', '.md', '.tsv']}
curation['reconciliation_command'] = [sys.executable, *sys.argv]; curation['reconciliation_source_sha256'] = sha(__file__)
write(RUN / 'curation_record.json', curation)
rows = list(csv.DictReader(OUT.with_suffix('.tsv').open(), delimiter='\t')); assert len(rows) == 10
for row in rows:
    v = s['aggregate'][row['dataset']][row['evaluation']]
    assert float(row['n']) == v['n'] and float(row['Brier_tie']) == v['policies']['brier_tie']['correct']
write(RUN / 'final_integrity_audit.json', dict(status='passed', original_sources_and_inputs_unchanged=True,
    all_probability_policy_aggregate_and30_CI_replays=True, region_oracle_pool_replays=checked,
    curated_aggregates_exact=True, curated_tsv_rows=10, page_sequence=receipt['sequence'], page_markdown_exact=True,
    question_aliases_preserved=True, memo_sha256=sha(memo), chain_sha256=sha(chain_path),
    curated_sha256=sha(OUT.with_suffix('.json')), literature_sha256=sha(lit),
    observed_tool_commands={'curation': {'exit_code': 0, 'wall_seconds': 0.615896347}, 'original_auditor_recheck': {'exit_code': 0, 'wall_seconds': 0.256684738}},
    command=[sys.executable, *sys.argv], source_sha256=sha(__file__), GPU_seconds=0,
    completion_requirements_unproved=unfinished, goal_complete=False))
print(dict(status='reconciled_and_audited', page_sequence=receipt['sequence'], region_oracle_replays=checked, goal_complete=False))
