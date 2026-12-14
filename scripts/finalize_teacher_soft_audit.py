"""Replay frozen soft-audit results and account for the unchanged action space."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path('/home2/fbohan/CDFSL')
OUT = ROOT / 'experiments/results/teacher_soft_audit_20261023'
DATASETS = ['CropDiseases', 'EuroSAT RGB', 'ISIC 2018 Task 3', 'ChestX']
POLICIES = ['hard_priority', 'brier_tie', 'shuffle_expected_tie']
DIRECTIONS = ['B_to_C', 'C_to_B']


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def equal(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b), (set(a), set(b))
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal(x, y)
    elif isinstance(a, (float, int)):
        assert abs(a - b) < 1e-9, (a, b)
    else:
        assert a == b, (a, b)


def scalar_replay(t, z, direction, pool):
    tid = t['task_id']
    start = 0 if direction == 'B_to_C' else 25
    ids = list(range(25, 50)) if start == 0 else list(range(25))
    if pool == 'query':
        ids = list(range(50, 125))
    a = z[tid + '__hard_actions']
    p = z[tid + '__probabilities']
    regions = z[tid + '__regions']
    choices = t['directions'][direction]['choices']
    audit = t['directions'][direction]['audit_regions']
    y = [i // (15 if pool == 'query' else 5) for i in range(len(ids))]
    base = [int(a[i, choices[int(regions[i])][0]]) for i in ids]
    out = dict(n=len(ids), native_correct=0, pooled_correct=0, pooled_Brier_sum=0., policies={})
    reachable = dict(n=len(ids), hard_correct=0, pooled_correct=0,
        eligible_predictions_identical=0, eligible_predictions_differ=0,
        hard_wrong_eligible_can_correct=0, hard_correct_eligible_can_break=0,
        hard_wrong_full_can_correct=0, hard_wrong_correct_only_excluded=0,
        no_fixed_action_correct=0, per_image_eligible_oracle_correct=0,
        per_image_full_oracle_correct=0, region_constant_eligible_oracle_correct=0,
        region_constant_full_oracle_correct=0)
    for j, i in enumerate(ids):
        g = int(regions[i]); label = y[j]
        allpred = [int(v) for v in a[i]]
        elpred = [allpred[k] for k in range(7) if audit[g]['eligible'][k]]
        hc = base[j] == label
        assert base[j] in elpred
        out['native_correct'] += int(allpred[1] == label)
        out['pooled_correct'] += int(allpred[0] == label)
        out['pooled_Brier_sum'] += sum((float(p[i, 0, c]) - int(c == label)) ** 2 for c in range(5))
        ec = label in elpred; fc = label in allpred
        reachable['hard_correct'] += int(hc)
        reachable['pooled_correct'] += int(allpred[0] == label)
        reachable['eligible_predictions_identical'] += int(len(set(elpred)) == 1)
        reachable['eligible_predictions_differ'] += int(len(set(elpred)) > 1)
        reachable['hard_wrong_eligible_can_correct'] += int(not hc and ec)
        reachable['hard_correct_eligible_can_break'] += int(hc and any(v != label for v in elpred))
        reachable['hard_wrong_full_can_correct'] += int(not hc and fc)
        reachable['hard_wrong_correct_only_excluded'] += int(not hc and fc and not ec)
        reachable['no_fixed_action_correct'] += int(not fc)
        reachable['per_image_eligible_oracle_correct'] += int(ec)
        reachable['per_image_full_oracle_correct'] += int(fc)
    for g in range(10):
        subset = [j for j, i in enumerate(ids) if regions[i] == g]
        values = [sum(int(a[ids[j], k]) == y[j] for j in subset) for k in range(7)]
        reachable['region_constant_full_oracle_correct'] += max(values)
        reachable['region_constant_eligible_oracle_correct'] += max(v for k, v in enumerate(values) if audit[g]['eligible'][k])
    assert reachable['per_image_eligible_oracle_correct'] == reachable['hard_correct'] + reachable['hard_wrong_eligible_can_correct']
    assert reachable['hard_wrong_full_can_correct'] == reachable['hard_wrong_eligible_can_correct'] + reachable['hard_wrong_correct_only_excluded']
    for pi, name in enumerate(POLICIES):
        v = dict(correct=0, rescues=0, breaks=0, prediction_changes=0, action_changes=0,
            Brier_sum=0., action_histogram=[0] * 7, matched_random_expected_correct=0., groups={})
        for group in ['no_hard_information', 'other']:
            v['groups'][group] = dict(n=0, correct=0, base_correct=0, rescues=0, breaks=0)
        for j, i in enumerate(ids):
            g = int(regions[i]); action = choices[g][pi]; label = y[j]
            q = int(a[i, action]); hc = base[j] == label; sc = q == label
            v['correct'] += int(sc); v['rescues'] += int(sc and not hc); v['breaks'] += int(hc and not sc)
            v['prediction_changes'] += int(q != base[j]); v['action_changes'] += int(action != choices[g][0])
            v['action_histogram'][action] += 1
            v['Brier_sum'] += sum((float(p[i, action, c]) - int(c == label)) ** 2 for c in range(5))
            group = 'no_hard_information' if audit[g]['hard_informative'] == 0 else 'other'
            u = v['groups'][group]
            u['n'] += 1; u['correct'] += int(sc); u['base_correct'] += int(hc)
            u['rescues'] += int(sc and not hc); u['breaks'] += int(hc and not sc)
        v['matched_random_expected_correct'] = sum(v['action_histogram'][k] * sum(int(a[i, k]) == label for i, label in zip(ids, y)) for k in range(7)) / len(ids)
        assert v['correct'] - sum(b == label for b, label in zip(base, y)) == v['rescues'] - v['breaks']
        out['policies'][name] = v
    return out, reachable


def curate(run):
    begin = time.monotonic()
    assert read(run / 'audit.json')['status'] == 'passed'
    write(run / 'action_space_accounting_registration.json', dict(
        UTC=datetime.now(timezone.utc).isoformat(), posthoc=True,
        purpose='Within frozen hard eligibility, count genuine class-decision variation and correct actions excluded by hard eligibility. Compare per-image and per-region constant test-label oracles. No policy, parameter, action or prediction changes; all oracles are optimistic diagnostic bounds.',
        source_sha256=sha(__file__), predictions_sha256=sha(run / 'predictions.npz'),
        tasks_sha256=sha(run / 'tasks.json'), summary_sha256=sha(run / 'summary.json'),
        budget=dict(CPU_seconds=180, GPU_seconds=0, new_fits=0, new_forwards=0)))
    s = read(run / 'summary.json'); reg = read(run / 'registration.json'); cfg = reg['config']
    tasks = read(run / 'tasks.json'); episodes = []; reach_rows = []
    with np.load(run / 'predictions.npz') as z:
        for t in tasks:
            data = {}; reach_data = {}
            for direction in DIRECTIONS:
                data[direction] = {}; reach_data[direction] = {}
                for pool in ['heldout', 'query']:
                    data[direction][pool], reach_data[direction][pool] = scalar_replay(t, z, direction, pool)
            episodes.append(dict(task_id=t['task_id'], dataset=t['dataset'], directions=data))
            reach_rows.append(dict(task_id=t['task_id'], dataset=t['dataset'], directions=reach_data))
    equal(episodes, s['episodes'])
    reach_aggregate = {}; checked_CIs = 0
    for dataset in DATASETS + ['target_all']:
        rows = sorted([r for r in episodes if dataset == 'target_all' or r['dataset'] == dataset], key=lambda r: (DATASETS.index(r['dataset']), r['task_id']))
        rrows = [r for r in reach_rows if dataset == 'target_all' or r['dataset'] == dataset]
        reach_aggregate[dataset] = {}
        rng = np.random.default_rng(cfg['statistics']['seed']); B = cfg['statistics']['bootstrap_draws']
        draws = np.concatenate([rng.integers(2 * g, 2 * g + 2, (B, 2)) for g in range(4)], axis=1) if dataset == 'target_all' else rng.integers(0, 2, (B, 2))
        tail = cfg['statistics']['alpha'] / (2 * cfg['statistics']['family_comparisons_per_evaluation_pool'])
        for pool in ['heldout', 'query']:
            factor = 1. if pool == 'heldout' else .5
            pieces = [r['directions'][d][pool] for r in rows for d in DIRECTIONS]
            agg = {k: factor * sum(r[k] for r in pieces) for k in ['n', 'native_correct', 'pooled_correct', 'pooled_Brier_sum']}
            agg['policies'] = {}
            for name in POLICIES:
                pp = [r['policies'][name] for r in pieces]
                v = {k: factor * sum(r[k] for r in pp) for k in pp[0] if k not in ['action_histogram', 'groups']}
                v['groups'] = {g: {k: factor * sum(r['groups'][g][k] for r in pp) for k in pp[0]['groups'][g]} for g in ['no_hard_information', 'other']}
                agg['policies'][name] = v
            equal(agg, s['aggregate'][dataset][pool])
            vals = np.array([[factor * sum(r['directions'][d][pool]['n'] for d in DIRECTIONS),
                *[factor * sum(r['directions'][d][pool]['policies'][name]['correct'] for d in DIRECTIONS) for name in POLICIES],
                factor * sum(r['directions'][d][pool]['pooled_correct'] for d in DIRECTIONS)] for r in rows])
            boot = np.add.reduce(vals[draws], axis=1); total = np.add.reduce(vals, axis=0)
            for name, col in [('soft_minus_hard', 1), ('soft_minus_shuffle_expected', 3), ('soft_minus_pooled', 4)]:
                answer = dict(mean_pp=float(100 * (total[2] - total[col]) / total[0]),
                    family_adjusted_descriptive_CI_pp=np.quantile(100 * (boot[:, 2] - boot[:, col]) / boot[:, 0], [tail, 1 - tail]).tolist())
                equal(answer, s['statistics'][dataset][pool][name]); checked_CIs += 1
            rp = [r['directions'][d][pool] for r in rrows for d in DIRECTIONS]
            reach_aggregate[dataset][pool] = {k: factor * sum(r[k] for r in rp) for k in rp[0]}
    # Recompute oracle accounting with an independent per-image set construction.
    with np.load(run / 'predictions.npz') as z:
        for t, r in zip(tasks, reach_rows):
            tid = t['task_id']; a = z[tid + '__hard_actions']; regions = z[tid + '__regions']
            for direction in DIRECTIONS:
                for pool in ['heldout', 'query']:
                    first = (25 if direction == 'B_to_C' else 0) if pool == 'heldout' else 50
                    count = 25 if pool == 'heldout' else 75
                    hc = []; ec = []; fc = []; variation = []
                    for j in range(count):
                        i = first + j; g = int(regions[i]); c = j // (5 if pool == 'heldout' else 15)
                        table = t['directions'][direction]['audit_regions'][g]
                        allowed = set(k for k, v in enumerate(table['hard_counts']) if v == max(table['hard_counts']))
                        predset = set(int(a[i, k]) for k in allowed)
                        hard = int(a[i, min(allowed)])
                        hc.append(hard == c); ec.append(c in predset); fc.append(c in set(a[i].tolist())); variation.append(len(predset) > 1)
                    v = r['directions'][direction][pool]
                    assert sum(variation) == v['eligible_predictions_differ']
                    assert sum(ec) == v['per_image_eligible_oracle_correct']
                    assert sum(fc) == v['per_image_full_oracle_correct']
                    assert sum(f and not e and not h for f, e, h in zip(fc, ec, hc)) == v['hard_wrong_correct_only_excluded']
    post = dict(posthoc=True, aggregate=reach_aggregate, episodes=reach_rows,
        interpretation='Diagnostic finite-action bounds use evaluation truth after predictions were frozen. They neither define a deployable selector nor prove absence of information outside these seven hard actions. Region-constant oracles share one action per region; image-wise oracles are more optimistic. No result changes the registered Brier policy.')
    write(run / 'action_space_accounting.json', post)
    write(run / 'aggregate_audit.json', dict(status='passed', independently_replayed_episode_pool_summaries=32,
        independently_replayed_dataset_pool_aggregates=10, independently_replayed_contrast_intervals=checked_CIs,
        scalar_Brier_group_and_frequency_controls=True, oracle_reachability_two_constructions=True,
        source_sha256=sha(__file__), summary_sha256=sha(run / 'summary.json'),
        action_space_sha256=sha(run / 'action_space_accounting.json'), GPU_seconds=0))
    result = dict(date='2026-10-23', status='completed_independently_audited', run=str(run.relative_to(ROOT)),
        source_pins={n: sha(run / n) for n in ['registration.json', 'predictions.npz', 'tasks.json', 'summary.json', 'audit.json', 'aggregate_audit.json', 'action_space_accounting_registration.json', 'action_space_accounting.json']},
        config=cfg, aggregate=s['aggregate'], statistics=s['statistics'], episodes=s['episodes'],
        posthoc_action_space=post,
        interpretation=dict(
            classification='Complete soft scores break many hard audit ties, but the fixed Brier tie-break has not added net new-image correctness over hard priority or pooled teacher fusion.',
            measurement='The centered unit-action softmax at fixed temperature1 is a declared score link, not fitted or validated calibration. This result cannot refute other links or conditional calibration.',
            control='Expected within-region label-shuffle Brier retains true hard eligibility and regional label counts. It removes only additional soft image-label association, is not label-free and is not expected performance of a randomized selector.',
            mechanism='More action identities, probability score improvement and actual class corrections are different quantities. Posthoc action-space bounds characterize the frozen selector constraints, not the complete teacher route.',
            boundary='Eight reused development tasks, two/domain. Extra B/C labels are diagnostic only. No fair original five-shot single-student gain or fresh confirmation; patient/lesion independence unverified. No new gate, calibration model, loss or hyperparameter selected.'),
        literature='docs/literature/teacher_soft_audit_20261023.json',
        GPU_seconds=0, new_neural_fits=0, new_readout_fits=0, new_visual_forwards=0,
        query_label_fitting=False, old_development=True, extra_audit_labels_diagnostic_only=True,
        new_method_claim=False, goal_complete=False)
    write(OUT.with_suffix('.json'), result)
    with OUT.with_suffix('.tsv').open('w') as f:
        w = csv.writer(f, delimiter='\t')
        w.writerow(['dataset', 'evaluation', 'n', 'native', 'pooled', 'hard', 'Brier_tie', 'shuffle_expected_tie', 'Brier_rescues', 'Brier_breaks', 'Brier_action_changes', 'Brier_prediction_changes', 'eligible_can_correct_hard', 'correct_only_excluded', 'eligible_region_oracle', 'full_region_oracle'])
        for dataset in DATASETS + ['target_all']:
            for pool in ['heldout', 'query']:
                v = s['aggregate'][dataset][pool]; r = reach_aggregate[dataset][pool]; p = v['policies']
                w.writerow([dataset, pool, v['n'], v['native_correct'], v['pooled_correct'], *[p[n]['correct'] for n in POLICIES],
                    *[p['brier_tie'][k] for k in ['rescues', 'breaks', 'action_changes', 'prediction_changes']],
                    *[r[k] for k in ['hard_wrong_eligible_can_correct', 'hard_wrong_correct_only_excluded', 'region_constant_eligible_oracle_correct', 'region_constant_full_oracle_correct']]])
    text = ['# 硬审核平局中的教师软分数', '',
        '2026年10月23日。固定8个旧ep0/1任务、A25联合CoOp＋视觉／文本LoRA学生（SDR关闭）、五个Qwen4-shot参照头、7个完整五类动作。导入baseline包含CoOp、LoRA、SDR，未修改导入代码。B25审核、C25评价，再反向；Q75只评价两条已冻结策略的正确率平均。额外25个审核标签仅作机制诊断，不是公平原5-shot方法。', '',
        '三条规则使用相同学生前二候选区域、相同硬正确数最优动作集合。H按原优先级破平局，S按Brier破平局，E按区域内标签置换的精确期望Brier破平局。E仍使用真实硬审核和区域类别比例，并非无标签／无知识对照，也不等于随机选择器的期望效果。', '',
        '每个完整动作logit独立中心化、单位化后，固定温度1得到概率；保持所有原首类预测。这是预先声明的测量映射，没有拟合温度，也没有证明概率校准。', '',
        '| 评价池 | 学生 | 平均教师融合 | H硬规则 | S Brier平局 | E置换期望平局 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        '| 另一池400条分配 | 272 | 279 | 277 | 277 | 279 |',
        '| Q600条 两策略正确数均值 | 407 | 426 | 423.5 | 422.5 | 422 |', '',
        'S相对H在另一池纠错5、改错5；Q纠错9、改错10（两策略均值）。另一池S−H为0pp，家族校正98.333%描述区间[−0.5,+0.5]；S−平均融合−0.5pp，[−1.5,+0.5]。Q对应−0.167pp，[−0.917,+0.583]和−0.583pp，[−1.417,+0.25]。8个旧任务的分层任务bootstrap不构成独立确认；零跨区间不是等效性证据。', '',
        'S相对H的Brier总和在另一池232.389→232.376，在Q为345.709→345.542，而分类正确数没有增加。无硬信息区域：另一池254条，H212、S213、E213；Q395.5条，H310.5、S308、E309。没有将Q上某个局部正向差异用来选择方法或分数映射。', '',
        '事后动作空间核算在保持全部预测不变的条件下登记。它区分换动作与换类别，并分别计算逐图oracle和每区域固定动作oracle；以下上界使用评估真值，只用于解释，不是可部署方法。']
    for pool, label in [('heldout', '另一池'), ('query', 'Q两方向均值')]:
        v = reach_aggregate['target_all'][pool]
        text += ['', f"{label}：硬最优集合内有{v['eligible_predictions_differ']:g}/{v['n']:g}条可以通过换动作改变预测；H错误中有{v['hard_wrong_eligible_can_correct']:g}条存在集合内正确动作，另有{v['hard_wrong_correct_only_excluded']:g}条正确动作仅存在于被排除集合。每区域固定动作oracle为{v['region_constant_eligible_oracle_correct']:g}，放开硬集合后为{v['region_constant_full_oracle_correct']:g}；更乐观逐图oracle分别{v['per_image_eligible_oracle_correct']:g}／{v['per_image_full_oracle_correct']:g}。"]
    text += ['', '这些界限不能证明分歧可从support识别，不能证明教师表征缺少其他可用信息。该固定Brier破平局未建立分类收益，也未否定校准、软分数或教师学习的一般路线。原审核已独立重放160张区域表、4800个策略预测、7000组概率；本次另用标量循环复核32张逐任务评价表、10张汇总表、30个预定区间及事后动作空间。GPU0、无新训练、读出拟合或视觉前向。']
    OUT.with_suffix('.md').write_text('\n'.join(text) + '\n')
    write(run / 'environment.json', dict(UTC=datetime.now(timezone.utc).isoformat(), python=sys.version,
        numpy=np.__version__, platform=platform.platform(), LD_LIBRARY_PATH_unset='LD_LIBRARY_PATH' not in os.environ,
        CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'), command=[sys.executable, *sys.argv], GPU_seconds=0))
    (run / 'pip-freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    shutil.copy2(__file__, run / 'source' / Path(__file__).name)
    write(run / 'curation_record.json', dict(command=[sys.executable, *sys.argv], source_sha256=sha(__file__),
        artifacts={str(OUT.with_suffix(ext).relative_to(ROOT)): sha(OUT.with_suffix(ext)) for ext in ['.json', '.md', '.tsv']},
        CPU_seconds=time.monotonic()-begin, GPU_seconds=0, goal_complete=False))
    print(json.dumps(dict(status='curated_and_audited', posthoc=reach_aggregate['target_all'], interval_replays=checked_CIs), ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--run', required=True); args = p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    curate(ROOT / args.run)
