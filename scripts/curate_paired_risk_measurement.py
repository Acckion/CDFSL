"""Curate audited finite evidence without rewriting historical results."""
import csv
import json
from pathlib import Path
import sys

from paired_risk_measurement import ROOT, read, sha, write


def main():
    run=ROOT/sys.argv[1];s=read(run/'summary.json');a=read(run/'audit.json')
    assert a['status']=='passed' and a['summary_sha256']==sha(run/'summary.json')
    assert a['outputs_sha256']==sha(run/'outputs.npz')
    target=ROOT/'experiments/results/paired_risk_measurement_20261023.json'
    table=target.with_suffix('.tsv');md=target.with_suffix('.md')
    episodes=[]
    for r in s['episodes']:
        episodes.append({k:r[k] for k in ['task_id','dataset','episode_id','query_assignments','coupling','audit_moments','audit_reference']})
    cache=[]
    for name in sorted(set(r['old_run'] for r in s['cache_inventory'])):
        rows=[r for r in s['cache_inventory'] if r['old_run']==name]
        cache.append(dict(run=name,existing_query_heads=len(rows),query_head_assignments=75*len(rows),
            scores_bitexact=sum(r['scores_bitexact'] for r in rows),maximum_absolute_score_difference=max(r['score_max_absolute_error'] for r in rows),
            **{k:sum(r[k] for r in rows) for k in ['native_prediction_changes','fusion_prediction_changes','old_native_correct','new_native_correct','old_fusion_correct','new_fusion_correct']}))
    interpretation=dict(
        pairing='Changing teacher/student coupling at fixed individual head marginals changes fusion accuracy by+0.426667pp on average in these eight old tasks; changes vary by domain/task. Direct teacher replacement has invariant net accuracy, so error overlap alone is not incremental utility. Pairing alters joint training-reference coverage20versus25, not a uniquely identified shared-bias intervention.',
        audit_sampling='For independent25-image audit samples from the fixed query pools, gain SD is4.904954pp averaged across eight tasks and6.061693pp in ISIC episode1. The exact finite distribution preserves classes and fold functions. It is not the sampling distribution of the original dependent CV procedure.',
        hard_case='ISIC episode1 query-reference mean fusion gain+5.333333pp has central95percent reference range[-4,+16]pp. Its actual support gain-16pp lies in the extreme lower reference tail, mass0.000352154853. This is neither a calibrated p-value nor proof of systematic CV bias because the case was selected and query is a finite conditional pool. Simple iid-like audit noise cannot be declared the established cause of this case.',
        heterogeneity='CropDiseases episode0 fixed-query reference has no negative fusion events, yet support gain is negative. ChestX episode0 has a much wider audit range[-16,+8]pp and actualsupport+12pp. A single pooled variance narrative is inadequate; neither extreme cases nor these eight tasks establish population rates.',
        cache_availability_correction='The older within5shot_reference_pairing run already contains all40 native4 query heads; the support_subbagging run contains24. Latest versus old40 native top1 predictions all agree; four fusion decisions differ, old/new correct2095/2094 of3000 head/image assignments. ISIC episode1 outcomes agree exactly. The recent211.185725s extraction repeated an existing information inventory; preserve actual cost and original scores, and inventory caches before future inference. Numeric discrepancy cause was not isolated here.',
        research_status='No new risk selector, KD loss, neural method or stable four-domain student improvement. The fixed-function audit model and reference-head coupling contrast constrain explanations, but original-support conditional dependence and composition remain unseparated. Do not stop the broad teacher idea or launch another component merely from these observations.',
        unresolved_mechanism='An independently sampled audit of fixed hypotheses and a cross-fit audit whose other images construct those hypotheses have different conditional dependence. Existing CV literature already covers the broad distinction. Any subsequent diagnostic must isolate a concrete support-conditioning effect beyond this descriptive difference; no new gate/loss/GPU job selected.')
    result=dict(date='2026-10-23',status='completed_audited_and_interpreted',run=str(run.relative_to(ROOT)),
        summary_sha256=sha(run/'summary.json'),audit_sha256=sha(run/'audit.json'),registration_sha256=sha(run/'registration.json'),
        source='scripts/paired_risk_measurement.py',source_sha256=sha(ROOT/'scripts/paired_risk_measurement.py'),
        audit_source='scripts/audit_paired_risk_measurement.py',audit_source_sha256=sha(ROOT/'scripts/audit_paired_risk_measurement.py'),
        curation_source=str(Path(__file__).resolve().relative_to(ROOT)),curation_source_sha256=sha(Path(__file__)),
        configuration='experiments/configs/paired_risk_measurement.json',configuration_sha256=sha(ROOT/'experiments/configs/paired_risk_measurement.json'),
        aggregate=s['aggregate'],episodes=episodes,cache_inventory_summary=cache,interpretation=interpretation,
        resources=dict(main=s['resources'],audit_CPU_seconds=a['CPU_wall_seconds'],audit_peak_host_RSS_bytes=a['peak_host_RSS_bytes']),
        independent_audit={k:v for k,v in a.items() if k not in ['command']},
        additional_labeled_images=0,target_query_labels_used_for_fitting=False,old_query_labels_used_for_descriptive_analysis=True,
        independent_confirmation=False,new_method_claim=False,goal_complete=False)
    write(target,result)
    with table.open('w') as f:
        fields=['dataset','episode_id','matched_query_gain_pp','permutation_pairing_delta_pp','support_gain_pp','audit_gain_SD_pp','audit_gain_lower_reference_pp','audit_gain_upper_reference_pp','lower_reference_mass_at_actual_support']
        w=csv.DictWriter(f,fieldnames=fields,delimiter='\t');w.writeheader()
        for r in episodes:
            g=r['audit_moments']['gain'];ref=r['audit_reference']
            w.writerow(dict(dataset=r['dataset'],episode_id=r['episode_id'],matched_query_gain_pp=r['coupling']['diagonal_gain_pp'],
                permutation_pairing_delta_pp=r['coupling']['uniform_permutation_minus_diagonal_pp'],support_gain_pp=ref['support_fusion_gain_pp'],
                audit_gain_SD_pp=g['SD_pp'],audit_gain_lower_reference_pp=g['central95_reference_pp'][0],audit_gain_upper_reference_pp=g['central95_reference_pp'][1],
                lower_reference_mass_at_actual_support=ref['reference_mass_gain_at_or_below_observed']))
    lines=['# 固定教师学生配对与少量审核的风险测量','',
        '2026年10月23日。沿用 CropDiseases、EuroSAT RGB、ISIC 2018 Task 3、ChestX 的8个旧开发任务；联合学生为CoOp加视觉／文本LoRA，SDR关闭。模型、参考图像和预测全部复用，目标query标签仅用于描述性核对。',
        '', '固定5个学生与5个教师，穷举120种一一配对；每个模型的边际权重及单独准确率保持相同。均匀配对期望比原对应配对高0.426667pp，不能称为单个新分类器的提升。对角配对共享20张训练support，非对角共享15张、联合覆盖25张；改变的信息覆盖仍妨碍将其归为纯粹的共享偏差效应。',
        '', '另固定各折函数，从每类15张query中不放回抽5张，分别分给5折，形成25张审核图。每类精确枚举360360种有序选择，联合直方图在5类间卷积；独立审核用另一种枚举、FFT卷积和显式不重复样本乘积核对。没有Monte Carlo近似。',
        '', '| 数据集与旧任务 | 相同函数query融合增益 | 改变配对的差值 | 原support增益 | 25张审核增益SD | 审核中央95%参考范围 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in episodes:
        g=r['audit_moments']['gain'];lo,hi=g['central95_reference_pp']
        lines.append(f"| {r['dataset']} ep{r['episode_id']} | {r['coupling']['diagonal_gain_pp']:+.2f}pp | {r['coupling']['uniform_permutation_minus_diagonal_pp']:+.2f}pp | {r['audit_reference']['support_fusion_gain_pp']:+.0f}pp | {g['SD_pp']:.2f}pp | [{lo:+.0f},{hi:+.0f}]pp |")
    lines += ['', 'ISIC 2018 Task 3 episode1的原support为−16pp，而固定query参考分布均值+5.33pp、中央95%范围[−4,+16]pp。达到≤−16pp的参考质量为0.000352，但不能当作p值：病例经过挑选、query池有限，原OOF图像还参与构建其他折模型，条件依赖不同。这表明不能直接宣布“小样本抽样波动已经解释了反转”，也没有证明共享support偏差。',
        '', '2026年10月23日缓存可用性更正：较早within5shot_reference_pairing已有全部40折query分数，support_subbagging已有24折。与最近重放相比，40折共3000条native top1全部相同；4条融合决策不同，旧／新正确2095／2094，ISIC episode1完全一致。此前缓存盘点不足，最近211.19秒GPU推理重复了已有信息；原始资源和分数均保留，未将数值差异归因于未经控制的具体原因。',
        '', '本轮主CPU3.35秒，独立审核1.71秒，GPU0、新拟合0；200个教师学生配对、960个一一配对结果、40个整数量化直方图和64个旧缓存比较审核通过。600次query分配被重复用于不同模型，不是15000张独立图像。',
        '', '研究边界：已把固定模型配对、独立审核测量波动与原OOF过程的条件依赖分开。尚未识别最后一项的具体因果机制，没有选择新门控或损失；这些旧任务不构成独立确认。',
        '', '配置、命令、环境、数据／模型来源和逐任务结果保存在同名JSON及原始run登记中；原始预测不进入Git。']
    md.write_text('\n'.join(lines)+'\n')
    write(run/'curation_registration.json',dict(curated=str(target.relative_to(ROOT)),curated_sha256=sha(target),
        table=str(table.relative_to(ROOT)),table_sha256=sha(table),document=str(md.relative_to(ROOT)),document_sha256=sha(md),
        curation_source_sha256=sha(Path(__file__))))
    print(str(target.relative_to(ROOT)))


if __name__=='__main__':main()
