"""Curate inspected reference-budget results; preserve primary and posthoc scope."""
import argparse
import csv
from pathlib import Path
import platform
import subprocess
import sys
from datetime import datetime,timezone
from run_kd_readout_replication import ROOT,read,write,sha


def main(run):
    s=read(run/'summary.json');a=read(run/'audit.json');tr=read(run/'transition_results.json');reg=read(run/'registration.json')
    assert a['status']=='passed' and a['SVD_head_replays']==2160 and tr['status']=='passed_scalar_replay'
    cfg=reg['config'];prefix=ROOT/'experiments/results/teacher_reference_budget_20261023'
    posthoc_inputs=[ROOT/cfg['target_feature_run']/'images.json',ROOT/cfg['source_native_run']/'registration.json',ROOT/cfg['source_feature_run']/'metadata.json']
    failure=ROOT/cfg['technical_recovery_from'];posthoc_inputs += [failure/'registration.json',failure/'technical_failure.json']
    write(run/'provenance_addendum.json',dict(UTC=datetime.now(timezone.utc).isoformat(),scope='Additional provenance pins after outcomes; not a preregistration or new fit.',
        hashes={str(p):sha(p) for p in posthoc_inputs},feature_input_hashes_already_frozen=True,raw_images_not_redecoded_this_turn=True,
        historical_image_and_parameter_audits_reused=True,technical_failure_preserved=str(failure)))
    frozen=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True);(run/'pip-freeze.txt').write_text(frozen)
    write(run/'environment.json',dict(platform=platform.platform(),python=sys.version,executable=sys.executable,GPU_used=False,
        cached_feature_environments=[str(ROOT/cfg[k]/'metadata.json') for k in ['source_feature_run','target_feature_run']],pip_freeze_sha256=sha(run/'pip-freeze.txt')))
    record=dict(status='completed_independently_audited_and_interpreted',run=str(run.relative_to(ROOT)),
        date='2026-10-23',main_question='Which teacher changes yield extra new-image corrections beyond the matched student under shared support?',
        registration_sha256=sha(run/'registration.json'),summary_sha256=sha(run/'summary.json'),audit_sha256=sha(run/'audit.json'),scores_sha256=sha(run/'scores.npz'),
        transition_sha256=sha(run/'transition_results.json'),transition_registration_sha256=sha(run/'transition_registration.json'),
        source_hashes=reg['source_hashes'],aggregate=s['aggregate'],contrasts=s['contrasts'],
        evidence=[
            'On eight old target tasks, mean standalone-teacher five-to-seven gain is +1.8667pp with fixed sum penalty and +1.8pp with fixed mean penalty; fusion changes are -0.0667pp and -0.7pp. Domain composition contributes; this is not a universal within-task causal claim.',
            'Among 59 query assignments on which all original five four-shot heads agree incorrectly, fifteen-shot point heads repair16 with sum penalty or9 with mean penalty. This does not certify the unrepaired cases irreducible or establish novel uncertainty theory.',
            'Five-to-fifteen standalone teacher gains are +5pp or+3.5pp, while fixed fusion gains +1.5pp under both penalties. Added reference labels are diagnostic only.',
            'ChestX five-to-fifteen teacher improves+6pp under sum penalty but fusion-0.6667pp; mean penalty gives teacher+4.6667pp,fusion+2.6667pp. Readout/regularization materially affects the utility conclusion; no convention is selected on these outcomes.',
            'Posthoc same-top1 transition accounting yields target seven-vs-five rescues/breaks5.8/8.2 with sum penalty and4.6/10.2 with mean penalty, averaged across five orders. This extends the already documented score-interface warning,not a new normalization mechanism.'
        ],
        limitations=['Old exposed development tasks; target2tasks/domain,600queryassignments,not600independentimages.',
            'Source32functions share16focalclasses and queryimages; order replicates do not multiply sample size.',
            'No patient/lesion-level generalization verified. No new student training or fairfive-shotaccuracy gain.',
            'At terminal reference count all orders use same bank,so vanishing variation is mechanical.',
            'Reference count intervention does not identify representation absence,labelambiguity,classdifficulty or readout misspecification.',
            'No gate,temperature,KDloss or checkpoint selected. Generic selectiveKD and uncertainty methods are priorart.'],
        interpretation='Reference estimation contributes to some errors,but teacher accuracy and within-A unanimity are insufficient alone to establish beneficial guidance for the fixed receiver. Preserve reference/readout alternatives and single-student acquisition as separate links.',
        GPU_seconds=0,new_neural_fits=0,new_visual_forwards=0,new_formal_ridge_heads=2160,failed_recovery_ridge_heads=50,new_method_claim=False,goal_complete=False)
    write(prefix.with_suffix('.json'),record)
    fields=['dataset','penalty','references_per_class','teacher_accuracy_pct','fusion_accuracy_pct','fusion_rescues_mean','fusion_breaks_mean','unanimous_wrong_n','unanimous_wrong_repaired_mean']
    with prefix.with_suffix('.tsv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields,delimiter='\t');w.writeheader()
        for dataset,g in s['aggregate'].items():
            for penalty,ns in g['conditions'].items():
                for n,v in ns.items():w.writerow(dict(dataset=dataset,penalty=penalty,references_per_class=n,teacher_accuracy_pct=v['teacher_accuracy_pct'],fusion_accuracy_pct=v['fusion_accuracy_pct'],fusion_rescues_mean=v['fusion_rescues_mean'],fusion_breaks_mean=v['fusion_breaks_mean'],unanimous_wrong_n=v['four_unanimous_wrong_n'],unanimous_wrong_repaired_mean=v['four_unanimous_wrong_repaired_mean']))
    text='''# 固定 query 的教师参考样本数量诊断

2026年10月23日。复用32个miniImageNet源域函数与四域各2个旧目标任务。冻结Qwen视觉特征、联合CoOp＋视觉／文本LoRA学生（SDR关闭）与query，仅改变教师分类器的参考图片。1／2／4张取自原A，5张为完整A；7张保留A并增加2张独立参考。目标域另测10／15张。额外标签只用于机制诊断，不是公平5-shot方法收益。全部任务均已暴露。

下表是固定求和损失正则化下的准确率差，单位为百分点；每个任务先平均五个预定参考次序，再汇总。

| 数据集 | 教师5→7 | 融合5→7 | 教师5→15 | 融合5→15 |
| --- | ---: | ---: | ---: | ---: |
'''
    for name in ['source',*cfg['datasets'],'target_all']:
        c=s['contrasts'][name];vals=[]
        for n in [7,15]:
            for fam in ['teacher','fusion']:
                v=c.get('fixed_sum_penalty__'+fam+'__'+str(n)+'_minus_5');vals.append('—' if v is None else f"{v['mean_pp']:+.2f}")
        label={'source':'miniImageNet validation','target_all':'四目标域平均'}.get(name,name)
        text+='| '+label+' | '+' | '.join(vals)+' |\n'
    text+='''
控制正则化：另一预定方式让惩罚随参考数增长，固定每个样本平均损失的相对强度。四域5→7教师+1.80pp、融合−0.70pp；5→15教师+3.50pp、融合+1.50pp。ChestX的5→15融合结论由−0.67变为+2.67pp，不能选择其中较好的结果作为方法或宣称纯粹的参考数量机制。每域只有两个旧任务，完整逐任务变化与源域描述性聚类区间在JSON／原始summary中。

原五个4-shot头一致答错的目标query分配有59条；加入独立参考至15张，分别纠正16条或9条（两种正则化的结果，不是置信区间）。这说明原A内一致不能保证这些判断正确，但不能证明其余错误缺少视觉信息或不可消除。源域对应14条中，增至7张纠正2条。终端参考数使用整个银行，次序间方差为零是构造结果，不能解释成可靠性认证。

教师准确率提高与融合收益没有同步变化，部分来自数据集组成。事后逐图转移核算进一步确认：5→7时，在教师首选类别未变的分配中，融合仍会纠错／改错，固定求和惩罚为5.8／8.2，固定平均惩罚为4.6／10.2（五次序平均）。这是分数变化影响当前接收者的现象，延续已有全类读出研究，不包装成新的归一化机制，也不据此只保留硬标签。

2026年的CaRE-KD已研究相对置信度与MC-dropout拒绝蒸馏；其扰动不是少样本参照变化。另一2026预印本《Epistemic Uncertainty Is Not the Reducible Kind》强调不确定性的可消除性取决于采样机制，但其离采样支持集构造不能直接用于本实验。阅读范围及四要素问题卡固定在`docs/literature/teacher_reference_budget_20261023.json`。

全部2160个分类器用独立SVD公式复算，最大logit差4.37e−14；6480条标量方法路径、全部预定对照及源域重采样通过，原40函数教师概率与融合动作重放一致。事后20000条query×次序转移记录另作逐项复算。没有新增GPU、神经训练或图片前向。一次早期准备路径错误与一次历史折叠重放错误已保留，后者在查询真值核算前停止，恢复后重新登记。

当前证据支持继续区分参考估计误差、具体教师比较对学生的额外价值、以及学生能否在新图执行。没有选定新门控、蒸馏损失或新的正则化设置；没有独立确认或单学生提分。
'''
    prefix.with_suffix('.md').write_text(text)
    write(run/'curation_record.json',dict(command=[sys.executable,*sys.argv],script_sha256=sha(Path(__file__)),artifacts={str(prefix.with_suffix(ext)):sha(prefix.with_suffix(ext)) for ext in ['.json','.md','.tsv']},goal_complete=False))
    print(dict(record=str(prefix.relative_to(ROOT)),GPU_seconds=0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();main(ROOT/args.run)
