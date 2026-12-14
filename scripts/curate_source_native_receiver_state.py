"""Curated source receiver-program diagnostic; no method-selection operation."""
import argparse
import csv
import io
from pathlib import Path
from run_kd_readout_replication import ROOT, read, write, sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run
    audit=read(run/'audit.json');assert audit['status']=='passed'
    summary=read(run/'summary.json');reg=read(run/'registration.json')
    origin=read(run/'posthoc_correction_origin.json');origin_audit=read(run/'posthoc_correction_origin_audit.json')
    assert origin_audit['status']=='passed' and origin_audit['posthoc_result_sha256']==sha(run/'posthoc_correction_origin.json')
    assert read(run/'audit_registration.json')['summary_sha256']==sha(run/'summary.json')
    dest=ROOT/'experiments/results/source_native_receiver_state_20261023';tsv=io.StringIO()
    fields=['task_id','mode','focal_class','receiver','n','teacher_correct','baseline_correct','fusion_correct','changed','rescues','breaks','both_wrong','C13_correct','X13_correct','X13_accepted','X13_Brier_sum']
    writer=csv.DictWriter(tsv,fields,delimiter='\t');writer.writeheader()
    for ep in summary['episodes']:
        for receiver,v in ep['receivers'].items():
            row={k:ep[k] for k in ['task_id','mode','focal_class']};row.update(receiver=receiver,n=25,teacher_correct=ep['teacher_correct'])
            row.update({k:v[k] for k in ['baseline_correct','fusion_correct','changed','rescues','breaks','both_wrong']})
            row.update(C13_correct=v['methods']['C_class']['correct'],X13_correct=v['methods']['X_class']['correct'],
                X13_accepted=v['methods']['X_class']['accepted'],X13_Brier_sum=v['methods']['X_class']['changed_Brier_sum'])
            writer.writerow(row)
    dest.with_suffix('.tsv').write_text(tsv.getvalue())
    result=dict(status='completed_independently_audited_source_diagnostic',run=str(run.relative_to(ROOT)),
        registration_sha256=sha(run/'registration.json'),summary_sha256=sha(run/'summary.json'),audit_sha256=sha(run/'audit.json'),
        predictions_sha256=sha(run/'predictions.npz'),tsv_sha256=sha(dest.with_suffix('.tsv')),
        posthoc_correction_origin=origin['aggregate'],posthoc_correction_origin_sha256=sha(run/'posthoc_correction_origin.json'),
        posthoc_origin_audit_sha256=sha(run/'posthoc_correction_origin_audit.json'),
        aggregate=summary['aggregate'],contrasts=summary['contrasts'],audit=audit,protocol=reg['config'],
        scope='Source miniImageNet only.32 reused validation task functions;800 query assignments, not800 independent images. No target evaluation, teacher/risk refit, or single-student distillation gain.',
        failed_prepare_run='experiments/runs/20261022T235007_604202Z_source_native_receiver_state',
        failed_prepare_GPU_seconds=0,failed_prepare_CPU_elapsed_unrecorded=True,confirmation=False,new_method_claim=False,goal_complete=False)
    write(dest.with_suffix('.json'),result)
    lines=['# 实际源域联合适配后的教师纠错价值','',
        '2026年10月23日。miniImageNet源域验证集的16个焦点类别，各取首个既有任务并保留随机／相似类别两种组合，共32个任务函数。相同25张support、25张query、Qwen视觉教师和C13／X13风险模型；只改变学生分类程序。联合模型为原CoOp＋视觉／文本LoRA，100步，SDR关闭。','',
        '| 学生 | 原分类准确率 | 直接融合准确率 | X13选择后准确率 | 融合纠错／改错 | 改变数 | X13条件Brier |',
        '| --- | ---: | ---: | ---: | --- | ---: | ---: |']
    for name,title in [('ridge','冻结CLIP＋岭回归'),('initial','适配前CLIP文本分类'),('joint','联合CoOp＋LoRA')]:
        v=summary['aggregate']['all']['receivers'][name];m=v['methods']['X_class']
        lines.append(f"| {title} | {v['baseline_accuracy']:.2f}% | {v['fusion_accuracy']:.2f}% | {m['accuracy']:.2f}% | {v['rescues']}／{v['breaks']} | {v['changed']} | {m['changed_Brier']:.4f} |")
    tr=summary['aggregate']['all']['transitions']['initial_to_joint']
    lines+=['',f"适配前后：原错后对{tr['initial_wrong_new_correct']}、原对后错{tr['initial_correct_new_wrong']}。仅适配前触发融合{tr['old_only_changed']}、仅适配后{tr['new_only_changed']}；两者都触发{tr['both_changed']}，其中有相同有序类别比较{tr['same_ordered_changed_pair']}。全部800条query分配保留。",'',
        '本队列没有出现“换成实际联合适配后，固定判断器反而明显失效”的预期现象。X13对联合模型只拒绝28次改变中的1次，比直接融合多对1条；相对同任务同接受数随机选择的超额纠错为0，不能据此称其学会了有效筛选。条件Brier下降也涉及不同的改变群体；相同有序类别比较仅3条，不足以判断同一建议的信任关系是否改变。',
        '',f"事后分解并经独立逐图真值表复核：联合模型的24次教师纠错中，{origin['aggregate']['rescues_initial_already_correct']}次对应适配前CLIP已经答对的图片，仅{origin['aggregate']['rescues_initial_also_wrong']}次对应适配前也错误的图片。联合模型相对初始模型新答对15条、新答错36条。适配前CLIP＋同一教师为98.125%，高于联合模型＋教师97.0%。因此本有限源域队列的教师收益大量恢复了适配前正确判断；这不等同于证明教师没有提供新信息，或证明四个目标域具有同一机制。保留先验／学习新知识的区分已有CoMuCo等先例，不作为新概念贡献。",'',
        '条件Brier分别在各学生触发融合的图片上计算，分母和错误组成可不同；不能直接当作同批风险标签上的因果效果。适配前后相同有序类别比较的补充统计、完整转换表及按焦点类别的描述性区间见JSON。',
        '', '教师为同一五个4-shot读出头的概率均值。源域教师错误覆盖、分类头语义、学生能力和有限样本均为竞争解释。这里没有训练新门控、没有证明源域匹配足以修复医学域错误，也没有单学生蒸馏或四域提分结论。',
        '',f"核验：独立SVD重建160个教师头、32个冻结分类器，全部192个风险评分单元与64个转换表复核；1600次像素分配对应{audit['unique_raw_images']}张不同源图。32组适配权重哈希核对通过。GPU烟雾／正式消耗{audit['resources']['smoke']['elapsed_seconds']:.2f}／{audit['resources']['formal']['elapsed_seconds']:.2f}秒。准备阶段SDR文件路径错误发生在GPU前，失败目录保留；恢复后才登记和训练。",'',
        '这些源域任务和图片经过反复使用，区间只描述本队列，不能当作独立确认。完整设置、语义类别映射、数据／代码／权重哈希、命令、环境和逐任务输出均在run目录。']
    dest.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print(str(dest.with_suffix('.md').relative_to(ROOT)))


if __name__=='__main__':main()
