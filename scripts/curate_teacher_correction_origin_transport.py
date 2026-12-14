"""Curate audited origin/retention controls with explicit exploratory boundaries."""
import argparse
import csv
import io
from pathlib import Path
from run_kd_readout_replication import ROOT,read,write,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run
    summary=read(run/'summary.json');audit=read(run/'audit.json');extra=read(run/'rollback_exploration.json');ea=read(run/'rollback_exploration_audit.json')
    assert audit['status']=='passed' and ea['status']=='passed' and ea['result_sha256']==sha(run/'rollback_exploration.json')
    assert read(run/'audit_registration.json')['summary_sha256']==sha(run/'summary.json')
    target=summary['aggregate']['target_all'];source=summary['aggregate']['source'];b=extra['aggregate']['target_all']['ridge']
    roll=b['rollback_to_reference'];other=[b[k] for k in ['joint_agrees_reference','different_without_rollback']]
    findings=dict(target_correct=target['correct'],source_correct=source['correct'],
        target_teacher_H=target['complementary']['teacher_rescues'],target_teacher_B=target['correct']['joint']+target['complementary']['teacher_rescues']-target['correct']['joint_teacher'],
        target_teacher_rescues_missed_by_both_individual_priors=target['complementary']['teacher_rescues_missed_by_both_individual_priors'],
        target_teacher_rescues_missed_by_both_prior_fusions=target['complementary']['teacher_rescues_missed_by_both_prior_fusions'],
        rollback_exploratory=dict(changed=roll['changed'],H=roll['rescues'],B=roll['breaks'],harm_rate=roll['breaks']/roll['changed'],
            other_changed=sum(v['changed'] for v in other),other_H=sum(v['rescues'] for v in other),other_B=sum(v['breaks'] for v in other),
            other_harm_rate=sum(v['breaks'] for v in other)/sum(v['changed'] for v in other)),
        origin_warning='Initial-text reference gives source22/24versustarget64/301restoration;frozen-ridge gives21/24versus145/301. Available decision reference changes interpretation. Source32functions never trained the existing value controller.',
        standardization_warning='At fixed source conditional rates,target opportunity mix predicts42.98percent initial-reference restoration rather than91.67percent. Source persistent-error denominator is9query assignments;source-bootstrap expected-share interval includes observed target share. No unique conditional mechanism identified.',
        policy_warning='Teacher and prior controls remain at query inference. No support identification,student distillation,causal forgetting mechanism or independent four-domain improvement is established.')
    dest=ROOT/'experiments/results/teacher_correction_origin_transport_20261023'
    fields=['cohort','task_id','reference','n','joint_correct','joint_teacher_correct','joint_initial_correct','joint_ridge_correct','X13_correct','persistent_n','persistent_rescues','lost_n','restoration_rescues','acquired_n','acquired_breaks','retained_n','retained_breaks']
    buf=io.StringIO();writer=csv.DictWriter(buf,fields,delimiter='\t');writer.writeheader()
    for r in summary['episodes']:
        for ref,st in r['strata'].items():
            row=dict(cohort=r['cohort'],task_id=r['task_id'],reference=ref,n=r['nq'])
            for m in ['joint','joint_teacher','joint_initial','joint_ridge','X13']:row[m+'_correct']=r['correct'][m]
            for label,name,kind in [('persistent','both_wrong','rescues'),('lost','lost','rescues'),('acquired','acquired','breaks'),('retained','retained','breaks')]:
                row[label+'_n']=st[name]['n'];row['restoration_rescues' if label=='lost' else label+'_'+kind]=st[name]['methods']['joint_teacher'][kind]
            writer.writerow(row)
    dest.with_suffix('.tsv').write_text(buf.getvalue())
    result=dict(status='completed_independently_audited_development_diagnostic',run=str(run.relative_to(ROOT)),registration_sha256=sha(run/'registration.json'),summary_sha256=sha(run/'summary.json'),
        audit_sha256=sha(run/'audit.json'),predictions_sha256=sha(run/'predictions.npz'),rollback_exploration_sha256=sha(run/'rollback_exploration.json'),rollback_audit_sha256=sha(run/'rollback_exploration_audit.json'),
        TSV_sha256=sha(dest.with_suffix('.tsv')),findings=findings,aggregate=summary['aggregate'],statistics=summary['statistics'],opportunity_standardization=summary['opportunity_standardization'],audit=audit,
        config=read(run/'registration.json')['config'],GPU_seconds=0,new_fits=0,new_visual_forwards=0,confirmation=False,new_method_claim=False,goal_complete=False)
    write(dest.with_suffix('.json'),result)
    lines=['# 源域与四域教师纠错来源及保留先验对照','',
        '2026年10月23日。复用32个miniImageNet源域验证函数及80个旧目标任务，固定原联合CoOp＋视觉／文本LoRA（SDR关闭）、Qwen视觉教师和X13判断器。没有新训练、图像前向、权重选择或目标无标签适配。以下为旧开发任务上的分类对照，教师仍在query推理时参与。','',
        '| 数据集 | 联合baseline | 加适配前文本CLIP | 加冻结CLIP岭回归 | 加Qwen教师 | 教师纠错／改错 |',
        '| --- | ---: | ---: | ---: | ---: | --- |']
    for name in [*result['config']['datasets'],'target_all']:
        g=summary['aggregate'][name];correct=g['correct'];n=g['n'];h=g['complementary']['teacher_rescues'];bad=correct['joint']+h-correct['joint_teacher']
        vals=[100*correct[m]/n for m in ['joint','joint_initial','joint_ridge','joint_teacher']]
        lines.append('| '+('四域平均' if name=='target_all' else name)+' | '+' | '.join(f'{v:.2f}%' for v in vals)+f' | {h}／{bad} |')
    lines+=['',
        '相同的固定融合规则下，Qwen教师相对联合baseline多对126/6000，即+2.10pp；相对联合＋冻结岭回归多对119/6000，即+1.983pp，配对描述95%区间[1.183,2.767]pp。四个数据集的该对照差值均为正。单纯混合适配前文本分类则少对411/6000。这不证明所有先验保护方法失效，也不是单学生学到教师知识。','',
        '教师的301次纠错中，有117次适配前文本分类与冻结特征分类器都错误；另有140次两个“联合＋先验”固定融合对照都未纠正。这些是相对具体分类函数的额外决策帮助，不是信息论上的新知识证明。','',
        '恢复旧判断的比例随参照改变：以文本初始模型为参照，源域22/24、目标64/301；以冻结岭回归为参照，源域21/24、目标145/301。因此不能仅凭文本分类失败就称冻结CLIP没有判别信息。32个源域联合函数只是验证探针，没有用于拟合既有判断器，不能据此认定其训练学到了“恢复捷径”。','',
        '机会组成解释了部分原始差异：按目标中各类错误的数量重加权源条件纠错率，文本参照下预期恢复比例约42.98%，而非源域的91.67%；实际目标为21.26%。源域“初始与联合都错”仅9条query分配，描述性重采样的预期恢复比例范围[19.34%,100%]，7/4000次重采样分母为零并明确记录。不能认定剩余差异已证明新的跨域机制。','',
        '事后探索经独立逐图复算：“联合不同意冻结岭回归，教师融合退回岭回归类别”的349次改变中，纠错145、改错69；改错率19.77%，其余改变为22.46%。退回旧判断没有显示特殊的有害富集，总体净纠错仍为+76。当前数据不支持据此一刀切拒绝教师或保护全部学生变化。事后分组不能作为独立确认。','',
        'MPT（AAAI2026）已研究负翻转、旧／新模型双源焦点蒸馏，TRACER（ICML2026）已研究保留预训练结构与任务学习；这些大概念不构成新意。MPT依赖训练标注判断教师正确性，且区分旧／新类别；其条件不能直接替换为我们同五个新类别的query正确性。IT的长序列EMA机制和BN校准也不是本episodicCLIP的已证原因。','',
        f"完整审核覆盖112个函数、1120条方法路径、6800条query分配、896个参照分层单元和全部预定重采样；GPU为0。不同query图片：源域{source['unique_query_images']}、四目标合计{target['unique_query_images']}；重复图片及旧任务暴露限制独立性，医学患者级独立性仍未建立。主分析与事后分组、输入／代码／环境／命令哈希及逐任务结果均保留。",'',
        '当前证据保留教师的额外分类价值，同时收紧了两种解释：大量恢复旧判断的源域现象不等于控制器已学会这种策略；退回冻结类别也不是足够的有害教师判据。没有据此选定新损失或门控。']
    dest.with_suffix('.md').write_text('\n'.join(lines)+'\n');print(str(dest.with_suffix('.md').relative_to(ROOT)))


if __name__=='__main__':main()
