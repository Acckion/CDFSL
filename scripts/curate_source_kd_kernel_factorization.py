"""Curate the audited kernel-factorization diagnostic without selecting a method."""
import csv
from io import StringIO
from source_visual_relation_kd import ROOT,read,write,sha
from source_kd_kernel_factorization import CONFIG,GRID

cfg=read(CONFIG);run=ROOT/cfg['parent_run'];a=read(run/'kernel_factorization.json');audit=read(run/'kernel_factorization_audit.json')
assert audit['status']=='passed_independent_primal_SVD_scores_cells_aggregates_and_intervals'
assert audit['result_sha256']==sha(run/'kernel_factorization.json')
assert audit['scores_sha256']==sha(run/'kernel_factorization_scores.npz')
result={k:v for k,v in a.items() if k!='rows'}
result.update(status='completed_independently_audited_development_diagnostic',
              per_task_result=str((run/'kernel_factorization.json').relative_to(ROOT)),
              per_task_result_sha256=sha(run/'kernel_factorization.json'),
              independent_audit=str((run/'kernel_factorization_audit.json').relative_to(ROOT)),
              independent_audit_sha256=sha(run/'kernel_factorization_audit.json'),
              curation_script_sha256=sha(__file__))
result['interpretation']={
 'source_function':'Source-validation teacher ridge score MSE decreases25.4303%afterrealKD. Closer task scores are measurable;this doesnot show useful ranking acquisition or improved classification.',
 'support_rule_substitution':'TeacherSScoefficients with realstudentQS lowerfrozen accuracy4.7667pp inall4domains;afterjoint adaptation differenceis-0.1167pp with97.5%CI[-0.5833,+0.3502]. This specific coefficient replacement doesnotrepairthedeficit;not equivalenceor rejectionofallreadoutcompatibility.',
 'missing_query_relations':'On369allocations where nativejoint andnativefrozenarewrong butteacheriscorrect,realjointstudentQS/studentSS gets88correct;teacherQS/studentSS gets230;studentQS/teacherSS gets85. Teacher queryinformationremainsusefulinthisfiniteoracleconditionedsubset,notasupport-selectableclassifier.',
 'opportunity_cost':'Acrossall6000allocations,realjointteacherQS/studentSS adds195netcorrections but551netadditionalbreaks versusrealjointstudentQS/studentSS,andfalls64.6833to58.75%. Hybridkernelincompatibility cancontribute;notallharmisproventeachererror.',
 'scope':'Crossedblocks neednotformonepositive-semidefinitejointkernelanddonotidentifyaneuraltrainingcause. Grid10isavalidteacher-support-onlyclassifiercontrol;grid01requiresqueryteacherfeatures. Originaltextbaseline66.0667%isnotvisualridge66.0333%. Alloldtasksaredevelopmentdata.',
 'decision':'No block-specific neuralmethod selected. Do notlaunchplainteachercoefficientreuseorclaimglobalfunctionalMSEasamethodselectioncriterion. Keepnew-imageincrementalcomparisonacquisitionanddamageontheonesinglechain.',
 'existing_collapse_evidence':'The80taskcross_prediction_collapse_20261020studyshowedwithinclasscontractionwithoutmeetingitsnear-redundancycriterion. Currentcoefficientresultsneitherestablishcollapseharmnorjustifyavariance-preservationloss;do not rerun that old explanation as a new idea.',
 'goal_complete':False}
stem=ROOT/'experiments/results/source_kd_kernel_factorization_20261023'
write(stem.with_suffix('.json'),result)
buf=StringIO();w=csv.writer(buf,delimiter='\t');w.writerow(['scope','group','bank','teacherQS_teacherSS','studentQS_teacherSS','teacherQS_studentSS','studentQS_studentSS'])
for scope,groups in a['groups'].items():
 for group,banks in groups.items():
  for bank,v in banks.items():w.writerow([scope,group,bank,*[v['accuracy_pp'][g] for g in GRID]])
stem.with_suffix('.tsv').write_text(buf.getvalue())
table='\n'.join('| '+bank+' | '+' | '.join(f"{v['accuracy_pp'][g]:.2f}%" for g in ['11','10','01','00'])+' |' for bank,v in a['target'].items())
report='''# 任务关系与 support 分类规则交叉诊断

2026年10月23日。固定现有224个源任务和80个目标开发任务，所有读出均采用原有support单位化、中心化、RMS缩放、lambda1岭回归及均衡类别先验。教师为相同Qwen原始视觉特征的完整5-shot读出。没有GPU、视觉前向、神经训练、额外目标数据或query标签拟合。

将 Z=K_QS(K_SS+I)^−1(Y−0.2)+0.2 中的query–support关系和support分类系数分别取自学生或教师。四种组合全部预先固定；老师query关系只作诊断。借用教师support系数的格子仅需教师处理support，但不因此构成新方法。这个操作不是对实际神经训练轨迹的因果干预，混合块也未必构成同一个合法联合核。

| 学生特征 | 全学生 | 学生关系＋教师系数 | 教师关系＋学生系数 | 全教师 |
| --- | ---: | ---: | ---: | ---: |
'''+table+'''

表中全部为视觉岭回归。原联合主终点文本分类为66.07%，原联合视觉岭回归为66.03%；两者不能混称。

教师support系数未修复真实源域蒸馏的冻结分类：差值−4.767pp，描述97.5%区间[−5.983,−3.583]，四域均下降。真实联合特征上的差值为−0.117pp，区间[−0.583,+0.350]，不认定等效，也不据此排除所有读出或训练期耦合机制。

在原联合与原冻结都错、教师对的369次query分配中，真实联合的全学生读出判对88；只换教师support系数为85；保留学生系数、换教师query关系则为230。这个固定子集指出尚未通过学生关系表达的可用教师信息；它使用query结果定义子集，不能成为预测时的选择器。

在全部6000次分配上，后一种替换从64.68%降至58.75%：相对原联合文本baseline的纠错计数由327升至522，改错由410升至961，即净多纠错195、净多改错551。混合关系与系数不兼容也可能产生伤害，不能把全部差值归因于教师本身出错。

源验证上，真实蒸馏使教师打分函数MSE下降25.43%，但准确率仍为96.00%，原冻结96.17%、教师96.92%。因此既不宜说完全没学到任务函数，也不能用均方打分更近替代新增类别判断的获得。

这次检查没有支持直接借用教师support系数作为修复。仍需解释：教师哪些新图片比较未被当前学生关系充分利用，以及怎样获得它们而不抵消已有能力；未选择新的损失、门控或训练变体。此前80任务同类收缩诊断已观察到收缩，却没有建立其造成预测目标失效；本轮也不据此重新归因于神经坍塌或添加方差保持损失。

源自[FRePo方法§2](https://arxiv.org/html/2206.00719)的启发是检查小样本集合产生的任务函数，而非只看几何匹配；核回归、分类器复用和此处代数分解均不作创新主张。

独立SVD重建1456个系数解，复算1152个任务—特征组合的四格分数、条件计数、汇总和两个区间。分数误差小于1.65e−14，恒等式误差小于5.49e−16。正式分析12.87秒，审核13.06秒，峰值RSS约0.70GiB。另有1152次恒等式辅助线性求解；全套CPU设置、输入／代码哈希、提交、命令、环境和逐任务结果见run中的registration、sources快照与JSON。全部目标结果均来自暴露过的开发任务，没有独立确认或新的单学生提分。
'''
stem.with_suffix('.md').write_text(report)
print({'curated':str(stem.relative_to(ROOT)),'source_function_MSE_reduction_pp':25.430292927983032,'goal_complete':False})
