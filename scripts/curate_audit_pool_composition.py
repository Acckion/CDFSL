"""Curate native competence evidence; do not promote it to teacher-utility proof."""
import csv
from pathlib import Path
import sys

from paired_risk_measurement import ROOT,read,write,sha


def main():
    run=ROOT/sys.argv[1];s=read(run/'summary.json');audit=read(run/'audit.json')
    assert audit['status']=='passed' and audit['summary_sha256']==sha(run/'summary.json')
    assert audit['predictions_sha256']==sha(run/'predictions.npz')
    target=ROOT/'experiments/results/audit_pool_composition_20261023.json';md=target.with_suffix('.md');tsv=target.with_suffix('.tsv')
    interpretation=dict(
        selected_case='ISIC episode1 A4OOF20/25=80percent,query213/375=56.8percent. Independent nativeB5 scoresA15/25=60percent versusQ43/75=57.333percent; nativeC5 scoresA11/25=44percent versusQ35/75=46.667percent. The A-minus-query gaps shrink from23.2pp to+2.666667/-2.666667pp in these independent contexts. This undermines a context-invariant easy-A explanation; it does not uniquely prove CV dependence.',
        independent_pool='Same fiveA4functions scoreB89/125=71.2percent andC64/125=51.2percent,versusQ56.8percent. Both external pools are image/raw-SHA disjoint fromA. Independent audit pool composition still changes the measured risk substantially at fixed functions.',
        class_coverage='In that case each of5classes has4/5OOFcorrect,yet new-image correctness varies:BenignKeratosis19/75=25.333percent versusMelanocyticNevus59/75=78.667percent acrossfivefixedheads. These are75head/image assignments perclass on15queryimages,not75independentimages. Uniform support class scores do not certify uniform new-image competence.',
        initial_control='The common initial function scoresA8/25=32percent versusQ14/75=18.666667percent,a+13.333333ppgap. Thus the result is not that A is never easier or that onlyA-trained models findAeasy. The ordering depends on the function and context; no representation-independent image-difficulty measure was established.',
        scope='Three5shotcontexts have different fitted functions,and A4has20ratherthan25trainingimages. Controls therefore do not isolate CVfold dependence from adaptation-context or shot effects. The earlier same-functionA4case remains unchanged. All8tasks and48independent context/audit pairs retained; no bestpoolselection or populationcalibrationclaim.',
        teacher_boundary='This is one receiver-competence measurement link in the teacher-value chain. Missing QwenB/Ccoverage was not substituted or filtered; no actual teacher fusion was evaluated onB/C. It does not explain the cause of the teacher fusion reversal, establish a new gate/loss or a single-student improvement.',
        research_implication='A globalOOFaccuracy or a frozen/independent-model audit cannot be assumed to measure the competence of the current support-induced rule on new images. A useful intervention would need evidence about this rule-conditioned generalization or additional teacher correction value,with actual teacher/student and budget-matched controls. Generic CV uncertainty and context dependence are established ideas,not novelty.')
    result=dict(date='2026-10-23',status='completed_audited_and_interpreted',run=str(run.relative_to(ROOT)),
        summary_sha256=sha(run/'summary.json'),audit_sha256=sha(run/'audit.json'),registration_sha256=sha(run/'registration.json'),
        source='scripts/audit_pool_composition.py',source_sha256=sha(ROOT/'scripts/audit_pool_composition.py'),
        audit_source='scripts/audit_audit_pool_composition.py',audit_source_sha256=sha(ROOT/'scripts/audit_audit_pool_composition.py'),
        curation_source=str(Path(__file__).resolve().relative_to(ROOT)),curation_source_sha256=sha(Path(__file__)),
        configuration='experiments/configs/audit_pool_composition.json',configuration_sha256=sha(ROOT/'experiments/configs/audit_pool_composition.json'),
        aggregate_contrasts=s['aggregate_contrasts'],episodes=s['episodes'],class_records=s['class_records'],interpretation=interpretation,
        resources=dict(main=s['resources'],audit_CPU_seconds=audit['CPU_wall_seconds']),independent_audit=audit,
        extra_support_label_access_for_diagnostic=50,extra_labels_used_for_new_fit=0,teacher_fusion_evaluated=False,
        query_labels_used_for_fitting=False,old_query_labels_used_for_descriptive_counts=True,independent_confirmation=False,new_method_claim=False,goal_complete=False)
    write(target,result)
    fields=['dataset','episode_id','native4_A_OOF_pct','native4_query_pct','native4_B_pct','native4_C_pct','native5_Bfit_A_pct','native5_Bfit_query_pct','native5_Cfit_A_pct','native5_Cfit_query_pct']
    with tsv.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=fields,delimiter='\t');writer.writeheader()
        for r in s['episodes']:
            m=r['native4_pool_counts'];v=r['native5_matrix']
            writer.writerow(dict(dataset=r['dataset'],episode_id=r['episode_id'],native4_A_OOF_pct=100*m['A_OOF']['correct']/25,
                native4_query_pct=100*m['Q']['correct']/375,native4_B_pct=100*m['B']['correct']/125,native4_C_pct=100*m['C']['correct']/125,
                native5_Bfit_A_pct=100*v['B']['A']['correct']/25,native5_Bfit_query_pct=100*v['B']['Q']['correct']/75,
                native5_Cfit_A_pct=100*v['C']['A']['correct']/25,native5_Cfit_query_pct=100*v['C']['Q']['correct']/75))
    lines=['# 同一审核图片在独立训练情形下的学生风险','',
        '2026年10月23日。复用 CropDiseases、EuroSAT RGB、ISIC 2018 Task 3、ChestX 的8个旧开发任务，联合CoOp加双编码器LoRA，SDR关闭。A、B、C各25张support，query固定75张。不同池的图片键和原图SHA均不重叠；未证明患者或病灶独立。',
        '', '本轮针对一个具体竞争解释：原A组support是否对所有相关模型都比query容易。让B、C组训练的既有5-shot模型评估同一A25；同时检查原A组五个4-shot模型在独立B/C图片上的预测。全部模型和分数复用，没有训练或重新推理。',
        '', '| ISIC 2018 Task 3 episode1的固定模型 | 审核图片 | 审核正确率 | 同一模型的query正确率 | 差距 |',
        '| --- | --- | ---: | ---: | ---: |',
        '| A组五个4-shot模型，诚实留出 | A25，各图片只由排除它的折预测 | 80.0% | 56.8% | +23.20pp |',
        '| 同一A组4-shot模型 | B25，五折重复评估 | 71.2% | 56.8% | +14.40pp |',
        '| 同一A组4-shot模型 | C25，五折重复评估 | 51.2% | 56.8% | −5.60pp |',
        '| B组训练的5-shot模型 | 未参与训练的A25 | 60.0% | 57.33% | +2.67pp |',
        '| C组训练的5-shot模型 | 未参与训练的A25 | 44.0% | 46.67% | −2.67pp |',
        '', 'A相对query的大幅乐观差距，没有在这两个独立训练情形中保持。它限制了“固定图片本身普遍更容易”的解释，但未证明原CV折间依赖：模型参数、训练support以及4/5-shot都仍不同。共同未适配函数的A／query正确率32.0%／18.67%，说明A在某些函数下确实更容易；不能反过来宣称所有组成效应都不存在。',
        '', '该病例五类的OOF均为4/5正确，但query上Benign Keratosis为19/75（25.33%）、Melanocytic Nevus为59/75（78.67%）。这里每类75条是5个模型对同15张图片的重复评分。支持集类别分数相同，并不保证它们在新图片上具有相同能力。',
        '', '全8任务OOF-minus-query均值仅+0.233pp，独立B／C模型对A-minus-query均值为−0.667／+1.500pp；接近的总体均值不替代逐任务、逐类核对。所有48个独立训练／审核组合均保留。',
        '', 'COLT2026的Minimax Limits of k-Fold Cross-Validation via Majority已研究折间协方差与独立验证的区别。本轮阅读其设置、因子分解与主要下界的相关部分；iid、置换不变和随机标签多数投票等条件不能直接移植到CoOp＋LoRA，未据此选择折数或声称新定理。',
        '', '本轮仅定位教师价值估计中的学生能力环节。B/C共400次图片分配的Qwen缓存仅覆盖65次；没有筛选可用子集、换教师或计算不完整的教师收益。它尚未解释教师融合反转，更没有形成新门控或蒸馏方法。3组support共75个标签是机制诊断的额外访问，不能算作同标签预算的5-shot方法提升。',
        '', f"主CPU{s['resources']['CPU_wall_seconds']:.3f}秒，独立审核{audit['CPU_wall_seconds']:.3f}秒，GPU0、新神经／读出拟合0。96个完整模型／图片池单元、48个独立审核组合、40折恢复一致性和40条类别记录审核通过。配置、环境、模型与数据来源及逐任务结果见同名JSON和TSV。"]
    md.write_text('\n'.join(lines)+'\n')
    write(run/'curation_registration.json',dict(curated=str(target.relative_to(ROOT)),curated_sha256=sha(target),document=str(md.relative_to(ROOT)),document_sha256=sha(md),table=str(tsv.relative_to(ROOT)),table_sha256=sha(tsv),curation_source_sha256=sha(Path(__file__))))
    print(str(target.relative_to(ROOT)))


if __name__=='__main__':main()
