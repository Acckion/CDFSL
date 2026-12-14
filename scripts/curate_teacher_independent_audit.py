"""Curate complete fixed-function teacher evidence and audit-design limits."""
import csv
from pathlib import Path
import shutil
import sys

import numpy as np

from paired_risk_measurement import ROOT,read,write,sha


def main():
    run=ROOT/sys.argv[1];s=read(run/'summary.json');a=read(run/'audit.json');design=read(run/'audit_assignment.json');da=read(run/'audit_assignment_audit.json')
    assert a['status']==da['status']=='passed'
    assert a['summary_sha256']==sha(run/'summary.json') and a['predictions_sha256']==sha(run/'predictions.npz')
    assert da['result_sha256']==sha(run/'audit_assignment.json') and da['outputs_sha256']==sha(run/'audit_assignment.npz')
    resource=read(run/'extraction_resource_accounting.json');state=read(run/'state.json')
    assert abs(resource['total_extraction_wall_seconds']-77.18444280792028)<1e-8 and resource['total_extraction_wall_seconds']<300
    assert state['observed_process_GPU_max_MiB']<=5120 and state['no_active_GPU_job']
    target=ROOT/'experiments/results/teacher_independent_audit_20261023.json';table=target.with_suffix('.tsv');md=target.with_suffix('.md')
    # Descriptive summary added after the eight fixed-task outcomes, not a new success gate.
    mae={pool:float(np.mean([abs(e['gain_minus_query_pp'][pool]) for e in s['episodes']])) for pool in ['A_OOF','B','C']}
    mean={pool:float(np.mean([e['pools'][pool]['fusion_gain_pp'] for e in s['episodes']])) for pool in ['A_OOF','B','C','Q']}
    interpretation=dict(
        actual_teacher_link='All40originalteacherreadouts andnative4functions heldfixed. ISICepisode1gainsAOOF/B/C/Q=-16/-1.6/+2.4/+5.333333pp. IndependentB/Cimagepools do notyield a unique matchedqueryvalue orconsistent point-estimate sign in this case;originalCVdependence is not necessary for some audit/query discrepancy.',
        chest_case='ChestXepisode1gainsAOOF/B/C/Q=+12/-.8/-2.4/+3.466667pp. Bothfixed independentauditpointestimates are negative although query ispositive. This is a finite counterexample to treating an independent5shot audit pointestimate as a guaranteed teacher-utility decision,not evidence of negative populationvalue.',
        positive_scope='Posthocmeanabsoluteaudit/querygain discrepancies overtheseeightoldtasks areAOOF7.433333pp,B2.866667pp,C1.966667pp. Independent auditsinthisfinitecohort arecloseronaverage;they are not declared useless or rejected. ExtraB/Clabelaccess would violate a support-only selector budget ifusedtochooseguidance.',
        assignment_control='PrimaryB/Cvalues average125head/image outcomes on25images. OriginalOOFuses25outcomes. Posthocmatchingassigns eachclasss5independentimages bijectively to5foldfunctions,enumerates120assignments/class,andconvolves5classes. Meansmatchprimaryvalues. InISICepisode1B/Ccentral95percentassignmentranges are[-16,+12]/[-8,+12]pp. Thesearefiniteassignmentreference distributions,notpopulation/CVconfidenceintervals orlabel-selectedclassifiers.',
        identified_scope='Changing only independentauditimages and theirfixedfoldassignment canproduce substantialmeasurementvariation withoutchangingteachers,students ortraining. This establishes an available finite competingexplanation,notuniqueattributionofthe originalAOOFcase tocomposition,CVcovariance or a semanticshortcut.',
        remaining_question='Moreaccurateaveragecalibration alone doesnotcertify a particular query/classpair correction. Aremedy mustidentify currentstudent-relativeteachervalueunderthe originalscarcesupportbudget,and actualstudentlearningmustbeverifiedseparately. Genericuncertaintyweighting/independentcalibrationarepriorart;no newlossor gate selected.',
        provenance='Scanned41exact-model metadata/registrations;64of398uniqueB/Cimagesreusedand334newfrozenvisualfeaturesextracted,coveringall400assignments. Fourdomain20vectors and repeatforwardsbitexact;allmodelparameterhashesunchanged. All40teacherfunctionsindependentSVDchecked. No secondGPUforwardofthe334newimages;pixel/model/featureprovenance andindependentdecisionreplay wereverified.',
        resource_recovery='FirstattemptusedCDFSLenvironmentandfailedatbitsandbytesimportbeforeimageforward;15.547238s preserved. Correct archivedQwenenvironmentsuccess61.637205s,total77.184443sunder300s,discreteobservedprocessmax2454MiBunder5GiB. CUDAcontextinitializationinfailedattemptwasnotindependentlymonitored;thetraceestablishesfailurebeforethefirstexplicitCUDAcall.')
    result=dict(date='2026-10-23',status='completed_audited_and_interpreted',run=str(run.relative_to(ROOT)),
        summary_sha256=sha(run/'summary.json'),audit_sha256=sha(run/'audit.json'),registration_sha256=sha(run/'registration.json'),
        source='scripts/teacher_independent_audit.py',source_sha256=sha(ROOT/'scripts/teacher_independent_audit.py'),
        audit_source='scripts/audit_teacher_independent_audit.py',audit_source_sha256=sha(ROOT/'scripts/audit_teacher_independent_audit.py'),
        curation_source=str(Path(__file__).resolve().relative_to(ROOT)),curation_source_sha256=sha(Path(__file__)),
        configuration='experiments/configs/teacher_independent_audit.json',configuration_sha256=sha(ROOT/'experiments/configs/teacher_independent_audit.json'),
        episodes=s['episodes'],class_records=s['class_records'],interpretation=interpretation,
        posthoc_descriptive_summaries=dict(mean_gain_pp=mean,mean_absolute_gain_error_vs_fixed_query_pp=mae,not_a_prespecified_success_gate=True),
        posthoc_audit_assignment=dict(result_sha256=sha(run/'audit_assignment.json'),audit_sha256=sha(run/'audit_assignment_audit.json'),source_sha256=sha(ROOT/'scripts/teacher_audit_assignment.py'),paths=design['paths']),
        additional_primary_reading=read(run/'additional_literature_reading.json'),resources=dict(extraction=resource,successful_GPU_state=state,
            main_CPU_analysis_seconds=s['resources']['CPU_analysis_seconds'],independent_CPU_audit_seconds=a['CPU_wall_seconds'],
            assignment_analysis_CPU_seconds=design['CPU_seconds'],assignment_audit_CPU_seconds=da['CPU_seconds']),
        audit=a,additional_audit=da,new_neural_fits=0,new_reference_families=0,query_label_fitting=False,
        reusable_feature_cache=dict(path=str((run/'complete_features.npz').relative_to(ROOT)),sha256=sha(run/'complete_features.npz'),
            feature_key='V',shape=[398,2048],key_order=str((run/'inventory.json').relative_to(ROOT))+'::wanted_keys',
            raw_and_crop_hash_registry=str((run/'images.json').relative_to(ROOT)),model_revision=read(run/'registration.json')['config']['model_revision'],
            full_parameter_hash=state['model_hash_after'],pooling='FP32meanof49nativeBF16visualmergedtokens',
            completeness='AllpredefinedB/C400assignments,398uniqueimages; reusebeforeanyfutureforward'),
        extra_audit_labels_per_task=50,independent_confirmation=False,new_method_claim=False,goal_complete=False)
    write(target,result)
    with table.open('w') as f:
        fields=['dataset','episode_id','pool','unique_audit_or_query_assignments','head_image_outcomes','native_correct','teacher_correct','fusion_correct','rescues','breaks','fusion_gain_pp']
        w=csv.DictWriter(f,fieldnames=fields,delimiter='\t');w.writeheader()
        for e in s['episodes']:
            for pool in ['A_OOF','B','C','Q']:
                r=e['pools'][pool]
                w.writerow(dict(dataset=e['dataset'],episode_id=e['episode_id'],pool=pool,
                    unique_audit_or_query_assignments=75 if pool=='Q' else 25,head_image_outcomes=r['n'],
                    **{k:r[k] for k in ['native_correct','teacher_correct','fusion_correct','rescues','breaks','fusion_gain_pp']}))
    lines=['# 固定教师学生在独立审核图片上的纠错价值','',
        '2026年10月23日。沿用 CropDiseases、EuroSAT RGB、ISIC 2018 Task 3、ChestX 的8个旧开发任务。学生为原CoOp加视觉／文本LoRA，SDR关闭；教师为同一冻结Qwen视觉特征和原A组20图读出。40个教师、40个学生函数及query始终固定，B/C标签没有参与拟合。',
        '', '| 数据集与旧任务 | 原A组OOF增益 | 独立B组增益 | 独立C组增益 | 原query增益 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for e in s['episodes']:
        p=e['pools'];lines.append(f"| {e['dataset']} ep{e['episode_id']} | {p['A_OOF']['fusion_gain_pp']:+.2f}pp | {p['B']['fusion_gain_pp']:+.2f}pp | {p['C']['fusion_gain_pp']:+.2f}pp | {p['Q']['fusion_gain_pp']:+.2f}pp |")
    lines += ['', 'ISIC 2018 Task 3 episode1的A组OOF纠错0、改错4，净−16pp；B组纠错8、改错10，净−1.6pp；C组纠错7、改错4，净+2.4pp；query纠错30、改错10，净+5.33pp。A组是25条诚实留出预测，B/C各为同25张图片在5个固定函数下的125条评分，query为75张图片的375条评分，不能视作独立样本数增加5倍。',
        '', 'ChestX episode1在两个独立审核池中分别−0.8／−2.4pp，而query为+3.47pp。它反驳了“独立审核点估计必然给出当前教师价值方向”的强说法；没有证明其总体价值为负或独立校准无效。事后汇总的审核／query增益平均绝对差，A组为'+f"{mae['A_OOF']:.3f}pp，B／C为{mae['B']:.3f}／{mae['C']:.3f}pp；本有限队列中的独立审核平均更接近query，仍保留这一正面结果。", 
        '', '为核对审核次数差异，追加明确标注事后的固定分配对照：每类5张独立图片一一分给5个原函数，每张只评分一次，精确枚举120种分配，再跨5类卷积。其期望重现125条均值；ISIC episode1的B／C增益中央95%分配参考范围为[−16,+12]／[−8,+12]pp。范围跨零表示这一审核设计下的分配波动，既非总体置信区间，也非原OOF过程的抽样分布。未按答案选择任何分配。',
        '', '当前定位：不改变教师、学生或训练，仅改变独立审核图片及固定函数分配，也能产生明显收益测量差异。因此原A组反转还存在具体的有限组成／测量竞争解释，不能唯一归因为CV依赖。当前任务的教师价值识别与单个学生能否学到有用证据仍是两环，没有据此启动新门控、损失或否决教师路线。',
        '', '重新阅读AdaConG（ICLR2026）第3节及KD实验设置／表1：监督设置明确分开目标训练、校准和测试，并以交换性支撑覆盖结论。表中某个KD＋AdaConG的10.89pp改善是相对受损的朴素KD，仍与监督学生相近；其他方法行确有超过监督学生的结果，不能将整篇方法概括为仅避免损害。我们的对照继续要求相对已适配联合baseline的增量价值，不把通用不确定性加权或独立校准称为新意。',
        '', '缓存与资源：按精确模型身份扫描41份登记，398张不同B/C图覆盖400次分配；复用64张、补算334张。4域20个既有向量及重复前向逐位一致，模型全部参数哈希前后相同，40个教师函数经独立SVD复算。首次环境错误15.55秒保留，正确环境提取61.64秒，合计77.18秒，预算300秒；离散观测进程显存最大2454MiB，预算5GiB。主分析'+f"{s['resources']['CPU_analysis_seconds']:.2f}秒、独立审核{a['CPU_wall_seconds']:.2f}秒。没有新神经训练或参考族，没有对334张新图再做第二次GPU前向。", 
        '', '全部32条结果路径、160条类别记录、67个新批次及像素哈希审核通过，追加分配对照的80个整数直方图与独立FFT卷积也通过。50张B/C额外审核标签只能作机制分析；若用于部署时决定教师权重，就不再是原support-only预算。旧任务没有变为独立确认。']
    md.write_text('\n'.join(lines)+'\n')
    for source in [Path(__file__).resolve(),ROOT/'scripts/teacher_audit_assignment.py']:shutil.copy2(source,run/'source'/source.name)
    write(run/'curation_registration.json',dict(curated=str(target.relative_to(ROOT)),curated_sha256=sha(target),document=str(md.relative_to(ROOT)),document_sha256=sha(md),table=str(table.relative_to(ROOT)),table_sha256=sha(table),curation_source_sha256=sha(Path(__file__))))
    print(str(target.relative_to(ROOT)));print(dict(mean_gain_pp=mean,posthoc_mean_absolute_gain_error_vs_query_pp=mae))


if __name__=='__main__':main()
