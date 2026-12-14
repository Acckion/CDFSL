"""Curate the fixed four-domain source KD comparison only after full audits."""
import argparse
from datetime import datetime, timezone
import json
import sys

from source_visual_relation_kd import ROOT, read, write, sha


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);args=parser.parse_args();run=ROOT/args.run
    analysis=read(run/'analysis.json');cfg=analysis['config'];state=read(run/'state.json')
    assert state['status']=='gpu_complete' and state['target_fits_completed']==160
    assert read(run/'integrity_audit.json')['status']==read(run/'aggregate_audit.json')['status']=='passed'
    original=read(run/'process.json');resume=read(run/'resume_process.json')
    assert original['status']=='failed' and original['resource_violation']=='host_RSS'
    assert resume['status']=='completed' and resume['exit_code']==0
    assert read(run/'resume_gpu_smoke.json')['all_four_outputs_bitexact']
    old=read(run/'pre_resume_target_records.json');records=read(run/'target_records.json')
    assert len(old)==110 and records[:110]==old and len(records)==160
    measured_wall=original['wall_seconds']+resume['wall_seconds']
    assert measured_wall<=cfg['budget']['GPU_total_seconds']
    peaks=[r['peak_reserved_bytes'] for r in records]
    peaks += [read(run/f'source_{c}_record.json')['peak_reserved_bytes'] for c in ['real','shuffle']]
    peaks += [read(run/'resume_gpu_smoke.json')['peak_reserved_bytes']]
    peaks += [read(run/'gpu_smoke.json')['discarded_source_smoke']['peak_reserved_bytes']]
    assert max(peaks)<=cfg['budget']['GPU_memory_GiB']*1024**3
    assert all(r['steps']==100 and not r['query_labels_passed'] and r['options']['use_sdr'] is False for r in records)
    resource=dict(original_monitored_process_wall_seconds=original['wall_seconds'],resumed_monitored_process_wall_seconds=resume['wall_seconds'],
                  total_process_wall_seconds_conservative=measured_wall,registered_total_seconds=5400,
                  peak_GPU_reserved_GiB=max(peaks)/1024**3,
                  GPU_peak_scope='Maximum recorded formal/source/smoke PyTorch reserved memory;four original native replays lack separate peak records but used the same enforced5GiB allocator cap.',
                  original_monitored_host_peak_GiB=original['peak_child_HWM_bytes']/1024**3,
                  resumed_monitored_host_peak_GiB=resume['peak_child_RSS_bytes']/1024**3,
                  technical_interruption='Original mapped-pixel RSS exceeded8GiB sampled monitor limit;original worker terminated. Bounded byte-identical reader resumed only missing fits.',
                  old_completed_fit_prefix_preserved=110,new_source_fits_during_recovery=0,additional_full100step_parity_fits=1,
                  interrupted_uncommitted_target_attempts=1,interrupted_steps_completed='not recoverable from recorded per-fit outputs;no fabricated step count',
                  parity_all_four_output_arrays_bitexact=True)
    write(run/'resource_accounting.json',resource)
    result=dict(analysis)
    result.update(status='complete_independently_audited_development_control',completed_UTC=datetime.now(timezone.utc).isoformat(),
                  run=args.run,resource_accounting=resource,
                  artifacts={f:sha(run/f) for f in ['registration.json','analysis_registration.json','analysis.json','integrity_audit.json','aggregate_audit.json',
                                                   'gpu_smoke.json','resume_registration.json','resume_gpu_smoke.json','resource_accounting.json']},
                  evidence_boundary='Ordinary source-only output relation KD control,not a new method.80olddevelopmenttasks;6000queryassignments per condition,not independent images/patients. Source checkpoint final1024steps;target adaptation100steps;no query-label fitting/selection. Source validation imagery and target tasks reused. Fresh confirmation and patient/lesion disjointness not established.',
                  target_query_label_tuning=False,target_extra_unlabeled_adaptation=False,teacher_at_query=False,new_method_claim=False,goal_complete=False)
    stem=ROOT/'experiments/results/source_visual_relation_kd_20261023'
    write(stem.with_suffix('.json'),result)
    lines=['dataset\tstage\tbaseline_pct\treal_pct\tshuffle_pct']
    stages=['initial_text','frozen_visual_ridge','joint_text','joint_visual_ridge']
    for domain in cfg['datasets']:
        for stage in stages:
            values=[result['target_accuracy'][c+'_'+stage]['by_dataset_pp'][domain] for c in ['baseline','real','shuffle']]
            lines.append('\t'.join(map(str,[domain,stage,*values])))
    stem.with_suffix('.tsv').write_text('\n'.join(lines)+'\n')
    text=['# 源域视觉关系蒸馏与联合适配','',
          '2026年10月23日。miniImageNet 2048张源图、256张类别不重叠的验证图。冻结Qwen视觉描述符提供关系监督，CLIP视觉LoRA训练1024步；真实对应与固定打乱对应使用相同图片、批次、优化器和随机种子。然后把源域视觉增量并入基础权重，重新初始化与原baseline相同的目标CoOp和视觉／文本LoRA，进行100步support适配。SDR关闭；推理只使用学生。','',
          '这是既有SPKD思想在单位输出描述符上的普通控制，不是完整SPKD或GKD复现，也不是新方法。目标为原80个开发任务，设置5-way5-shot、每类15个query；所有条件使用相同manifests。','',
          '| 数据集 | 原联合baseline | 真实教师源蒸馏后联合适配 | 打乱教师对应后联合适配 |','| --- | ---: | ---: | ---: |']
    for domain in cfg['datasets']:
        values=[result['target_accuracy'][c+'_joint_text']['by_dataset_pp'][domain] for c in ['baseline','real','shuffle']]
        text.append('| '+domain+' | '+' | '.join(f'{v:.2f}%' for v in values)+' |')
    values=[result['target_accuracy'][c+'_joint_text']['mean_pp'] for c in ['baseline','real','shuffle']]
    text.append('| 四域平均 | '+' | '.join(f'{v:.2f}%' for v in values)+' |')
    text += ['', '| 固定读出与适配阶段 四域平均 | 原模型 | 真实源蒸馏 | 打乱对应 |','| --- | ---: | ---: | ---: |']
    labels={'initial_text':'适配前文本分类','frozen_visual_ridge':'适配前视觉岭回归','joint_text':'联合适配后文本分类','joint_visual_ridge':'联合适配后视觉岭回归'}
    for stage in stages:
        values=[result['target_accuracy'][c+'_'+stage]['mean_pp'] for c in ['baseline','real','shuffle']]
        text.append('| '+labels[stage]+' | '+' | '.join(f'{v:.2f}%' for v in values)+' |')
    text += ['', '两项预定主要比较使用97.5%描述性配对bootstrap区间：','']
    for name,label in [('real_joint_minus_native','真实教师联合适配减原baseline'),('real_joint_minus_shuffle','真实教师联合适配减打乱对照')]:
        v=result['target_contrasts'][name];lo,hi=v['descriptive_CI_pp']
        text.append(f'- {label}：{v["mean_pp"]:+.3f}pp，区间[{lo:+.3f}, {hi:+.3f}]pp。')
    text += ['', '源域验证的关系误差与CKA改善必须与分类效果区分。公共坐标的代数对照已表明：不改变全部96个固定任务的岭回归分数，也能把原关系MSE降低89.3%。这不等于真实蒸馏只学了公共成分，也不能用误差下降替代目标分类结果。', '',
             '训练在110份目标模型输出保存后因主机RSS上限中断。原结果前缀完整保留，仅以逐字节相同的按行读取补齐剩余50份。续跑前额外重放一个已完成的100步任务，四组输出逐值一致；源域不重训，训练设置不变。', '',
             f'包含中断尝试和额外重放的两段进程耗时共{measured_wall/60:.2f}分钟，低于原90分钟预算；GPU分配器上限5GiB，已记录阶段的最大保留显存{resource["peak_GPU_reserved_GiB"]:.3f}GiB。原主机RSS监控观测峰值{resource["original_monitored_host_peak_GiB"]:.3f}GiB并触发停止，续跑峰值{resource["resumed_monitored_host_peak_GiB"]:.3f}GiB。', '',
             '独立审核通过：原空间SVD岭回归、协方差形式CKA、逐图分类与纠错／改错计数、分层重采样区间，以及输入／输出哈希。全部逐episode数据保存在同名JSON，训练与数据来源、环境、命令、权重及代码哈希见原运行目录的registration和environment文件。', '',
             '这些是被反复使用的开发任务；每条件6000条query是任务分配数，不代表独立图片或患者。没有用目标query标签训练、调参或选检查点，没有额外目标无标签适配；尚无新的独立确认或患者／病灶级泛化结论。单一源训练种子、一个输出层关系目标和一组源图片也不支持否定整个教师路线。','']
    stem.with_suffix('.md').write_text('\n'.join(text))
    write(run/'curation_receipt.json',dict(status='curated',result=str(stem.with_suffix('.json').relative_to(ROOT)),
          sha256=sha(stem.with_suffix('.json')),report_sha256=sha(stem.with_suffix('.md')),goal_complete=False))
    print(json.dumps(dict(result=str(stem.relative_to(ROOT)),target_counts=result['target_counts'],primary={k:result['target_contrasts'][k] for k in ['real_joint_minus_native','real_joint_minus_shuffle']},resource_accounting=resource),ensure_ascii=False))


if __name__=='__main__':main()
