"""Curate and reconcile one qualification-mechanism diagnostic; never choose a method."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import numpy as np

ROOT=Path('/home2/fbohan/CDFSL')
DATASETS=['CropDiseases','EuroSAT RGB','ISIC 2018 Task 3','ChestX']
OUT=ROOT/'experiments/results/teacher_audit_context_20261023'
PAIRS=list(itertools.combinations(range(5),2))


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def curate(run):
    s=read(run/'summary.json');cfg=read(run/'registration.json')['config']
    assert read(run/'audit.json')['status']==read(run/'fixed_eval_audit.json')['status']=='passed'
    write(run/'signed_audit_accounting_registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),posthoc=True,
        purpose='For every nonpooled selected native-pair action,count paired audit wins/losses against pooled and record heldout/query signed differences. Descriptive only;no cutoff,action or prediction changes.',
        source_sha256=sha(Path(__file__)),summary_sha256=sha(run/'summary.json'),predictions_sha256=sha(run/'predictions.npz')))
    records=[];informative={d:0 for d in DATASETS};disagreement={d:0 for d in DATASETS}
    with np.load(run/'predictions.npz') as z:
        for t in read(run/'tasks.json'):
            tid=t['task_id'];a=z[tid+'__actions'];g=z[tid+'__regions'];yy=np.tile(np.repeat(np.arange(5),5),2)
            for direction,start in [('B_to_C',0),('C_to_B',25)]:
                ids=np.arange(start,start+25);correct=a[ids]==yy[ids,None]
                informative[t['dataset']]+=int((correct!=correct[:,0,None]).any(1).sum())
                disagreement[t['dataset']]+=int((a[ids]!=a[ids,0,None]).any(1).sum())
                for region,action in enumerate(t['choices'][direction]['native_pair']):
                    if action==0:continue
                    train=ids[g[ids]==region];win=sum(a[i,action]==yy[i] and a[i,0]!=yy[i] for i in train)
                    loss=sum(a[i,action]!=yy[i] and a[i,0]==yy[i] for i in train)
                    assert win>loss
                    test=np.arange(25,50) if start==0 else np.arange(25);test=test[g[test]==region]
                    q=np.arange(50,125);q=q[g[q]==region];qy=np.repeat(np.arange(5),15)
                    records.append(dict(task_id=tid,dataset=t['dataset'],direction=direction,region=PAIRS[region],action=action,
                        audit_n=len(train),audit_wins=int(win),audit_losses=int(loss),
                        heldout_n=len(test),heldout_net=int(sum(int(a[i,action]==yy[i])-int(a[i,0]==yy[i]) for i in test)),
                        query_n=len(q),query_net=int(sum(int(a[i,action]==qy[i-50])-int(a[i,0]==qy[i-50]) for i in q))))
    post=dict(posthoc=True,selected_nonpooled_regions=len(records),one_win_zero_loss_regions=sum(r['audit_wins']==1 and r['audit_losses']==0 for r in records),
        audit_signed_gain=sum(r['audit_wins']-r['audit_losses'] for r in records),heldout_net=sum(r['heldout_net'] for r in records),
        query_two_policy_average_net=.5*sum(r['query_net'] for r in records),informative_audit_assignments_by_dataset=informative,
        disagreement_audit_assignments_by_dataset=disagreement,records=records,no_new_choices=True)
    write(run/'signed_audit_accounting.json',post)
    assert post['heldout_net']==s['aggregate']['target_all']['heldout']['native_pair_correct']-s['aggregate']['target_all']['heldout']['pooled_correct']
    assert post['query_two_policy_average_net']==s['aggregate']['target_all']['query']['native_pair_correct']-s['aggregate']['target_all']['query']['pooled_correct']
    # Recompute every aggregate and uncertainty interval from the frozen per-task results.
    values=np.load(run/'curve_values.npz');fixed=read(run/'fixed_eval_results.json');fv=np.load(run/'fixed_eval_values.npz')
    for dataset in DATASETS+['target_all']:
        rr=[r for r in s['episodes'] if dataset=='target_all' or r['dataset']==dataset]
        for pool in ['heldout','query']:
            ds=[r['directions'][d][pool] for r in rr for d in ['B_to_C','C_to_B']];factor=1 if pool=='heldout' else .5
            for field,number in s['aggregate'][dataset][pool].items():np.testing.assert_allclose(number,factor*sum(v[field] for v in ds),atol=1e-12,rtol=0)
        for k in cfg['finite_pool_precision']['audit_images_per_class']:
            rows=[r for r in s['curve_tasks'] if r['k']==k and (dataset=='target_all' or r['dataset']==dataset)]
            a=np.sum([values[r['task_id']+'__k'+str(k)] for r in rows],0);n=sum(r['evaluation_labels'] for r in rows)
            np.testing.assert_allclose(a.mean(0),s['curves'][dataset][str(k)]['mean_counts'],atol=1e-12,rtol=0)
            delta=np.column_stack([(a[:,3]-a[:,0])*100/n,(a[:,3]-a[:,2])*100/n,(a[:,3]-a[:,4])*100/n])
            np.testing.assert_allclose(delta.mean(0),s['curves'][dataset][str(k)]['native_minus_pooled_truepair_random_mean_pp'],atol=1e-12,rtol=0)
            np.testing.assert_allclose(np.quantile(delta,[.025,.975],axis=0),s['curves'][dataset][str(k)]['conditional_replica_95_ranges_pp'],atol=1e-12,rtol=0)
        for k in [1,3,5]:
            rows=[r for r in fixed['episodes'] if r['k']==k and (dataset=='target_all' or r['dataset']==dataset)]
            a=np.sum([fv[r['task_id']+'__'+r['direction']+'__k'+str(k)] for r in rows],0)
            np.testing.assert_allclose(a.mean(0),fixed['aggregate'][dataset][str(k)]['mean_counts'],atol=1e-12,rtol=0)
            assert np.all(a[:,3]-a[:,0]==a[:,5]-a[:,6])
    ordered=sorted(s['episodes'],key=lambda r:(DATASETS.index(r['dataset']),r['task_id']))
    rng=np.random.default_rng(cfg['statistics']['seed']);B=cfg['statistics']['bootstrap_draws'];draws=np.concatenate([rng.integers(2*g,2*g+2,(B,2)) for g in range(4)],1)
    tail=cfg['statistics']['alpha']/(2*cfg['statistics']['family_comparisons_per_evaluation_pool'])
    for pool in ['heldout','query']:
        factor=1 if pool=='heldout' else .5
        a=np.array([[factor*sum(r['directions'][d][pool][field] for d in ['B_to_C','C_to_B']) for field in ['n','native_pair_correct','pooled_correct','true_pair_correct','matched_random_expected_correct']] for r in ordered])
        boot=a[draws].sum(1);total=a.sum(0)
        for label,col in [('native_pair_minus_pooled',2),('native_pair_minus_true_pair',3),('native_pair_minus_matched_random',4)]:
            v=s['statistics'][pool][label];assert abs(v['mean_pp']-(total[1]-total[col])*100/total[0])<1e-12
            np.testing.assert_allclose(v['family_adjusted_descriptive_CI_pp'],np.quantile((boot[:,1]-boot[:,col])*100/boot[:,0],[tail,1-tail]),atol=1e-12,rtol=0)
    write(run/'aggregate_audit.json',dict(status='passed',all_fixed_aggregate_and6_interval_replays=True,
          all_finite_pool_curve_aggregate_replays=True,all_fixed_eval_curve_aggregate_replays=True,
          signed_decomposition_exact=True,posthoc_no_new_actions=True,source_sha256=sha(Path(__file__)),
          summary_sha256=sha(run/'summary.json'),signed_accounting_sha256=sha(run/'signed_audit_accounting.json'),GPU_seconds=0))
    cur=dict(date='2026-10-23',status='completed_independently_audited',run=str(run.relative_to(ROOT)),
        registration_sha256=sha(run/'registration.json'),summary_sha256=sha(run/'summary.json'),audit_sha256=sha(run/'audit.json'),
        aggregate_audit_sha256=sha(run/'aggregate_audit.json'),predictions_sha256=sha(run/'predictions.npz'),
        fixed_eval_sha256=sha(run/'fixed_eval_results.json'),fixed_eval_audit_sha256=sha(run/'fixed_eval_audit.json'),
        signed_accounting_sha256=sha(run/'signed_audit_accounting.json'),aggregate=s['aggregate'],statistics=s['statistics'],
        finite_pool_curves=s['curves'],posthoc_fixed_eval=fixed['aggregate'],posthoc_signed_audit=post,
        interpretation={'context':'Matching the prediction-defined audit/deployment region did not add stable gain. Original heldout400:pooled279,true-pair278,matched277. Query600average:426,421,423.5. Mismatch is not established as the dominant cause.',
        'sparsity':'57/400audit assignments distinguish any of7actions in correctness;81/400have different decisions. At inference395.5/600Qassignment mass(two-directionaverage)lies in a region with zero correctness-informative audit examples;only30.5have no audit examples at all. These are scarcity of observed paired0/1comparisons,not proof that image content or soft scores lack information.',
        'budget':'The primary complementary-pool curves change evaluation membership with budget. Posthoc fixed-other-pool control retains this loss trend:matched-versus-pooled -0.130625,-0.30775,-0.5pp with5,15,25extra audit labels. It does not prove that more labels generally harm or extrapolate beyond these400oldassignments.',
        'selection':'More nonpooled changes can expose sparse noisy empirical advantages;the signed counts describe this fixedERM policy. No unique chance/noise mechanism or benefit of shrinkage,proper scores,ornew selectors is identified.',
        'scope':'No fair5shot method,no targetQlabel fitting,no teacher/student update. Region-specific test oracles use labels only as optimistic finite-set bounds. MonteCarlo partitions reuse the same images and are not independent evidence. Small old tasks cannot refute the broader teacher route.'},
        literature='docs/literature/teacher_audit_context_20261023.json',primary_source_provenance_sha256=sha(run/'primary_reading_provenance.json'),
        old_development=True,extra_audit_labels_diagnostic_only=True,query_label_fitting=False,
        GPU_seconds=0,new_neural_fits=0,new_readout_fits=0,new_visual_forwards=0,new_method_claim=False,goal_complete=False)
    write(OUT.with_suffix('.json'),cur)
    with OUT.with_suffix('.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['dataset','evaluation','n','pooled','global','true_pair','matched_native_pair','matched_random_expected','no_audit','no_informative_audit'])
        for dataset,v in s['aggregate'].items():
            for pool,x in v.items():w.writerow([dataset,pool,*[x[field] for field in ['n','pooled_correct','global_correct','true_pair_correct','native_pair_correct','matched_random_expected_correct','evaluation_no_audit','evaluation_no_informative_audit']]])
    lines=['# 教师资格审核与实际调用条件','',
      '2026年10月23日。固定8个旧任务的A25联合CoOp＋视觉／文本LoRA（SDR关闭）、五个Qwen4-shot头、7个完整五类动作和全部原预测。只将审核条件从“真类别属于A/B”改为“学生前二预测属于A/B”，调用条件保持相同。无数据重选、神经／读出训练、视觉前向或GPU。导入baseline包含SDR，未修改导入实现。', '',
      '原B25选、C25验证，再交换。每方向额外25个审核标签只用于机制诊断，Q标签只核算最终结果。Q报告两条策略的正确率平均，不合并分数、不选较好方向。', '',
      '| 评价池 | 平均教师融合 | 原真类别对审核 | 调用条件匹配审核 | 整任务审核 |',
      '| --- | ---: | ---: | ---: | ---: |',
      '| 另一池400条分配 | 279 | 278 | 277 | 274 |',
      '| Q600条，两方向均值 | 426 | 421 | 423.5 | 425 |', '',
      '匹配审核在另一池相对平均教师−0.50pp，家族校正描述区间[−1.00,0.00]；相对原审核−0.25pp，[−1.00,+0.50]。Q相对原审核+0.417pp，[−0.50,+1.333]，相对平均教师仍−0.417pp。这些8旧任务的区间不是独立确认，未将任何不确定结果解释为等效或广泛无效。', '',
      '对齐条件没有修复当前选择器，不能把原失败主要归因于审核／调用群体不一致。匹配后每个区域的审核图片更少，这是改变条件同时带来的估计代价。', '',
      '审核400条分配中，81条有候选动作预测分歧，但只有57条能形成“一个动作正确、另一个错误”的对照；CropDiseases／EuroSAT RGB／ISIC 2018 Task 3／ChestX分别0／7／25／25条。Q中395.5/600的调用区域在审核集没有这种对照，真正完全没审核图片的仅30.5/600。因此，已量化的限制是硬正确率比较信号稀疏，不能写成support图片不含有用信息。', '',
      f"事后对非平均动作逐区域计数：共有{post['selected_nonpooled_regions']}条类别对×方向选择，其中{post['one_win_zero_loss_regions']}条只凭1次审核纠错、0次改错获得优势。总审核优势+{post['audit_signed_gain']}，另一池净{post['heldout_net']}，Q两策略平均净{post['query_two_policy_average_net']}。未据这些结果增加最小样本门槛或更换平局规则。", '',
      '还预先固定了2000次B/C50图内的分层划分，审核每类1／3／5／7张。它们复用同400张图，评估成员也随审核数量变化，不能把曲线当独立样本上的学习规律。为核对此解释，另作事后固定评估池控制：只从B取审核子集、C25不动，再反向；每类1／3／5张时，相对平均融合为−0.131／−0.308／−0.500pp。对应平均动作改变3.79／9.68／14条、纠错0.60／1.54／2条、改错1.12／2.77／4条。仍不足以推断更多独立标签一般有害，或存在不可识别性定理。', '',
      '核对CVPR2026《Trust-calibrated Collaborative Learning for Long-Tailed Visual Recognition》的完整方法：正确性门与共识负类校准均依赖训练真值；“错误共识”和“选择性蒸馏”已有直接研究。其长尾训练条件不能直接满足我们的无标签图像指导。AAAI2026的Rashomon协调用同一可观测分歧区域审核与调用提供启发，也需要验证标签。两篇均未被本诊断复现或否定。', '',
      '主审核逐项重放4800个固定策略预测、2064个标量审核表、全部16000组分层次序及抽查2048个曲线划分。固定评估控制另查3072个表；全部汇总和6个区间、事后有符号收益独立复核。所有任务仍属开发集；398张B/C、594张Q独特图片，未认证患者／病灶独立。', '',
      '当前没有新教师方法或单学生提升。保留一条研究链：应区分硬正确率审核的信号稀疏、完整分数是否仍含可用证据，以及这些证据能否被学生学会。不能从当前硬选择失败直接推出support无法审查教师，也不据此开始新门控或置信度阈值搜索。']
    OUT.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    env=dict(UTC=datetime.now(timezone.utc).isoformat(),python=sys.version,numpy=np.__version__,platform=platform.platform(),
         LD_LIBRARY_PATH_unset='LD_LIBRARY_PATH' not in os.environ,CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
         GPU_seconds=0,command=[sys.executable,*sys.argv])
    write(run/'environment.json',env);(run/'pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    shutil.copy2(Path(__file__),run/'source'/Path(__file__).name)
    write(run/'curation_record.json',dict(command=[sys.executable,*sys.argv],source_sha256=sha(Path(__file__)),
         artifacts={str(OUT.with_suffix(ext).relative_to(ROOT)):sha(OUT.with_suffix(ext)) for ext in ['.json','.md','.tsv']},goal_complete=False))
    print({'status':'curated_audited','selected_nonpooled_regions':post['selected_nonpooled_regions'],'single_win_regions':post['one_win_zero_loss_regions'],'audit_advantage':post['audit_signed_gain']})


def finalize(run):
    result=read(OUT.with_suffix('.json'));summary=read(run/'summary.json');receipt=read(run/'page_receipt.json')
    assert result['aggregate']==summary['aggregate'] and result['statistics']==summary['statistics']
    for category in ['input_hashes','source_hashes']:
        for p,h in read(run/'registration.json')[category].items():assert sha(p)==h,p
    for name in ['audit.json','fixed_eval_audit.json','aggregate_audit.json']:assert read(run/name)['status']=='passed'
    ids=receipt['edit_receipt']['operation_results'][0]['created_block_ids']
    assert receipt['markdown_readback_exact'] and '\n\n'.join(b['markdown'] for b in receipt['readback']['content']['blocks'] if b['id'] in ids)==receipt['intended_markdown']
    memo=ROOT/'docs/NATIVE_DECISION_TRANSFER.md';text=memo.read_text();heading='## 审核条件匹配与硬比较证据的稀疏性'
    if heading not in text:
        text+='\n\n'+heading+'\n\n2026年10月23日。固定8旧任务的7个动作及所有学生／教师函数，仅将真类别对审核改为按学生前二候选划分的同调用区域审核。另一池400条：平均279、原规则278、匹配277；Q600条两策略均值426／421／423.5。对齐条件未建立额外收益，不能认定群体错配是主因。400审核分配只有57条可区分动作正确性；Q有395.5条调用质量落在没有这种对照的区域，完全无审核图的仅30.5条。这里稀疏的是硬正确率差异，未证明图片或完整分数没有信息。\n\nB/C50图的固定2000次划分曲线不作独立证据；事后固定另一池25张评估，仅改变每类1／3／5张审核，平均融合相对差−0.131／−0.308／−0.500pp。动作改变与改错也增加，不能外推更多独立标签一般有害。全部动作、策略与汇总复核通过，无GPU、新神经训练或读出训练。CVPR2026 TCL的质量门和共识校准需要真值，AAAI2026 Rashomon提供同区域审核启发；均非本研究的新概念。详见`experiments/results/teacher_audit_context_20261023.md`及同名JSON。原5-shot单学生提分和独立确认仍未建立。\n'
        memo.write_text(text)
    chain_path=ROOT/'experiments/results/kd_evidence_chain_20261020.json';chain=read(chain_path);question=chain['single_main_question']
    aliases=['single_main_question','active_question','single_active_question','single_active_mechanism_question'];assert all(chain[k]==question for k in aliases)
    archive_keys=['status','current_research_card','active_research_unit','last_completed_research_unit','latest_goal_turn_audit','pending_mechanism_requirement','latest_page_record','page_record']
    chain.setdefault('before_teacher_audit_context_20261023',{k:chain.get(k) for k in archive_keys})
    chain['previous_goal_turn_classification']='progress: fixed-geometry residual reflection completed,audited,curated andPage272verified; its synthetic-control boundary preserved.'
    chain['status']='active_teacher_value_research_audit_context_completed'
    chain['last_completed_research_unit']='audit_invocation_context_and_sparse_signed_comparisons'
    chain['active_research_unit']=dict(name='teacher_audit_context',run=str(run.relative_to(ROOT)),curated_file=str(OUT.with_suffix('.json').relative_to(ROOT)),
          curated_sha256=sha(OUT.with_suffix('.json')),summary_sha256=sha(run/'summary.json'),audit_sha256=sha(run/'audit.json'),
          status='completed_independently_audited',process_status='analysis81957_exit0,audit63835_exit0,fixed_eval67166_exit0',
          GPU_seconds=0,new_neural_fits=0,new_readout_fits=0,new_visual_forwards=0,goal_complete=False)
    chain['teacher_audit_context']=dict(curated_file=str(OUT.with_suffix('.json').relative_to(ROOT)),
          result='Matching native-top2 audit/invocation conditions does not add gain over pooled teacher;hard action-value contrasts are sparse. Fullscore information and qualification remain open.',
          posthoc_fixed_eval_registered=True,extra_target_labels_diagnostic_only=True,goal_complete=False)
    chain['current_research_card']=dict(question=question,document=str(memo.relative_to(ROOT)),status='hard_comparison_sparsity_characterized_not_information_absence',
          specific_failure='Fixed seven-action audit ERM prefers nonpooled actions using few paired correctness differences and fails to preserve its audit advantage. Context matching alone has not repaired it.',
          distinguishable_explanations=['Conditional-region mismatch contributes but is not established as dominant.','Hard0/1comparisons discard soft-score differences and have few observed informative events;this is not proof of no support information.','More label subsets can produce additional noisy action choices in this finite pool;fixed-evaluation control does not prove a population learning-curve law.','Actual class-directional rule persistence and student acquisition remain distinct requirements.'],
          targeted_modification='No new teacher loss or gate selected. Before another selector,distinguish sparse hard-action evidence from decision-relevant score evidence under the exact same real teacher functions and validation protocol;known proper-score/reconciliation methods are controls,not novelty.',
          falsifiers=['Matched-region improvement fails across independent pools,so do not call mismatch the sole mechanism.','Any soft-score advantage must predict new-image net corrections beyond calibration,action-frequency and extra-label effects.','Insufficient evidence in old eight tasks cannot reject the broad teacher route.'],qualified_new_method=False,goal_complete=False)
    chain['pending_mechanism_requirement']='Keep one real-function chain. Reconcile sparse paired0/1audit evidence with whether support soft scores provide decision-relevant class-direction information before changing supervision. Preserve original counterexamples and resource/label budgets;no targetQlabel fitting. A successful qualification control is still not actual finite student acquisition;fairfour-domaingainandfreshconfirmationremainrequired.'
    record=dict(page_id=receipt['page_id'],sequence=receipt['sequence'],receipt=str((run/'page_receipt.json').relative_to(ROOT)),receipt_sha256=sha(run/'page_receipt.json'),markdown_readback_exact=True)
    chain['latest_page_record']=record;chain['page_record']=record;chain['pending_page_sync']=False
    chain['research_memo']={'path':str(memo.relative_to(ROOT)),'sha256':sha(memo)};chain['research_memo_sha256']=sha(memo)
    chain['latest_goal_turn_audit']=dict(classification='progress',evidence=str(OUT.with_suffix('.json').relative_to(ROOT)),
          changed_action='Context mismatch alone is insufficient;separate hard-audit contrast sparsity from absence of support information. Do not increase audit labels or add confidence gates by default.',
          GPU_seconds=0,completion_unproven=True,unfinished=['Specific real-function failure mechanism supporting a targeted remedy','Stable support-only identification','Actual finite single-student acquisition and fair improvement across four exact target datasets','Fresh independent confirmation'])
    chain['goal_complete']=False;chain['as_of_UTC']=datetime.now(timezone.utc).isoformat();assert all(chain[k]==question for k in aliases);write(chain_path,chain)
    rows=list(csv.DictReader(OUT.with_suffix('.tsv').open(),delimiter='\t'));assert len(rows)==10
    write(run/'final_integrity_audit.json',dict(status='passed',all_original_input_and_source_pins_unchanged=True,
          all_three_scientific_audits_passed=True,curated_aggregates_exact=True,TSV_rows=10,page_sequence=receipt['sequence'],
          page_markdown_exact=True,question_aliases_preserved=True,known_process_handles={'81957':'observed exit0','63835':'observed exit0','67166':'observed exit0'},
          completion_requirements_unproved=chain['latest_goal_turn_audit']['unfinished'],goal_complete=False,
          command=[sys.executable,*sys.argv],source_sha256=sha(Path(__file__))))
    print({'status':'finalized','page_sequence':receipt['sequence'],'goal_complete':False})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['curate','finalize']);p.add_argument('--run',required=True);a=p.parse_args();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if a.stage=='curate':curate(ROOT/a.run)
    else:finalize(ROOT/a.run)
