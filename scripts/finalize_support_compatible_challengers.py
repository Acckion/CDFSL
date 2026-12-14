"""Curate a completed diagnostic; reconcile evidence without threshold selection."""
import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha

OUT=ROOT/'experiments/results/support_compatible_challengers_20261023'
NAMES=['native','fusion','point_reject','challenger_reject','ellipse_reject','margin_matched','normalized_margin_matched','head_min_margin_matched','random_expected']

def close(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=0)


def curate(run):
    s=read(run/'summary.json');reg=read(run/'registration.json');cfg=reg['config']
    assert read(run/'audit.json')['status']=='passed'
    precision=read(run/'auditor_precision_registration.json')
    assert sha(ROOT/precision['original_path'])==precision['original_sha256']
    assert sha(ROOT/precision['corrected_path'])==precision['corrected_sha256']
    write(run/'cost_accounting_registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),posthoc=True,
        purpose='Report fixed minimum-witness energy-to-budget quantiles and score ranking for helpful/harmful changes. No budget,threshold or method selection;all fixed policies and source priors remain unchanged.',
        quantiles=[0,.25,.5,.75,1],source_sha256=sha(__file__),predictions_sha256=sha(run/'predictions.npz'),summary_sha256=sha(run/'summary.json')))
    account={};examples=[]
    with np.load(run/'predictions.npz') as z:
        for dataset in ['miniImageNet validation']+cfg['datasets']+['target_all']:
            cost={'helpful':[],'harmful':[]};features={name:{'helpful':[],'harmful':[]} for name in ['witness_cost','raw_margin','normalized_margin','head_margin']}
            for t in read(run/'tasks.json'):
                if (t['source'] or t['dataset'] not in cfg['datasets']) if dataset=='target_all' else t['dataset']!=dataset:continue
                k=t['key'];p=z[k+'__predictions'];y=np.repeat(np.arange(5),t['n']//5);base=p[:,0]==y;fusion=p[:,1]==y
                m=z[k+'__margin'];l=z[k+'__leverage'];c=z[k+'__witness_cost'];state=z[k+'__state'];heads=z[k+'__heads']
                hm=np.min(heads[:,np.arange(t['n']),p[:,1]]-heads[:,np.arange(t['n']),p[:,0]],axis=0)
                eligible=np.isin(state,[2,3]);severity=np.where(eligible,np.where(state==2,0,c),np.inf)
                for name,mask in [('helpful',~base&fusion),('harmful',base&~fusion)]:
                    cost[name]+=c[mask].tolist()
                    for label,values in [('witness_cost',-severity),('raw_margin',-m),('normalized_margin',-m/np.sqrt(2*l)),('head_margin',-hm)]:features[label][name]+=values[mask].tolist()
                if not t['source']:
                    for kind,mask in [('helpful',~base&fusion&(state==3)&z[k+'__unanimous']),('harmful',base&~fusion&(state==3)&z[k+'__unanimous'])]:
                        ids=np.flatnonzero(mask)
                        if len(ids) and not any(e['dataset']==t['dataset'] and e['kind']==kind for e in examples):
                            j=int(ids[0]);examples.append(dict(dataset=t['dataset'],task_id=t['task_id'],query_index=j,kind=kind,
                                native=int(p[j,0]),fusion=int(p[j,1]),truth=int(y[j]),witness_cost=float(c[j]),
                                budget=s['source_budget'],minimum_support_margin=float(z[k+'__minimum_support_margin'][j]),
                                selection='First by manifest order,illustration only;not a chosen population or method.'))
            account[dataset]={'cost_over_budget_quantiles':{},'pooled_descriptive_AUROC':{}}
            for name,v in cost.items():
                account[dataset]['cost_over_budget_quantiles'][name]=np.quantile(np.array(v)/s['source_budget'],[0,.25,.5,.75,1]).tolist() if v else None
            for name,v in features.items():
                pos=np.array(v['harmful']);neg=np.array(v['helpful'])
                account[dataset]['pooled_descriptive_AUROC'][name]=float(((pos[:,None]>neg[None])+.5*(pos[:,None]==neg[None])).mean()) if len(pos) and len(neg) else None
    write(run/'cost_accounting.json',dict(posthoc=True,aggregate=account,illustrations=examples,no_threshold_selection=True))
    # Audit all aggregate fields,including the random-frequency expectation and unanimity groups.
    for dataset,agg in s['aggregate'].items():
        rows=[r for r in s['episodes'] if (not r['source'] if dataset=='target_all' else r['dataset']==dataset)]
        assert agg['n']==sum(r['n'] for r in rows)
        assert agg['anchor_all_correct_tasks']==sum(r['anchor_all_correct'] for r in rows)
        for name,p in agg['policies'].items():
            for k,v in p.items():close(v,sum(r['policies'][name][k] for r in rows))
        for state,v in agg['states'].items():
            for k,value in v.items():assert value==sum(r['states'][state][k] for r in rows)
        for k,v in agg['unanimous'].items():assert v==sum(r['unanimous'][k] for r in rows)
    profiles=read(run/'source_reference_profiles.json');extras=read(run/'extra_reference_profiles.json')['profiles']
    for name,rows in [('source_train',[r for r in profiles if r['split']=='train']),('source_validation',[r for r in profiles if r['split']=='validation']),('target_extra_B',extras)]:
        a=s['reference_coverage'][name]
        assert a['ellipsoid_included']==sum(r['excess']<=s['source_budget'] for r in rows)
        assert a['support_labels_all_fit']==sum(r['projected_reference_A_all_correct'] for r in rows)
        assert a['intersection']==sum(r['excess']<=s['source_budget'] and r['projected_reference_A_all_correct'] for r in rows)
        close(a['excess_quantiles'],np.quantile([r['excess'] for r in rows],[0,.25,.5,.75,1]))
    write(run/'aggregate_audit.json',dict(status='passed',all_six_cohort_aggregates_replayed=True,all_reference_coverage_replayed=True,
        original_audit_sha256=sha(run/'audit.json'),summary_sha256=sha(run/'summary.json'),source_sha256=sha(__file__),GPU_seconds=0))
    cur=dict(date='2026-10-23',status='completed_independently_audited',run=str(run.relative_to(ROOT)),config=cfg,
        aggregate=s['aggregate'],statistics=s['statistics'],reference_coverage=s['reference_coverage'],episodes=s['episodes'],
        posthoc_cost_accounting=account,illustrations=examples,
        source_pins={n:sha(run/n) for n in ['registration.json','predictions.npz','target_contexts.npz','tasks.json','source_budget_frozen.json','source_reference_profiles.json','extra_reference_profiles.json','summary.json','audit.json','aggregate_audit.json','auditor_precision_registration.json','cost_accounting_registration.json','cost_accounting.json']},
        interpretation={
            'constructive':'Concrete contrary class-pair witnesses can classify every original support image correctly within the source-defined objective tolerance,including212helpful and112harmful unanimous-head corrections. This refutes uniqueness in this declared family,not correctness of a teacher judgment.',
            'qualification':'Rejecting these possibilities loses267helpful corrections while avoiding154harmful changes.3977/6000is below fusion4090and equals matched raw-margin control3977. Source validation also loses24of25fusion gains,so target-domain mismatch alone is not the explanation.',
            'scope_of_family':'The source-calibrated ellipsoid includes91/96independent validation refits but3/8target refits. Exact A-label consistency reduces those counts to38/96and1/8. Reference-estimator inclusion is not true-label coverage;the target subset is small and old.',
            'mechanism_boundary':'A worst-case support-compatible possibility is not a calibrated probability or incremental correction value. All821target proposals can reverse inside the unconstrained ellipsoid;label constraints reduce this only partially. No radius or threshold rescue selected.',
            'limits':'No new method novelty from ridge ellipsoids,selective learning or margin filtering.80old tasks remain development;extra B labels only assess reference inclusion after prediction freeze. Teacher remains at query;no actual student acquisition or fresh confirmation.'},
        resources=s['resources'],prepare_resources=read(run/'predictions_frozen_before_outcomes.json'),
        old_development=True,target_query_label_fitting=False,target_unlabeled_pool_adaptation=False,
        new_method_claim=False,single_student_gain=False,goal_complete=False)
    write(OUT.with_suffix('.json'),cur)
    with OUT.with_suffix('.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['dataset','task_id','n',*NAMES,'challenged','avoided_harmful','lost_helpful','new_witness_harmful_unanimous','new_witness_helpful_unanimous'])
        for r in s['episodes']:
            p=r['policies']['challenger_reject'];w.writerow([r['dataset'],r['task_id'],r['n'],*[r['policies'][n]['correct'] for n in NAMES],p['rejected'],p['avoided_harmful'],p['lost_helpful'],r['unanimous']['new_witness_harmful'],r['unanimous']['new_witness_helpful']])
    lines=['# Support 相容的竞争解释能否审查教师','',
        '2026年10月23日。保持原五个4-shot Qwen头、联合CoOp＋视觉／文本LoRA学生（SDR关闭）及最终融合规则不变。导入baseline包含CoOp、LoRA、SDR，未改导入代码。以full-A25岭回归为分析锚点，只允许原25图中心化特征空间及截距内的变化，不使用任意2048维零空间。原生学生、教师融合的6000次预测逐项重放。', '',
        '采用UAI2026岭回归Rashomon椭球这一已有工具。128个miniImageNet源训练任务的独立B25拟合在A目标上的超额，取预定95%经验分位作为唯一半径3.3036131933；在任何源验证／目标结果之前冻结。该值不是95%目标标签覆盖保证。96个源验证任务检查参考拟合范围；四域80旧任务用于机制开发。源域接收模型为冻结CLIP岭回归，目标接收模型为真实联合适配baseline，未把二者混称为相同函数。', '',
        '对原native a→融合b的改判，构造使b−a间隔降到−1e−8的最小能量扰动。具体反例必须保持A25标签全部正确，并在预定椭球内；失败只记未解决。若连无标签约束的最小翻转成本也超出预算，才在声明的模型族内认证该顺序。full-A点模型已经反对该顺序时单列；有反例时固定退回native，其他情况不变。反对一个类对不等于反例模型会完整预测native类。', '',
        '| 域 | 原学生 | 原教师融合 | 竞争解释拒绝 | 同数量低间隔拒绝 | 同数量标准化间隔拒绝 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for d in cfg['datasets']+['target_all']:
        a=s['aggregate'][d];p=a['policies'];lines.append('| '+d+' | '+' | '.join(str(p[n]['correct']) for n in ['native','fusion','challenger_reject','margin_matched','normalized_margin_matched'])+' |')
    lines+=['','原融合821次改判含301次纠错、175次改错、345次双方都错。竞争解释拒绝724次，避免154次改错，同时丢失267次纠错；正确数4090→3977。与同数量随机期望3976.482、普通低间隔3977、标准化间隔3974、原五头最小间隔3975比较，没有建立额外判别价值。相对原融合−1.883pp，预定家族校正98.333%开发集描述区间[−2.783,−1.017]；相对低间隔0pp，[−0.183,+0.200]，不能将其称为独立等效性证明。', '',
        '77/80个锚点在A25全部正确。所有821个目标改判在无A标签约束的椭球内都可翻转，故没有通过该松弛认证的顺序；加入标签约束后出现723个新反例、1个点反例、40个未解决、57个来自未完全拟合A的锚点。在628次原五头一致的改判中，具体新反例覆盖212次有益指导和112次有害指导。构造出反对意见，未能说明哪次教师指导有害。', '',
        '源验证也出现同样的泛化限制：原融合比冻结接收模型多正确25张（2336对2311），竞争解释拒绝后只多1张（2312）。因此，这个固定拒绝规则的损失不能只归因于医学域迁移。', '',
        '| 独立参考拟合检查 | 椭球内 | A标签全部正确 | 同时满足 |',
        '| --- | ---: | ---: | ---: |',
        '| 源训练128任务 | 123 | 54 | 54 |',
        '| 源验证96任务 | 91 | 38 | 38 |',
        '| 目标8旧任务 B25 | 3 | 1 | 1 |', '',
        '源经验半径对另一组参考拟合的覆盖不能外推到目标域。另一方面，源验证覆盖较高时，它也已质疑大部分有益指导。两件事需分开：参考估计分布的范围、对教师错误的选择性。B参考拟合不是真值函数，未将其不在集合里解释为真值不在集合里；8个目标任务也不足以估计一般覆盖率。目标B的8次拟合只在主预测冻结后核算，不进入任何策略或半径。', '',
        '事后仅报告翻转成本分布及与有害／有益指导的排名关系，不选择半径或新阈值，详见JSON的posthoc_cost_accounting。保持原先对support内一致、投影内修正和源风险迁移的反例，不改写成support没有信息或教师方法整体失败。', '',
        '独立QR／原始矩阵计算复现224组源参考、8组额外目标参考、176个任务函数、67200个策略预测、763个具体新反例及15个预定区间，全部通过。审核器在结果分析前单独登记FP64输入转换，原固定版本保留，科学预测不变。主正式读出拟合536次，另有玩具与独立审核重算；无视觉前向、新神经训练或GPU。旧任务及图片重复，患者／病灶独立性未认证。', '',
        '本结果不支持将“存在support相容的反例”直接用作教师拒绝依据，也没有否定有合理结构约束的竞争模型。关键缺口是合理模型集合与实际纠错价值的联系；近最优拟合、预测范围、标签覆盖、选择价值和学生学习均不能互相替代。当前不据此添加半径搜索或新门控。尚无公平5-shot单学生四域提分或独立确认。']
    OUT.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    write(run/'environment.json',dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),
        command=[sys.executable,*sys.argv],LD_LIBRARY_PATH_unset='LD_LIBRARY_PATH' not in os.environ,GPU_seconds=0))
    (run/'pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    shutil.copy2(__file__,run/'source'/Path(__file__).name)
    write(run/'curation_record.json',dict(source_sha256=sha(__file__),command=[sys.executable,*sys.argv],
        artifacts={str(OUT.with_suffix(ext).relative_to(ROOT)):sha(OUT.with_suffix(ext)) for ext in ['.json','.md','.tsv']},goal_complete=False))
    print(dict(status='curated_and_aggregate_checked',posthoc_costs=account['target_all'],goal_complete=False))


def reconcile(run):
    r=read(OUT.with_suffix('.json'));s=read(run/'summary.json');receipt=read(run/'page_receipt.json')
    assert r['aggregate']==s['aggregate'] and r['statistics']==s['statistics']
    for g in ['source_hashes','input_hashes']:
        for p,h in read(run/'registration.json')[g].items():assert sha(p)==h,p
    for n,h in r['source_pins'].items():assert sha(run/n)==h,n
    for n in ['audit.json','aggregate_audit.json']:assert read(run/n)['status']=='passed'
    ids=receipt['edit_receipt']['operation_results'][0]['created_block_ids']
    assert receipt['markdown_readback_exact']
    assert '\n\n'.join(b['markdown'] for b in receipt['readback']['content']['blocks'] if b['id'] in ids)==receipt['intended_markdown']
    memo=ROOT/'docs/NATIVE_DECISION_TRANSFER.md';body=memo.read_text();heading='## Support 相容的竞争解释与教师纠错价值'
    if heading not in body:
        body+='\n\n'+heading+'\n\n2026年10月23日。采用已有岭回归Rashomon椭球，在旧A25中心化空间加截距内构造类对反例。唯一半径由128源训练任务独立参考拟合的95%经验分位确定，预测前冻结；具体反例必须保持原A25全部标签正确。保留原五头Qwen教师、80个联合CoOp＋双编码器LoRA学生（SDR关闭）与原融合。\n\n6000条目标预测：native3964、融合4090、竞争解释拒绝3977；同数量普通间隔3977、标准化间隔3974、五头最小间隔3975、随机期望3976.482。拒绝724次，避免154次改错却丢267次纠错。原五头一致的628次改判中，新反例覆盖有益212、有害112；反对意见不具有足够的错误特异性。源验证融合2336比native2311多25张，拒绝后2312，故不能把此失败只归于医学域迁移。\n\n源经验椭球含91/96个独立验证参考，但目标B仅3/8；再要求A标签全部正确时为38/96和1/8。这是参考拟合分布检查，不是真值函数覆盖。近最优范围、预测分歧、真实正确性、相对学生价值是不同对象；未进行半径或阈值救援。QP最小翻转未保留标签只记未解决，没有冒充全约束认证。\n\n全部224源参考、8额外目标参考、176函数、67200策略预测、763新反例与15区间独立QR复算通过；GPU0、无新神经训练／视觉前向。正式读出536次；旧任务仍为开发，目标B标签只在预测冻结后诊断。详见`experiments/results/support_compatible_challengers_20261023.md`与同名JSON。没有提出新门控或教师方法，四域单学生稳定提分和独立确认仍待建立。\n'
        memo.write_text(body)
    cp=ROOT/'experiments/results/kd_evidence_chain_20261020.json';chain=read(cp);q=chain['single_main_question']
    aliases=['single_main_question','active_question','single_active_question','single_active_mechanism_question'];assert all(chain[k]==q for k in aliases)
    keep=['status','active_research_unit','current_research_card','pending_mechanism_requirement','latest_page_record','page_record','latest_goal_turn_audit','current_intervention']
    chain.setdefault('before_support_compatible_challengers_20261023',{k:chain.get(k) for k in keep})
    chain['previous_goal_turn_classification']='progress: soft-audit results and action-space bounds completed,independently audited,curated and Page274verified;cross-field challenger hypothesis recorded with limits.'
    chain['status']='active_teacher_value_research_competing_explanations_completed'
    chain['last_completed_research_unit']='source_defined_support_compatible_countermodels_and_value_controls'
    chain['active_research_unit']=dict(name='support_compatible_challengers',run=str(run.relative_to(ROOT)),status='completed_independently_audited',
        curated_file=str(OUT.with_suffix('.json').relative_to(ROOT)),curated_sha256=sha(OUT.with_suffix('.json')),
        process_status='prepare51414_exit0,analysis_exit0,auditor13549_exit0',GPU_seconds=0,new_neural_fits=0,new_visual_forwards=0,goal_complete=False)
    chain['current_intervention']=dict(kind='completed_established_ridge_family_qualification_control',new_method_selected=False,
        diagnostic='Concrete contrary class-pair rules inside source-defined objective budget with A-label preservation;original predictions unchanged')
    chain['support_compatible_challengers']=dict(curated_file=str(OUT.with_suffix('.json').relative_to(ROOT)),
        finding='Support-perfect alternative pair rules exist for helpful and harmful unanimous guidance;the fixed refusal rule loses113correct versusfusion and adds no established value over matched confidence controls. Source validation has the same failure.',
        family_calibration_boundary='Independent source-refit inclusion91/96does not imply target inclusion3/8or selective correction value;exact-label intersection38/96and1/8is a different check.',goal_complete=False)
    chain['current_research_card']=dict(question=q,document=str(memo.relative_to(ROOT)),
        status='possibility_and_model_range_do_not_identify_incremental_guidance_value',
        specific_failure='The source-defined support-perfect challenger rule rejects most useful teacher corrections together with harmful ones,including in the source validation domain. It is essentially matched by simple margin rejection at equal rejection count.',
        distinguishable_explanations=[
            'Worst-case model possibility and reference-estimation coverage are not teacher-correctness probabilities or receiver-relative utility.',
            'Source-to-target reference-distribution mismatch also exists,but cannot alone explain the source-domain refusal failure.',
            'The weak fitting/regularization-based model family may permit adversarial but semantically implausible rules. Tighter arbitrary radii would be an unvalidated substitute.',
            'Useful teacher changes remain present in raw fusion and earlier actual student controls;their acquisition and preservation should not be replaced by another generic confidence selector.'],
        targeted_modification='No new method selected. Stop automatic uncertainty/radius/gate variants. Reconcile what additional knowledge is transferred with the actual student acquisition evidence;any challenger improvement must define structural plausibility and incremental value beyond existing controls.',
        falsifiers=['If a supposedly structured validator only reproduces normalized-margin ranking,it adds no identified decision information.',
            'Avoided harmful guidance must be assessed together with lost helpful guidance at matched intervention rate.',
            'A wrong order can remain stable in a misspecified family;new-image and actual student outcomes are required.',
            'Failure of this single fixed family does not refute constrained comparison,teacher learning or support information.'],
        qualified_new_method=False,goal_complete=False)
    chain['pending_mechanism_requirement']='Preserve one acquisition/value chain. A source-defined hypothesis range plus support-label fit did not qualify useful guidance even on source validation. Do not tune a target radius or add a calibration/gate by default. Determine a specific teacher-information/learning mechanism using the existing actual student controls and ordinary prior-art transfer baselines before another method intervention. Fair four-domain single-student gain and fresh confirmation remain unmet.'
    record=dict(page_id=receipt['page_id'],sequence=receipt['sequence'],receipt=str((run/'page_receipt.json').relative_to(ROOT)),receipt_sha256=sha(run/'page_receipt.json'),markdown_readback_exact=True)
    chain['latest_page_record']=record;chain['page_record']=record;chain['pending_page_sync']=False
    chain['research_memo']={'path':str(memo.relative_to(ROOT)),'sha256':sha(memo)};chain['research_memo_sha256']=sha(memo)
    chain['latest_goal_turn_audit']=dict(classification='progress',evidence=str(OUT.with_suffix('.json').relative_to(ROOT)),
        changed_action='Generic support-consistent adversarial possibility is not an adequate teacher-error selector;source failure prevents blaming target shift alone. Do not launch radius tuning or a new gate.',
        completion_unproven=True,unfinished=['Specific transferable mechanism and targeted remedy','Actual finite single-student gains on four exact datasets','Fresh independent confirmation'],GPU_seconds=0)
    chain['goal_complete']=False;chain['as_of_UTC']=datetime.now(timezone.utc).isoformat();write(cp,chain)
    rows=list(csv.DictReader(OUT.with_suffix('.tsv').open(),delimiter='\t'));assert len(rows)==176
    for row,original in zip(rows,s['episodes']):
        assert row['task_id']==original['task_id']
        for name in NAMES:close(float(row[name]),original['policies'][name]['correct'])
    write(run/'final_integrity_audit.json',dict(status='passed',all_original_source_input_pins_unchanged=True,
        all_independent_QR_and_aggregate_audits_passed=True,all176TSV_rows_replayed=True,page_sequence=receipt['sequence'],
        page_markdown_exact=True,question_aliases_preserved=True,chain_sha256=sha(cp),memo_sha256=sha(memo),
        curated_sha256=sha(OUT.with_suffix('.json')),source_sha256=sha(__file__),command=[sys.executable,*sys.argv],
        GPU_seconds=0,new_neural_fits=0,new_visual_forwards=0,goal_complete=False))
    print(dict(status='reconciled_and_audited',page_sequence=receipt['sequence'],goal_complete=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['curate','reconcile']);p.add_argument('--run',required=True);a=p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if a.stage=='curate':curate(ROOT/a.run)
    else:reconcile(ROOT/a.run)
