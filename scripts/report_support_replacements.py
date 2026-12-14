"""Render reviewed numerical results and a separately authored interpretation."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def read(path):return json.loads(Path(path).read_text())
def rows(path):
    with Path(path).open() as stream:return list(csv.DictReader(stream))
def esc(x):return html.escape(str(x))


def table(headers,values):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in values)+'</tbody></table></div>'


def main(run):
    out=run/'analysis';checks=read(out/'independent_checks.json');assert checks['status']=='passed'
    interpretation=read(out/'interpretation.json');ends=rows(out/'all_endpoints.csv');references=rows(out/'reference_endpoints.csv');consistency=rows(out/'consistency_summary.csv');tasks=read(run/'tasks.json');cfg=read(run/'config.json');summary=read(out/'summary.json')
    assert not (out/'index.html').exists(),'Preserve an existing interpretation'
    summaries=[]
    for dataset in cfg['datasets']:
        for mode in ('joint','vision_only','text_only'):
            selected=[r for r in ends if r['dataset']==dataset and r['mode']==mode and r['seed']=='0']
            base=[r for r in references if r['dataset']==dataset and r['mode']==mode and r['seed']=='0']
            def avg(field):return float(np.mean([float(r[field]) for r in selected]))
            summaries.append({'dataset':dataset,'mode':mode,'seed':0,'tasks':2,'replacement_fits':len(selected),
              'reference_query_accuracy_pct':float(np.mean([float(r['query_accuracy_pct']) for r in base])),
              'replacement_query_accuracy_pct':avg('query_accuracy_pct'),'query_accuracy_change_pp':avg('query_accuracy_change_pp'),
              'mean_absolute_query_accuracy_change_pp':float(np.mean([abs(float(r['query_accuracy_change_pp'])) for r in selected])),
              'query_prediction_flip_pct':avg('query_prediction_flip_pct'),'query_probability_tv':avg('query_probability_tv'),
              'query_centered_logit_rms':avg('query_centered_logit_rms'),'removed_true_probability_change':avg('removed_true_probability_change'),
              'inserted_true_probability_change':avg('inserted_true_probability_change'),'fixed_heldout_probability_tv':avg('fixed_heldout_probability_tv')})
    summary_table=table(['数据集','适配方式','参考→替换后平均query准确率','平均绝对准确率变化','query类别改变','query概率距离','query得分变化RMS'],[[esc(r['dataset']),{'joint':'联合','vision_only':'只适配视觉','text_only':'只适配文本'}[r['mode']],f"{r['reference_query_accuracy_pct']:.2f}% → {r['replacement_query_accuracy_pct']:.2f}%",f"{r['mean_absolute_query_accuracy_change_pp']:.2f}个百分点",f"{r['query_prediction_flip_pct']:.2f}%",f"{r['query_probability_tv']:.4f}",f"{r['query_centered_logit_rms']:.4f}"] for r in summaries])
    consistency_table=table(['数据集/任务','位置影响的种子秩相关','候选图秩相关','扣除类均值后的候选秩相关','前5位置平均响应/全部位置均值'],[[esc(r['dataset'])+' / '+esc(r['task_id']),*(f"{float(r[k]):.3f}" if r[k] else '不可定义' for k in ('joint_seed_rank_correlation','candidate_rank_correlation','candidate_within_class_centered_rank_correlation','top5_mean_over_all25_mean'))] for r in consistency])
    findings=''.join('<section><h2>'+esc(f['title'])+'</h2><p>'+esc(f['body'])+'</p>'+('<figure><a href="figures/'+esc(f['figure'])+'"><img src="figures/'+esc(f['figure'])+'"></a></figure>' if f.get('figure') else '')+'</section>' for f in interpretation['findings'])
    posthoc=read(out/'posthoc_geometry_and_full_fit.json')
    phase_table=table(['数据集','配对次数','双方各自25张训练图稳定全对的起始步数（中位）','该时刻query概率距离','至第100步额外增加','替换模型query准确率在此后平均变化'],[[esc(r['dataset']),r['fits'],f"{r['median_all25_stable_step']:.1f}",f"{r['mean_query_tv_at_fit']:.4f}",f"{r['mean_query_tv_increase_after_fit']:.4f}",f"{r['mean_query_accuracy_change_after_fit_pp']:+.2f}个百分点"] for r in posthoc['both_joint_seeds_all25_phase']])
    phase_section='<section><h2>双方各自25张训练图全部分对之后，后续变化带来了什么</h2>'+phase_table+'<p>这是结果查看后的补充分析：原注册指标针对共同24张图，此处额外检查双方各自全部25张图。起始步数由完整训练轨迹事后确定，不是可部署的早停规则，也没有用query选步数。两个医学域在此阶段继续增大两模型对query的差异，但平均query准确率变化接近零；CropDiseases则仍有明显收益。因此，训练误差清零后的变化不能一概视为有害。</p><p><a href="posthoc_geometry_and_full_fit.json">补充分析定义与汇总</a> · <a href="posthoc_geometry_and_full_fit.csv">逐次补充指标</a></p></section>'
    cases=[]
    for dataset in cfg['datasets']:
        subset=[r for r in ends if r['dataset']==dataset and r['mode']=='joint' and r['seed']=='0' and r['task_id'].endswith('ep40')]
        ordered=sorted(subset,key=lambda r:(float(r['query_probability_tv']),int(r['slot']),int(r['candidate'])))
        for label,r in [('较小响应实例',ordered[0]),('较大响应实例',ordered[-1])]:
            t=next(t for t in tasks if t['task_id']==r['task_id']);slot=int(r['slot']);incoming=int(r['inserted_index']);c=int(r['replaced_class'])
            cases.append('<article><h3>'+esc(dataset)+'：'+label+'</h3><div class="images"><figure><img src="thumbnails/'+esc(r['task_id'])+'_'+str(slot)+'.jpg"><figcaption>原训练图，位置'+str(slot)+'</figcaption></figure><figure><img src="thumbnails/'+esc(r['task_id'])+'_'+str(incoming)+'.jpg"><figcaption>同类候选'+r['candidate']+'</figcaption></figure></div><p>数据集标签：'+esc(t['class_names'][c])+f"；query概率距离{float(r['query_probability_tv']):.4f}，类别改变{float(r['query_prediction_flip_pct']):.2f}%。</p><p><a href=\"viewers/{r['fit_id']}.html?image=50\">打开这次替换：选择任意图片，比较全部101步</a></p></article>")
    all_table=[]
    for r in ends:
        link='viewers/'+r['fit_id']+'.html'
        all_table.append('<tr data-domain="'+esc(r['dataset'])+'" data-mode="'+r['mode']+'" data-seed="'+r['seed']+'"><td>'+esc(r['dataset'])+'</td><td>'+esc(r['task_id'])+'</td><td>'+r['mode']+'</td><td>'+r['seed']+'</td><td>'+r['slot']+'</td><td>'+r['candidate']+'</td>'+''.join('<td>'+f'{float(r[k]):.4f}'+'</td>' for k in ('query_probability_tv','query_centered_logit_rms','query_prediction_flip_pct','query_accuracy_change_pp'))+'<td><a href="'+link+'">逐图比较</a></td></tr>')
    class_table=table(['任务','类别C1—C5（位置0—4、5—9……）','完整数据'],[[esc(t['dataset'])+' / '+esc(t['task_id']),'<br>'.join('C'+str(i+1)+': '+esc(n) for i,n in enumerate(t['class_names'])),'<a href="tasks/'+esc(t['task_id'])+'/paired_step_metrics.csv">逐步分组</a> · <a href="tasks/'+esc(t['task_id'])+'/per_image_endpoint.csv">逐图摘要</a>'] for t in tasks])
    extra=[('position_flip_heatmap.png','位置×步数：类别翻转'),('position_response_distribution.png','25个位置的响应分布'),('class_influence.png','替换某一类对各query类的影响'),('response_after_support_fit.png','共同训练图拟合之后，模型差异如何变化'),('initial_geometry_vs_response.png','初始图像差异与最终响应的关系')]
    style='body{font:17px/1.75 system-ui;max-width:1450px;margin:35px auto;padding:0 24px;color:#23394d;background:#f7f9fc}h1{font-size:31px}h2{font-size:23px;margin-top:32px}section{margin:28px 0;padding:24px;background:white;border:1px solid #dce5ee;border-radius:10px}img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;border:1px solid #dde5ed;text-align:left}th{background:#f0f4f9}.scroll{overflow-x:auto}.small,small{font-size:14px;color:#566f82}a{color:#245e9f}.casegrid{display:grid;grid-template-columns:1fr 1fr;gap:20px}article{padding:18px;border:1px solid #dce5ee;background:white;border-radius:9px}.images{display:flex;gap:20px}.images img{width:150px;height:145px;object-fit:contain}figure{margin:15px 0}figcaption{font-size:13px}select{font:inherit;padding:7px}details{padding:15px;border:1px solid #dce5ee;margin:15px 0}summary{cursor:pointer}@media(max-width:850px){.casegrid{grid-template-columns:1fr}.images img{width:110px}}'
    title=interpretation['title'];lead=interpretation['lead']
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+esc(title)+'</title><style>'+style+'</style><h1>'+esc(title)+'</h1><p>'+esc(lead)+'</p><p class="small">8个开发任务，25个位置×2张同类候选；联合适配两个种子，单侧对照各一个匹配种子。固定训练100步，观察第0—100步。1,640个预定运行，另有8次独立进程技术复核。</p>'+findings+'<section><h2>只替换一张图，整体影响有多大</h2>'+summary_table+'<p>表中为匹配seed0的比较，每域两个任务、每任务50次单图替换。平均带符号准确率变化可以抵消；绝对变化描述扰动大小，也不表示收益。所有任务均为此前已观察的开发数据，位置、候选、种子与图片不是新增独立任务。</p><p>概率距离为总变差距离，范围0—1；得分变化先去掉各类别共同的偏移。最大类别概率是模型输出，不是其正确率。</p></section><section><h2>位置、候选与种子的重复性</h2>'+consistency_table+'<p>候选图相关性既可能包含类别差异，也可能包含位置差异；因此另列扣除各类位置平均响应后的相关性。前5位置比值只是响应集中程度，不能解释为其对错误的因果贡献。</p><figure><a href="figures/seed_repeatability.png"><img src="figures/seed_repeatability.png"></a></figure></section><section><h2>两张实际训练图的替换实例</h2><p>下面在每域episode40、联合seed0中，事后选取概率响应较大与较小的实例以便阅读。它们不构成选图、删图或训练策略；全部替换均在下方提供。</p><div class="casegrid">'+''.join(cases)+'</div></section><section><h2>进一步查看证据</h2>'+''.join('<details><summary>'+esc(caption)+'</summary><a href="figures/'+name+'"><img src="figures/'+name+'"></a></details>' for name,caption in extra)+'</section><section><h2>全部1,600次单图替换</h2><p><label>数据集 <select id="domain"><option value="">全部</option>'+''.join('<option>'+esc(d)+'</option>' for d in cfg['datasets'])+'</select></label> <label>适配方式 <select id="mode"><option value="">全部</option><option>joint</option><option>vision_only</option><option>text_only</option></select></label> <label>种子 <select id="seed"><option value="">全部</option><option>0</option><option>1</option></select></label> <span id="count"></span></p><p class="small">joint=联合；vision_only=只适配视觉；text_only=CoOp与文本LoRA。seed1仅用于联合适配重复，不混入seed0单侧比较。</p><div class="scroll"><table id="fits"><thead><tr><th>数据集</th><th>任务</th><th>方式</th><th>种子</th><th>位置</th><th>候选</th><th>query概率距离</th><th>得分RMS</th><th>类别改变%</th><th>准确率变化pp</th><th>图片过程</th></tr></thead><tbody>'+''.join(all_table)+'</tbody></table></div></section><section><h2>任务类别与完整记录</h2>'+class_table+'<p><a href="posthoc_native_similarity.json">事后本类相似度核对</a> · <a href="all_endpoints.csv">全部末步配对指标</a> · <a href="domain_condition_summary.csv">数据集/条件汇总</a> · <a href="reference_endpoints.csv">参考模型</a> · <a href="independent_checks.json">独立复算</a></p><p>8个相同数据的重置对照与8次独立进程参考复核均检查完整轨迹。每个正式模型只用实际25张support更新；固定query与固定heldout不进入训练。被移除图片在替换模型中未见过，加入图片在替换模型中见过，另外24张是两模型共同训练图。</p><p>'+esc(interpretation['mechanism_boundary'])+'</p><p class="small">图像级开发诊断，不作患者/病灶级泛化结论。参数、图像、文本或某层的变化只描述过程；定位具体信息或更新机制仍需要相应的选择性干预及匹配对照。</p></section><script>function filter(){let shown=0;for(let r of document.querySelectorAll("#fits tbody tr")){r.hidden=["domain","mode","seed"].some(k=>{let v=document.getElementById(k).value;return v&&r.dataset[k]!==v});if(!r.hidden)shown++}document.getElementById("count").textContent="显示 "+shown+" 次替换"}for(let k of ["domain","mode","seed"])document.getElementById(k).addEventListener("change",filter);filter();</script></html>'
    # DOM rows use data-domain; dataset.domain is the same key as the filter.
    page=page.replace('<section><h2>位置、候选与种子的重复性</h2>',phase_section+'<section><h2>位置、候选与种子的重复性</h2>')
    page=page.replace('<p>8个相同数据的重置对照', '<p>模型保留导入框架的CoOp与LoRA，SDR关闭；它不是vanilla CLIP。为降低观察开销，本轮所有参考/替换模型均用batch125做原生评估，上一轮为batch15。本轮参考表只用原A组和指定种子，上一轮还平均了A/B与三个种子，不能把两轮汇总的差异视为方法提升。</p><p>部分逐任务曲线与散点采用各自坐标范围，用于查看任务内部形态；跨域幅度比较以共享色标热图、共享坐标得分图及数值表为准。</p><p>8个相同数据的重置对照')
    (out/'index.html').write_text(page)
    result_dir=ROOT/'experiments/results'
    name='support_replacement_trajectories_20261106'
    with (result_dir/(name+'.csv')).open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    provenance={'run':str(run),'status':'completed_descriptive_development_study','formal_fits':1640,'single_replacements':1600,'tasks':8,'extra_independent_process_checks':8,'endpoint':100,'matched_seed0_summaries':summaries,'interpretation':interpretation,'independent_checks':checks,'source_registration_sha256':hashlib.sha256((run/'registration.json').read_bytes()).hexdigest(),'analysis_registration_sha256':hashlib.sha256((run/'analysis_registration.json').read_bytes()).hexdigest(),'report_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'report_sha256':hashlib.sha256(page.encode()).hexdigest()}
    (result_dir/(name+'.json')).write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
    (out/'report_provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
    print(str(out/'index.html'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();main(a.run.resolve())
