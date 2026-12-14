# 关系损失的共同吸引诊断 2026年10月19日

受控冻结support诊断支持：raw cosine直接传入KL算子时，其视觉更新主要体现共同吸引。但这不是MDT完整训练的复现，也不是准确率提升。

在固定目标T下，公开代码调用的标准算子为 L=mean(exp(T)·(T−A))，对当前相似度A的偏导为−exp(T)/numel。即使A=T，特征梯度也可非零。将权重W=exp(T)精确拆成mean(W)全1矩阵与剩余项，可以分别测量共同吸引与关系差异的作用。这里仅研究视觉参数偏导；若文本目标可训练，其梯度须另计。

固定四域各20个既有episode，只取原冻结CLIP的25个support全局特征，设T为当前视觉自关系并detach。测量特征空间梯度，不拟合模型、不读query特征或标签。先通过人工数据smoke，再做真实support。

| 数据集 | 原梯度与共同吸引余弦 中位数 | 剩余项梯度范数/原梯度范数 中位数 | 类内减类间相似度的一阶变化 |
| --- | ---: | ---: | ---: |
| CropDiseases | 0.999512 | 0.0402 | -0.0213194 |
| EuroSAT RGB | 0.999066 | 0.0555 | -0.0200818 |
| ISIC 2018 Task 3 | 0.999667 | 0.0325 | -0.00341755 |
| ChestX | 0.999854 | 0.0200 | -0.000444097 |

四域的共同吸引方向余弦均超过0.999，类内减类间相似度差的一阶变化均为负；80个episode的平均非对角相似度均趋于增加。预定的至少三个域余弦≥0.95、至少三个域类间区分差缩小及独立数值核验门槛均通过。

精确梯度分解、独立PyTorch autograd及中心有限差分通过；最大误差分别8.03e−17、1.12e−16、1.74e−12。CPU5.74秒，2线程，GPU0、新神经训练0。此前的人工算子复核另用CPU0.15秒，GPU0。

这个结果仅描述视觉自目标、无图像增强、无时间变化和文本混合的受控探针。原MDT方法本来就包含早期视觉判别性抑制，因此整体收缩不能自动视为意外错误。特征空间方向也不等于经过网络Jacobian及AdamW后的参数更新。原联合CoOp＋LoRA baseline没有该损失，不能用此解释其错误。现阶段没有证明归一化能提分，没有复现或否定原论文的准确率，也不主张这是新方法。

这条线索提出一个可检验的问题：关系约束的收益究竟来自类别之间的结构，还是来自共同吸引及其更新强度？应先在实际参数梯度中分离这两者，不能把添加一个标准KL算子直接作为论文贡献。

官方代码固定commit dcfeba5a849d061c87bc4feda6bf76a992927c24；公开调用位于[lora_mind.py](https://github.com/zhenyuZ-HUST/CVPR26-Mind-the-Discriminability-Trap/blob/dcfeba5a849d061c87bc4feda6bf76a992927c24/lora_mind.py#L222-L240)。完整设置、每任务指标与限制见 experiments/results/relation_attraction_diagnostic_20261019.json；可复查算子脚本为 scripts/check_mdt_relation_contract.py，真实support诊断脚本为 scripts/diagnose_relation_attraction.py。
