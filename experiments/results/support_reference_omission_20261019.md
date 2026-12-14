# Support参照缺失诊断

2026年10月19日。复用三组各4-shot模型，比较同一个query在“最近同类support被省略”与其他拟合中的真实类别log概率。最近/最远均由冻结CLIP全局F定义；query真类仅用于事后机制诊断，不是推理可用信息。回归扣除每张query难度与每个类别/子模型整体强弱，显式225×86设计矩阵OLS独立复算。

| 指标 | 旧8任务0/1 | 新8任务100/101 |
|---|---:|---:|
| 最近参照缺失NLL惩罚 | 0.239 | 0.229 |
| 配对95% | [0.189,0.289] | [0.205,0.253] |
| 最远参照缺失NLL惩罚 | −0.230 | −0.225 |
| 最近减最远 | 0.469 | 0.454 |
| 最近参照缺失准确率系数，百分点 | 8.86 | 10.30 |
| 类内打乱对应关系单侧p | 0.001 | 0.001 |

新8任务的最近参照缺失NLL惩罚，CropDiseases0.079、EuroSAT RGB0.178、ISIC 2018 Task 3为0.389、ChestX0.271，四域均为正。预先固定的两阶段机制门槛通过。

这支持“support对某张query的作用不等价”的关联，但不是随机干预单一参照的因果证明：每个子模型同时省略所有5类的一张图片。冻结cosine最近也不是经验证的语义角色。新任务分类宏观结果已先查看，这属于探索性机制复核，不能包装为未触碰的确认性研究，也未证明任何新分类方法有效。

旧任务CPU1.01秒；新任务只补冻结特征、0新训练，GPU60.52秒，CPU汇总/审核1.68秒。初始适配参数精确对齐，LoRA有效更新为零，四域冒烟验证hook不改变logits及重复特征一致，独立OLS、来源和随机对照检查通过。

配置：experiments/configs/support_reference_omission.json 与 support_reference_replication.json。原始记录：/home2/fbohan/CDFSL/experiments/runs/20261018T184737_198987Z_support_reference_omission；/home2/fbohan/CDFSL/experiments/runs/20261018T185053_381978Z_support_reference_replication。
