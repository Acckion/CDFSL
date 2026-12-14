# 独立视觉证据诊断

2026年10月19日，8个既有开发任务，5-way5-shot；同support/query和224视野。冻结DINOv3-B，原CLIP为CoOp＋LoRA、SDR关闭。各分支单位范数拼接，support中心化岭回归λ1。

| 数据集 | joint | CLIP_ridge | DINO_ridge | DINO_avg_ridge | DINO_both_ridge | joint_DINO | frozenCLIP_DINO | duplicate_DINO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CropDiseases | 98.00 | 98.00 | 98.67 | 98.67 | 99.33 | 98.00 | 98.00 | 98.67 |
| EuroSAT RGB | 92.67 | 92.00 | 80.67 | 81.33 | 81.33 | 92.67 | 82.00 | 80.67 |
| ISIC 2018 Task 3 | 60.67 | 60.67 | 60.67 | 58.00 | 63.33 | 60.67 | 65.33 | 60.67 |
| ChestX | 20.00 | 21.33 | 22.67 | 25.33 | 22.67 | 21.33 | 21.33 | 22.67 |
| macro | 67.83 | 68.00 | 65.67 | 65.83 | 66.67 | 68.17 | 66.67 | 65.67 |

主候选比联合baseline高0.33个百分点，配对95%[0.33,0.33]；比适配CLIP岭回归高0.17，[-0.33,0.67]。仅ChestX为正，固定继续门槛未通过，停止此固定融合候选。每域仅2个任务，离散区间不构成独立验证。

独立SVD、来源、分类与统计复算通过；GPU共25.41秒（含失败冒烟4.87秒），0新网络训练。失败冒烟发现timm默认head为patch均值，原CLS候选保留，正式query计算前补入默认均值及CLS＋均值单模型对照。DINO使用额外LVD1689M预训练及第二编码器，不能归为同预训练预算的CLIP方法收益。224相同视野诊断与DINO默认256预处理不同。

配置：experiments/configs/independent_visual_evidence.json。原始记录：experiments/runs/20261018T174244_095789Z_independent_visual_evidence。
