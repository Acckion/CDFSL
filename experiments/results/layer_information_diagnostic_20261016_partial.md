# CLIP 局部与中间层信息诊断阶段结果

完成74/80个预定episode：CropDiseases、EuroSAT RGB、ISIC 2018 Task 3各20个，ChestX14个。单卡60分钟上限触发后停止，六个未完成任务为ChestX第14–19号。以下等权四域平均仅为阶段性诊断，不判定正式80任务门槛。

| 数据集 | 冻结全局 F | 冻结融合 B | 联合 CoOp＋LoRA | 适配 F | 适配 B |
|---|---:|---:|---:|---:|---:|
| CropDiseases | 88.47 | 92.67 | 95.00 | 95.07 | 95.33 |
| EuroSAT RGB | 78.47 | 84.87 | 93.60 | 93.67 | 93.80 |
| ISIC 2018 Task 3 | 44.27 | 47.80 | 51.33 | 51.20 | 51.20 |
| ChestX | 22.76 | 25.05 | 24.38 | 24.48 | 24.19 |
| 四域平均 | 58.49 | 62.60 | 66.08 | 66.10 | 66.13 |

所有岭回归同用lambda1、support内中心化及自由截距。B固定融合最终全局CLS、第8/12层CLS和2×2网格patch均值；联合模型SDR关闭、两编码器LoRA，每episode100步。没有query调参或选择层。

- frozen_B_minus_frozen_F: 4.105 pp，分域抽样95%区间[3.129, 5.133]。
- frozen_B_minus_native_joint: -3.483 pp，分域抽样95%区间[-4.781, -2.302]。
- frozen_B_minus_frozen_F_RBF: 2.229 pp，分域抽样95%区间[1.128, 3.367]。
- frozen_B_minus_frozen_G: 1.960 pp，分域抽样95%区间[1.150, 2.783]。
- frozen_B_minus_frozen_B_shuffle_mean: 0.219 pp，分域抽样95%区间[-0.248, 0.698]。
- adapted_B_minus_adapted_F: 0.029 pp，分域抽样95%区间[-0.224, 0.295]。
- adapted_B_minus_native_joint: 0.052 pp，分域抽样95%区间[-0.281, 0.369]。

主要读出已用独立核均值实现复算，预测一致，最大分数差2.89e-15。

原始记录：experiments/runs/20261016T100800_195733Z_layer_information_diagnostic。冻结协议：docs/LAYER_INFORMATION_DIAGNOSTIC.md。
