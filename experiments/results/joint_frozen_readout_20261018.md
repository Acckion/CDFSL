# 冻结与适配特征联合读出

2026年10月18日，复用四域各20个5-way5-shot开发episode，共80个任务、6000次query预测。仅CPU缓存读出，未新增适配、GPU计算、下载或query调参。

主候选将适配全局F与冻结B等权拼接，/sqrt(2)；B沿用固定的全局、中间层CLS与2×2池化patch融合。所有岭回归lambda1、float64、support内中心化。

| 数据集 | 原始联合模型 | 适配全局＋岭回归 | 适配全局＋冻结全局 | 适配全局＋冻结B | 适配全局复制 |
|---|---:|---:|---:|---:|---:|
| CropDiseases | 95.00 | 95.07 | 95.20 | 95.20 | 95.07 |
| EuroSAT RGB | 93.60 | 93.67 | 93.47 | 93.67 | 93.67 |
| ISIC 2018 Task 3 | 51.33 | 51.20 | 51.47 | 51.47 | 51.20 |
| ChestX | 24.33 | 24.20 | 24.00 | 24.13 | 24.20 |
| 四域平均 | 66.07 | 66.03 | 66.03 | 66.12 | 66.03 |

按episode在各域内配对bootstrap4000次，seed2080，四域等权：

- joint_frozen_B_minus_native_joint: +0.050 pp，95%区间[-0.167, 0.250]。
- joint_frozen_B_minus_adapted_F: +0.083 pp，95%区间[-0.033, 0.200]。
- joint_frozen_B_minus_joint_frozen_F: +0.083 pp，95%区间[0.000, 0.167]。
- joint_frozen_F_minus_native_joint: -0.033 pp，95%区间[-0.250, 0.183]。
- joint_frozen_F_minus_adapted_F: -0.000 pp，95%区间[-0.133, 0.133]。
- adapted_F_minus_native_joint: -0.033 pp，95%区间[-0.250, 0.167]。
- adapted_F_copy_minus_adapted_F: +0.000 pp，95%区间[0.000, 0.000]。

预先固定的门槛组件：{"macro_gain_at_least2pp": false, "paired_lower_vs_native_positive": false, "at_least_two_positive_domains": true, "no_domain_drop_below_minus1pp": true, "beyond_adapted_readout": false, "beyond_frozen_global": false, "duplicate_equivalence": true}；继续门槛通过：False。

纠正/误改原始联合模型：{"native_joint": {"corrected": 0, "harmed": 0}, "adapted_F": {"corrected": 21, "harmed": 23}, "frozen_F": {"corrected": 413, "harmed": 880}, "frozen_B": {"corrected": 434, "harmed": 648}, "joint_frozen_F": {"corrected": 22, "harmed": 24}, "joint_frozen_B": {"corrected": 25, "harmed": 22}, "adapted_F_copy": {"corrected": 21, "harmed": 23}}。

全部80个缓存/manifest核对与独立特征拼接复算通过，最大分数误差2.5e-15；总CPU墙钟23.4秒，峰值进程RSS163.3MiB。

结论仅针对当前固定表示和线性读出；这些是已研究过的开发任务，不作患者/病灶级泛化结论。没有通过门槛时不自动扩大实验或搜索融合权重。

冻结协议：docs/JOINT_FROZEN_READOUT_DIAGNOSTIC.md；原始记录：experiments/runs/20261018T035424_883102Z_joint_frozen_readout。

数值更正：统计均值及区间端点清除12位小数以下尾差后再判断是否大于零。初次运行的8.88e-17下界按零处理；预测与准确率不变，原始运行保留于experiments/runs/20261018T035133_945076Z_joint_frozen_readout。两次运行合计CPU墙钟46.7秒。

主候选纠正25次、误改22次，净多对3次；相对原始联合模型+0.05个百分点，95%区间[-0.17,0.25]。未达到继续门槛，停止当前固定冻结表示的融合与门控分支；本实验未证明它对联合baseline有实用的增量价值。

关键结果已简记到 [CrossTransformers](https://chatgpt.com/space/page_6ac3de6c4d6481918242dc9b30133dbe) 第37节，读回核对通过，保留全部251个原有块。
