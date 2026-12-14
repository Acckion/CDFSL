# Support子集新任务确认

2026年10月19日。固定四域episode100/101，共8个新任务，5-way5-shot，每类15个query。冻结原3子集方案，与同任务的3个完整support种子模型比较；同100步、CoOp＋两编码器LoRA、SDR关闭、同预处理和class prompts。48次正式拟合全部完成，无失败。

| 数据集 | full_seed0 | full_mean_member | full_seed_ensemble | subset_mean_member | primary | secondary_mean_logits |
|---|---:|---:|---:|---:|---:|---:|
| CropDiseases | 91.33 | 91.33 | 91.33 | 90.00 | 89.33 | 90.00 |
| EuroSAT RGB | 92.67 | 91.78 | 92.00 | 90.89 | 91.33 | 92.00 |
| ISIC 2018 Task 3 | 61.33 | 62.00 | 62.67 | 57.56 | 62.67 | 62.00 |
| ChestX | 31.33 | 33.11 | 34.67 | 29.78 | 34.00 | 33.33 |
| macro | 69.17 | 69.56 | 70.17 | 67.06 | 69.33 | 69.33 |

主候选相对联合seed0仅+0.17个百分点，配对95%[-2.50,2.83]；相对同为3模型的完整support种子集成为−0.83，[-2.17,0.50]。相对平均子集单体仍有+2.28，[0.39,4.17]，但不足以补偿子集单体的下降。CropDiseases与EuroSAT RGB相对seed0分别−2.00、−1.33；继续门槛失败。

开发任务的+1.50个百分点未得到确认。停止固定3子集候选，不以次要logit均值挽救，也不启动门槛不满足的5成员平衡对照。互补性较强不等价于最终精度提升。尚未证明删去support造成关键证据丢失，后者只能作为新机制假设。

独立审核核对全部48组初始/训练后检查点哈希、support/query隔离、标量概率、分类、配对统计和门槛，最大分数差4.45e-16。GPU1089.93秒，约18.17分钟；峰值3.51GiB。新episode复用原benchmark图片池，不作为独立患者/病灶或全新图片测试集。

配置：experiments/configs/support_subbagging_confirmation.json。原始记录：experiments/runs/20261018T181837_735691Z_support_subbagging_confirmation。
