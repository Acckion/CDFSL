单图类别相符性证据诊断，2026年10月19日

同一8个5-way5-shot开发任务，原始CLIP类别名称、原图resize257/center224；现有Qwen3-VL-2B-Instruct，语言层NF4，视觉/lm_head BF16，固定单图单候选yes/no问题。每图五个独立候选，未提供正确类别或其他support图。不是训练过的QwenReranker，也不是DeCoDe复现。

| 数据集 | VLM5维分数 留一准确率 | 冻结CLIP5维类别分数 留一准确率 |
| --- | ---: | ---: |
| CropDiseases | 76% | 72% |
| EuroSAT RGB | 54% | 42% |
| ISIC 2018 Task 3 | 20% | 18% |
| ChestX | 14% | 8% |
| 等权平均 | 41% | 35% |

每个域50个support决策。每次仅其余24个support用于分支归一化和岭回归λ1，适配过的CLIP没有作为留一对照。VLM纠正37个CLIP5分数错误，但最低域准确率14%未达到预设20%继续门槛。未评估任何原query图像，未运行融合或改变阈值。

仅说明当前2B/NF4/224px、固定名字问题的分数不够可靠。不能推断图像没有医学判别信息、VLM隐藏状态无用、或专门训练的检索模型无效；CLIP5分数也不等于完整512维特征。yes/no原生概率质量接近1只说明输出格式遵循。

模型冻结校验和独立输入、像素、SVD留一分类审核通过。首次审核误用不支持的NumPy输出，随后顺序logaddexp在150k词表上累计误差超出原1e-11容差；修复为原生PyTorch输出和math.fsum，保持容差及全部科学设置。两次失败及三份审核源码保留，无GPU重跑。

GPU146.83秒，峰值2.090GiB；CPU准备34.12秒，累计审核69.01秒。无新训练或下载。

原始记录：experiments/runs/20261019T104215_471246Z_semantic_compatibility_evidence。结果：experiments/results/semantic_compatibility_evidence_20261019.json。
