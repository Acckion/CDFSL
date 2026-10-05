# 需求文档：SDR 视觉端分层解耦重构

## 引言

本文档定义了基于 SDR (Self-Disentanglement and Re-Composition) 论文实现 CLIP 视觉端分层解耦重构的功能需求。传统 Vision Transformer (ViT) 的最终输出是各层残差分支的累加 f = Σ(l=0 to L) ΔZ^l，在跨域任务（如医学图像分类）中，这种累加会导致底层风格特征（噪声、偏色）与高层语义特征（病灶特征）产生计算纠缠（Entanglement）。SDR 框架通过提取中间层特征并利用 CLIP 文本端作为语义锚点进行提纯，实现风格与语义的解耦。

## 术语表

- **System**: SDR 视觉端解耦系统
- **ViT**: Vision Transformer，CLIP 的视觉编码器
- **Residual_Block**: ViT 中的 ResidualAttentionBlock，包含自注意力和 MLP
- **Component**: 每一层 Residual Block 的增量特征 ΔZ^l
- **OSD**: Orthogonal Space Disentanglement，正交空间解耦模块
- **CPC**: Cross-modal Prototype Comparison，跨模式原型比较模块
- **AFW**: Adaptive Fusion Weight，自适应融合权重模块
- **ScoreMap**: 像素级语义相似度评分图
- **Text_Prototype**: 文本编码器输出的类别原型特征 P_text
- **Spatial_Token**: 视觉特征中的空间位置 token（不包括 CLS token）

## 需求

### 需求 1：中间层特征捕获

**用户故事：** 作为系统开发者，我希望能够捕获 ViT 每一层的增量特征，以便后续进行解耦和重组。

#### 验收标准

1. WHEN ViT 前向传播时，THE System SHALL 在每个 Residual Block 输出前记录输入特征 Z^(l-1)
2. WHEN Residual Block 完成计算时，THE System SHALL 计算增量特征 ΔZ^l = Block_l(Z^(l-1))
3. WHEN 所有层处理完成时，THE System SHALL 输出形状为 [L, B, N, C] 的特征张量（L=层数，B=批次，N=token数量，C=通道数）
4. WHEN 捕获特征时，THE System SHALL 保持原始 ViT 前向传播逻辑不变
5. WHEN 存储中间特征时，THE System SHALL 使用内存高效的方式避免显存溢出

### 需求 2：正交空间解耦（OSD）

**用户故事：** 作为系统开发者，我希望通过正交约束解决层级间的信息冗余，使不同层捕获不同的视觉模式。

#### 验收标准

1. WHEN 初始化 OSD 模块时，THE System SHALL 为每一层创建独立的线性投影层 W_osd^l ∈ R^(C×C)
2. WHEN 应用 OSD 投影时，THE System SHALL 对每层特征 F^l 应用对应的投影 F^l_osd = F^l @ W_osd^l
3. WHEN 计算正交损失时，THE System SHALL 计算 L_orth = Σ(l=1 to L) ||(W_osd^l)^T W_osd^l - I||_F^2
4. WHEN 训练时，THE System SHALL 将正交损失加入总损失函数
5. WHEN 投影矩阵更新时，THE System SHALL 确保梯度正确反向传播到投影层参数

### 需求 3：跨模式原型比较（CPC）

**用户故事：** 作为系统开发者，我希望利用 CLIP 文本原型作为语义过滤器，识别并提纯视觉特征中的语义相关内容。

#### 验收标准

1. WHEN 文本编码器输出类别原型时，THE System SHALL 获取形状为 [num_class, C] 的文本特征 P_text
2. WHEN 处理视觉特征时，THE System SHALL 分离 Spatial Tokens（排除 CLS token）得到形状 [B, HW, C] 的空间特征
3. WHEN 计算相似度时，THE System SHALL 对每一层的空间 token 与文本原型计算余弦相似度
4. WHEN 生成 ScoreMap 时，THE System SHALL 输出形状为 [L, B, H, W] 的像素级评分图
5. WHEN ScoreMap 值较高时，THE System SHALL 标记该像素为语义相关内容（Rational Content）
6. WHEN ScoreMap 在浅层高而深层低时，THE System SHALL 标记该像素为无意义风格（Meaningless Style）

### 需求 4：自适应融合权重（AFW）

**用户故事：** 作为系统开发者，我希望动态决定各层对最终诊断的贡献，自动识别哪些层在目标域最能表达关键信息。

#### 验收标准

1. WHEN 初始化 AFW 模块时，THE System SHALL 创建可学习参数 α ∈ R^L
2. WHEN 计算融合权重时，THE System SHALL 通过 Softmax 归一化 α 得到权重 w = Softmax(α)
3. WHEN 重组特征时，THE System SHALL 计算 f_final = Σ(l=1 to L) w_l · Pool(F^l_osd ⊙ ScoreMap^l)
4. WHEN 应用 ScoreMap 时，THE System SHALL 使用逐元素乘法 ⊙ 对特征进行加权
5. WHEN 池化特征时，THE System SHALL 对空间维度进行全局平均池化得到 [B, C] 形状的特征向量

### 需求 5：集成损失函数

**用户故事：** 作为系统开发者，我希望定义包含分类损失、正交损失和重构损失的总损失函数，以端到端训练 SDR 系统。

#### 验收标准

1. WHEN 计算总损失时，THE System SHALL 计算 Loss_total = Loss_cls + λ_orth * L_orth + λ_recon * L_recon
2. WHEN 计算分类损失时，THE System SHALL 使用交叉熵 Loss_cls = CrossEntropy(f_final, label)
3. WHEN 计算正交损失时，THE System SHALL 使用需求 2 中定义的 L_orth
4. WHEN 计算重构损失时，THE System SHALL 计算 L_recon = ||f_final - f_original||^2（f_original 为原始 CLIP 输出）
5. WHEN 设置损失权重时，THE System SHALL 使用可配置的超参数 λ_orth 和 λ_recon
6. WHEN 训练时，THE System SHALL 对 Loss_total 进行反向传播

### 需求 6：模型集成与训练流程

**用户故事：** 作为系统开发者，我希望将 SDR 模块无缝集成到现有的 CoOp-LoRA 训练流程中，最小化代码修改。

#### 验收标准

1. WHEN 初始化模型时，THE System SHALL 在 CustomCLIP 中集成 SDR 模块
2. WHEN 前向传播时，THE System SHALL 先获取文本原型，再处理视觉特征
3. WHEN 处理视觉特征时，THE System SHALL 依次应用 Hook 捕获、OSD 投影、CPC 评分、AFW 融合
4. WHEN 计算损失时，THE System SHALL 同时计算分类损失、正交损失和重构损失
5. WHEN 优化参数时，THE System SHALL 确保 SDR 模块参数（OSD 投影层、AFW 权重）可被优化器更新
6. WHEN 评估模型时，THE System SHALL 使用融合后的特征 f_final 进行分类预测

### 需求 7：配置与超参数管理

**用户故事：** 作为系统用户，我希望通过命令行参数控制 SDR 模块的启用状态和超参数，以便灵活实验。

#### 验收标准

1. WHEN 解析命令行参数时，THE System SHALL 支持 --use_sdr 标志启用 SDR 模块
2. WHEN 启用 SDR 时，THE System SHALL 支持 --lambda_orth 参数设置正交损失权重（默认值 0.01）
3. WHEN 启用 SDR 时，THE System SHALL 支持 --lambda_recon 参数设置重构损失权重（默认值 0.1）
4. WHEN 未启用 SDR 时，THE System SHALL 保持原始 CoOp-LoRA 训练流程不变
5. WHEN 保存模型时，THE System SHALL 同时保存 SDR 模块的参数状态

### 需求 8：内存与性能优化

**用户故事：** 作为系统开发者，我希望 SDR 实现在保持准确性的同时，不显著增加显存占用和计算时间。

#### 验收标准

1. WHEN 捕获中间特征时，THE System SHALL 仅在需要时存储特征，避免不必要的内存占用
2. WHEN 计算 ScoreMap 时，THE System SHALL 使用批量矩阵乘法优化计算效率
3. WHEN 应用 OSD 投影时，THE System SHALL 使用 in-place 操作减少内存分配
4. WHEN 训练时，THE System SHALL 确保显存占用增加不超过原始模型的 30%
5. WHEN 推理时，THE System SHALL 确保单张图像处理时间增加不超过原始模型的 20%
