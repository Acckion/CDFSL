# 需求文档：OSD Rank-8 Bottleneck 重构

## 引言

本需求文档描述了 SDR 框架中 OSD（正交空间解耦）模块的架构重构。当前 OSD 使用 768x768 的大矩阵投影，参数量约 59 万，在 5-shot 少样本场景下极易过拟合，且无法体现论文中"组件分解"的灵活性。本次重构将采用论文描述的 Rank-8 Bottleneck 结构，将参数量降至 1.2 万，同时保持正交解耦的核心功能。

## 术语表

- **OSD**: Orthogonal Space Disentanglement，正交空间解耦模块
- **Rank-8 Bottleneck**: 秩-8 瓶颈结构，通过降维-升维实现低秩分解
- **降维层 (down_proj)**: 将 768 维特征压缩至 8 个核心分量的卷积层
- **升维层 (up_proj)**: 将 8 个核心分量恢复至 768 维空间的卷积层
- **正交损失 (L_orth)**: 约束升维层权重矩阵正交性的损失函数
- **残差系数 (alpha)**: 控制解耦信息介入程度的可学习参数
- **过拟合**: 模型在训练集上表现良好但在测试集上泛化能力差的现象

## 需求

### 需求 1：Rank-8 Bottleneck 架构实现

**用户故事**：作为研究人员，我希望将 OSD 模块从 768x768 大矩阵改为 Rank-8 Bottleneck 结构，以便大幅降低参数量并防止过拟合。

#### 验收标准

1. WHEN 初始化 OSD 模块时，THE 系统 SHALL 创建降维层 nn.Conv2d(768, 8, kernel_size=1, bias=False)
2. WHEN 初始化 OSD 模块时，THE 系统 SHALL 创建非线性激活层 nn.GELU()
3. WHEN 初始化 OSD 模块时，THE 系统 SHALL 创建升维层 nn.Conv2d(8, 768, kernel_size=1, bias=False)
4. WHEN 前向传播时，THE 系统 SHALL 按照"降维 → GELU → 升维"的顺序处理特征
5. WHEN 计算总参数量时，THE 系统 SHALL 确保 OSD 模块参数量约为 1.2 万（768×8×2）

### 需求 2：正交损失转换

**用户故事**：作为研究人员，我希望将正交约束从大矩阵转移到升维层权重，以便确保提取的 8 个组件在数学上相互独立。

#### 验收标准

1. WHEN 计算正交损失时，THE 系统 SHALL 使用升维层权重矩阵 W ∈ R^(768×8)
2. WHEN 计算正交损失时，THE 系统 SHALL 计算 L_orth = ||W^T W - I||_F^2，其中 I 为 8×8 单位矩阵
3. WHEN 计算 W^T W 时，THE 系统 SHALL 得到 8×8 的 Gram 矩阵
4. WHEN 正交损失为零时，THE 系统 SHALL 确保 8 个提取的组件两两正交

### 需求 3：权重初始化策略

**用户故事**：作为研究人员，我希望使用合适的初始化方法，以便模型从良好的起点开始训练。

#### 验收标准

1. WHEN 初始化升维层时，THE 系统 SHALL 使用正交初始化 nn.init.orthogonal_()
2. WHEN 初始化降维层时，THE 系统 SHALL 使用 Kaiming 初始化 nn.init.kaiming_normal_()
3. WHEN 初始化残差系数 alpha 时，THE 系统 SHALL 设置初始值为 0.1
4. WHEN 训练开始时，THE 系统 SHALL 确保升维层权重接近正交状态

### 需求 4：残差连接机制

**用户故事**：作为研究人员，我希望通过可学习的残差系数控制解耦信息的介入程度，以便模型自适应地平衡原始特征和解耦特征。

#### 验收标准

1. WHEN 前向传播时，THE 系统 SHALL 计算输出为 output = input + alpha * bottleneck(input)
2. WHEN 初始化时，THE 系统 SHALL 将 alpha 设置为可学习参数
3. WHEN 训练过程中，THE 系统 SHALL 允许 alpha 通过梯度下降自动调整
4. FOR ALL 层，THE 系统 SHALL 使用独立的 alpha 参数

### 需求 5：学习率配置优化

**用户故事**：作为研究人员，我希望根据新的参数量调整学习率，以便充分利用低参数量带来的学习效率提升。

#### 验收标准

1. WHEN 配置优化器时，THE 系统 SHALL 支持为 OSD 模块设置独立学习率
2. WHEN 参数量降至 1.2 万时，THE 系统 SHALL 允许将 OSD 学习率提升至 2e-4 或更高
3. WHEN 学习率过高导致不稳定时，THE 系统 SHALL 支持动态调整学习率
4. WHEN 训练时，THE 系统 SHALL 确保 OSD 学习率高于其他模块的学习率

### 需求 6：与现有 SDR 框架的兼容性

**用户故事**：作为开发者，我希望新的 OSD 模块能够无缝集成到现有 SDR 框架中，以便不破坏其他模块的功能。

#### 验收标准

1. WHEN 替换 OSD 模块时，THE 系统 SHALL 保持输入输出接口不变（输入 [L, B, N, 768]，输出 [L, B, N, 768]）
2. WHEN 计算正交损失时，THE 系统 SHALL 保持 compute_orthogonal_loss() 方法签名不变
3. WHEN 与 CPC 和 AFW 模块交互时，THE 系统 SHALL 确保特征维度和格式兼容
4. WHEN 集成到 SDRModule 时，THE 系统 SHALL 不需要修改 SDRModule 的前向传播逻辑

### 需求 7：特征维度处理

**用户故事**：作为开发者，我希望正确处理特征的维度变换，以便 Bottleneck 结构能够正确应用于多层特征。

#### 验收标准

1. WHEN 输入特征形状为 [L, B, N, 768] 时，THE 系统 SHALL 正确处理批次和 token 维度
2. WHEN 应用卷积层时，THE 系统 SHALL 将特征重塑为 [L×B×N, 768, 1, 1] 格式
3. WHEN 卷积完成后，THE 系统 SHALL 将特征恢复为 [L, B, N, 768] 格式
4. FOR ALL 层，THE 系统 SHALL 独立应用 Bottleneck 变换

### 需求 8：数值稳定性保证

**用户故事**：作为研究人员，我希望模块在训练过程中保持数值稳定，以便避免梯度爆炸或消失。

#### 验收标准

1. WHEN 计算正交损失时，THE 系统 SHALL 使用稳定的矩阵乘法实现
2. WHEN 残差系数 alpha 过大时，THE 系统 SHALL 通过梯度裁剪防止不稳定
3. WHEN 特征范数异常时，THE 系统 SHALL 记录警告信息
4. IF 检测到 NaN 或 Inf 值，THEN THE 系统 SHALL 抛出异常并终止训练

### 需求 9：诊断和可视化支持

**用户故事**：作为研究人员，我希望能够监控 Bottleneck 结构的行为，以便理解模型的学习过程。

#### 验收标准

1. WHEN 训练时，THE 系统 SHALL 记录每层的 alpha 值
2. WHEN 训练时，THE 系统 SHALL 记录正交损失的变化
3. WHEN 训练时，THE 系统 SHALL 记录 8 个组件的激活统计信息
4. WHEN 需要分析时，THE 系统 SHALL 支持导出升维层权重的正交性矩阵 W^T W

### 需求 10：向后兼容性

**用户故事**：作为用户，我希望能够加载旧版本的检查点并转换为新架构，以便不丢失已有的训练成果。

#### 验收标准

1. WHEN 加载旧版 OSD 检查点时，THE 系统 SHALL 检测架构不匹配
2. WHEN 检测到架构不匹配时，THE 系统 SHALL 提供清晰的错误信息
3. WHEN 用户选择重新训练时，THE 系统 SHALL 使用新架构初始化 OSD 模块
4. WHEN 保存检查点时，THE 系统 SHALL 包含架构版本信息
