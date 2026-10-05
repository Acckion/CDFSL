# 设计文档：SDR 视觉端分层解耦重构

## 概述

本设计文档描述了基于 SDR (Self-Disentanglement and Re-Composition) 论文实现 CLIP 视觉端分层解耦重构的技术方案。SDR 框架旨在解决传统 Vision Transformer 在跨域任务中的特征纠缠问题，通过分层解耦和语义引导重组，实现风格与语义的有效分离。

### 核心问题

传统 ViT 的输出是各层残差的累加：f = Σ(l=0 to L) ΔZ^l。在跨域任务（如从自然图像到医学图像）中，这种累加导致：
- 底层特征（纹理、颜色、噪声）与高层特征（语义、形状）混合
- 域偏移（domain shift）影响所有层的累积效果
- 无法区分哪些层对目标任务真正有用

### 解决方案

SDR 通过三个核心模块解决上述问题：

1. **OSD (Orthogonal Space Disentanglement)**: 通过正交约束强制不同层学习不同的视觉模式
2. **CPC (Cross-modal Prototype Comparison)**: 利用 CLIP 文本原型作为语义锚点，识别语义相关内容
3. **AFW (Adaptive Fusion Weight)**: 动态学习各层对最终预测的贡献权重

## 架构

### 整体流程

```mermaid
graph TD
    A[输入图像] --> B[ViT Patch Embedding]
    B --> C[ViT Transformer Blocks]
    C --> D[Hook: 捕获各层增量特征]
    D --> E[OSD: 正交空间投影]
    E --> F[CPC: 文本引导评分]
    F --> G[AFW: 自适应融合]
    G --> H[最终分类特征]
    
    I[文本输入] --> J[Text Encoder]
    J --> K[文本原型 P_text]
    K --> F
    
    style D fill:#e1f5ff
    style E fill:#fff4e1
    style F fill:#ffe1f5
    style G fill:#e1ffe1
```

### 模块依赖关系

```
CustomCLIP
├── PromptLearner (现有)
├── TextEncoder (现有)
├── VisionTransformer (修改)
│   ├── FeatureHook (新增)
│   └── Transformer Blocks (修改)
└── SDRModule (新增)
    ├── OSDModule
    ├── CPCModule
    └── AFWModule
```

## 组件与接口

### 1. FeatureHook 模块

**职责**: 在 ViT 前向传播过程中捕获每一层的增量特征

**接口**:
```python
class FeatureHook:
    def __init__(self, num_layers: int):
        """
        参数:
            num_layers: ViT 的层数（通常为 12）
        """
        self.features = []  # 存储各层特征
        
    def register_hooks(self, transformer: Transformer):
        """
        在 Transformer 的每个 ResidualAttentionBlock 上注册 hook
        """
        pass
        
    def get_features(self) -> torch.Tensor:
        """
        返回:
            形状 [L, B, N, C] 的特征张量
            L: 层数, B: 批次大小, N: token数量, C: 通道数
        """
        pass
        
    def clear(self):
        """清空已存储的特征"""
        pass
```

**实现细节**:
- 使用 PyTorch 的 `register_forward_hook` 机制
- 在每个 ResidualAttentionBlock 的 forward 方法前后记录特征
- 计算增量: ΔZ^l = output - input
- 使用列表暂存，最后 stack 成张量

### 2. OSDModule (正交空间解耦)

**职责**: 为每一层学习正交投影矩阵，解决层间信息冗余

**接口**:
```python
class OSDModule(nn.Module):
    def __init__(self, num_layers: int, hidden_dim: int):
        """
        参数:
            num_layers: 层数
            hidden_dim: 特征维度（CLIP ViT-B/16 为 768）
        """
        super().__init__()
        # 为每一层创建独立的投影矩阵
        self.projections = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim, bias=False)
            for _ in range(num_layers)
        ])
        
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        参数:
            features: [L, B, N, C] 各层特征
        返回:
            projected_features: [L, B, N, C] 投影后的特征
        """
        pass
        
    def compute_orthogonal_loss(self) -> torch.Tensor:
        """
        计算正交损失: L_orth = Σ ||(W^l)^T W^l - I||_F^2
        返回:
            标量损失值
        """
        pass
```

**数学原理**:
- 正交约束: (W^l)^T W^l ≈ I
- Frobenius 范数: ||A||_F = sqrt(Σ a_ij^2)
- 目标: 强制不同层的投影矩阵学习正交的特征空间

### 3. CPCModule (跨模式原型比较)

**职责**: 利用文本原型计算像素级语义相似度评分

**接口**:
```python
class CPCModule(nn.Module):
    def __init__(self, num_layers: int, hidden_dim: int):
        """
        参数:
            num_layers: 层数
            hidden_dim: 特征维度
        """
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        
    def forward(
        self, 
        visual_features: torch.Tensor,  # [L, B, N, C]
        text_prototype: torch.Tensor,   # [num_class, C]
        labels: torch.Tensor            # [B]
    ) -> torch.Tensor:
        """
        计算每一层的 ScoreMap
        
        返回:
            score_maps: [L, B, H, W] 像素级评分图
        """
        pass
        
    def _compute_cosine_similarity(
        self,
        visual_tokens: torch.Tensor,  # [B, HW, C]
        text_proto: torch.Tensor      # [C]
    ) -> torch.Tensor:
        """
        计算余弦相似度
        返回: [B, HW] 相似度分数
        """
        pass
```

**实现细节**:
- 分离 CLS token 和 Spatial tokens: `spatial_tokens = features[:, :, 1:, :]`
- 对于每个样本，使用其对应类别的文本原型
- 余弦相似度: `sim = (v · t) / (||v|| ||t||)`
- 将 [B, HW] 的相似度 reshape 为 [B, H, W]

### 4. AFWModule (自适应融合权重)

**职责**: 学习各层的融合权重，动态重组特征

**接口**:
```python
class AFWModule(nn.Module):
    def __init__(self, num_layers: int):
        """
        参数:
            num_layers: 层数
        """
        super().__init__()
        # 可学习的层权重参数
        self.alpha = nn.Parameter(torch.zeros(num_layers))
        
    def forward(
        self,
        features: torch.Tensor,      # [L, B, N, C]
        score_maps: torch.Tensor     # [L, B, H, W]
    ) -> torch.Tensor:
        """
        自适应融合各层特征
        
        返回:
            fused_feature: [B, C] 融合后的特征向量
        """
        pass
        
    def _apply_score_map(
        self,
        feature: torch.Tensor,   # [B, N, C]
        score_map: torch.Tensor  # [B, H, W]
    ) -> torch.Tensor:
        """
        将 ScoreMap 应用到特征上
        返回: [B, HW, C] 加权后的空间特征
        """
        pass
```

**实现细节**:
- 权重归一化: `w = Softmax(alpha)`
- 特征加权: 将 [B, H, W] 的 score_map flatten 为 [B, HW, 1]，与 spatial tokens 逐元素相乘
- 全局池化: 对空间维度求平均 `pooled = mean(weighted_features, dim=1)`
- 加权求和: `f_final = Σ w_l * pooled_l`

### 5. SDRModule (集成模块)

**职责**: 整合 OSD、CPC、AFW 三个子模块

**接口**:
```python
class SDRModule(nn.Module):
    def __init__(
        self,
        num_layers: int = 12,
        hidden_dim: int = 768,
        lambda_orth: float = 0.01,
        lambda_recon: float = 0.1
    ):
        """
        参数:
            num_layers: ViT 层数
            hidden_dim: 特征维度
            lambda_orth: 正交损失权重
            lambda_recon: 重构损失权重
        """
        super().__init__()
        self.osd = OSDModule(num_layers, hidden_dim)
        self.cpc = CPCModule(num_layers, hidden_dim)
        self.afw = AFWModule(num_layers)
        self.lambda_orth = lambda_orth
        self.lambda_recon = lambda_recon
        
    def forward(
        self,
        layer_features: torch.Tensor,    # [L, B, N, C]
        text_prototype: torch.Tensor,    # [num_class, C]
        labels: torch.Tensor,            # [B]
        original_feature: torch.Tensor   # [B, C] 原始 CLIP 输出
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        完整的 SDR 前向传播
        
        返回:
            fused_feature: [B, C] 最终特征
            losses: 包含各项损失的字典
        """
        pass
```

## 数据模型

### 特征张量形状约定

| 名称 | 形状 | 说明 |
|------|------|------|
| `layer_features` | [L, B, N, C] | L 层特征，B 批次，N tokens，C 维度 |
| `text_prototype` | [num_class, C] | 文本原型特征 |
| `score_maps` | [L, B, H, W] | 像素级评分图 |
| `fused_feature` | [B, C] | 最终融合特征 |
| `labels` | [B] | 批次标签 |

### 配置参数

```python
@dataclass
class SDRConfig:
    use_sdr: bool = False           # 是否启用 SDR
    num_layers: int = 12            # ViT 层数
    hidden_dim: int = 768           # 特征维度
    lambda_orth: float = 0.01       # 正交损失权重
    lambda_recon: float = 0.1       # 重构损失权重
    patch_size: int = 16            # Patch 大小
    image_size: int = 224           # 图像大小
```

### 损失字典结构

```python
losses = {
    'loss_cls': torch.Tensor,      # 分类损失
    'loss_orth': torch.Tensor,     # 正交损失
    'loss_recon': torch.Tensor,    # 重构损失
    'loss_total': torch.Tensor     # 总损失
}
```

## 正确性属性

*属性（Property）是关于系统行为的形式化陈述，应该在所有有效执行中保持为真。属性是人类可读规范与机器可验证正确性保证之间的桥梁。*


### 属性 1：特征捕获完整性

*对于任意* 输入图像批次和 ViT 模型，当执行前向传播时，捕获的层特征数量应该等于 ViT 的层数，且每层特征的形状应该为 [B, N, C]。

**验证：需求 1.1, 1.2, 1.3**

### 属性 2：Hook 透明性

*对于任意* 输入图像，启用特征捕获 Hook 前后，ViT 的最终输出（CLS token 特征）应该保持一致（数值误差小于 1e-5）。

**验证：需求 1.4**

### 属性 3：OSD 投影形状不变性

*对于任意* 层特征张量 [L, B, N, C]，经过 OSD 投影后，输出形状应该保持为 [L, B, N, C]。

**验证：需求 2.1, 2.2**

### 属性 4：正交损失数学正确性

*对于任意* OSD 模块状态，计算的正交损失应该等于 Σ(l=1 to L) ||(W^l)^T W^l - I||_F^2，其中 W^l 是第 l 层的投影矩阵权重。

**验证：需求 2.3, 5.3**

### 属性 5：余弦相似度范围约束

*对于任意* 视觉特征和文本原型，CPC 模块计算的余弦相似度值应该在 [-1, 1] 范围内。

**验证：需求 3.3**

### 属性 6：ScoreMap 形状一致性

*对于任意* 输入图像批次 [B, 3, H_img, W_img] 和 L 层特征，生成的 ScoreMap 形状应该为 [L, B, H_patch, W_patch]，其中 H_patch = W_patch = sqrt((H_img / patch_size) * (W_img / patch_size))。

**验证：需求 3.4**

### 属性 7：Softmax 权重归一化

*对于任意* AFW 模块的 alpha 参数，经过 Softmax 归一化后的权重 w 应该满足：(1) 所有元素非负，(2) 所有元素之和等于 1.0（误差小于 1e-6）。

**验证：需求 4.2**

### 属性 8：特征融合形状正确性

*对于任意* L 层特征 [L, B, N, C] 和对应的 ScoreMap [L, B, H, W]，经过 AFW 融合后的输出形状应该为 [B, C]。

**验证：需求 4.3, 4.5**

### 属性 9：损失计算完整性

*对于任意* 模型状态和输入批次，SDR 模块返回的损失字典应该包含四个键：'loss_cls'、'loss_orth'、'loss_recon'、'loss_total'，且 loss_total = loss_cls + λ_orth * loss_orth + λ_recon * loss_recon（误差小于 1e-5）。

**验证：需求 5.1, 5.4, 6.4**

### 属性 10：梯度反向传播有效性

*对于任意* 训练批次，当对 loss_total 执行 backward() 后，OSD 投影层参数和 AFW 的 alpha 参数的 .grad 属性应该非空（不为 None）。

**验证：需求 2.5, 5.6, 6.5**

### 属性 11：条件执行一致性

*对于任意* 输入批次，当 use_sdr=False 时，模型的前向传播输出应该与原始 CustomCLIP 模型完全一致。

**验证：需求 7.4**

## 错误处理

### 输入验证

1. **图像尺寸检查**
   - 验证输入图像尺寸为 224x224
   - 不符合时抛出 `ValueError: Expected image size 224x224, got {H}x{W}`

2. **批次大小检查**
   - 验证批次大小与标签数量一致
   - 不一致时抛出 `ValueError: Batch size mismatch: images={B}, labels={L}`

3. **特征维度检查**
   - 验证捕获的特征维度与配置一致
   - 不一致时抛出 `RuntimeError: Feature dimension mismatch`

### 数值稳定性

1. **余弦相似度计算**
   - 在分母中添加 epsilon (1e-8) 避免除零
   - 使用 `torch.clamp` 限制输出范围在 [-1, 1]

2. **Softmax 计算**
   - 使用 `torch.nn.functional.softmax` 的数值稳定实现
   - 避免手动实现导致的上溢/下溢

3. **矩阵乘法**
   - 使用 FP16 混合精度训练时，关键计算（如正交损失）使用 FP32
   - 避免梯度消失或爆炸

### 显存管理

1. **特征缓存清理**
   - 在每个 forward 结束后调用 `feature_hook.clear()`
   - 避免跨 batch 的特征累积

2. **梯度检查点**
   - 对于大批次，考虑使用 `torch.utils.checkpoint` 减少显存占用
   - 在 OSD 投影层应用梯度检查点

## 测试策略

### 双重测试方法

本项目采用**单元测试**和**属性测试**相结合的策略：

- **单元测试**：验证特定示例、边缘情况和错误条件
- **属性测试**：验证跨所有输入的通用属性

两者互补，共同确保全面覆盖：单元测试捕获具体错误，属性测试验证通用正确性。

### 单元测试

**测试范围**：
- 模块初始化：验证各模块的参数形状和初始值
- 特定示例：使用固定输入验证输出正确性
- 边缘情况：空批次、单样本、极端值
- 错误条件：无效输入、维度不匹配

**示例测试用例**：
```python
def test_osd_initialization():
    """测试 OSD 模块初始化"""
    osd = OSDModule(num_layers=12, hidden_dim=768)
    assert len(osd.projections) == 12
    assert osd.projections[0].weight.shape == (768, 768)

def test_feature_hook_empty_batch():
    """测试空批次的边缘情况"""
    hook = FeatureHook(num_layers=12)
    # 验证空批次不会导致崩溃
```

### 属性测试

**测试库**：使用 PyTorch 生态的 Hypothesis 库进行属性测试

**配置**：
- 每个属性测试运行最少 100 次迭代
- 使用随机种子确保可重现性
- 标签格式：`# Feature: sdr-clip-visual-decoupling, Property {N}: {property_text}`

**测试用例示例**：
```python
from hypothesis import given, strategies as st
import hypothesis.extra.numpy as npst

@given(
    batch_size=st.integers(min_value=1, max_value=32),
    num_layers=st.integers(min_value=1, max_value=12)
)
def test_property_1_feature_capture_completeness(batch_size, num_layers):
    """
    Feature: sdr-clip-visual-decoupling, Property 1: 特征捕获完整性
    对于任意输入图像批次，捕获的层特征数量应该等于 ViT 的层数
    """
    # 生成随机输入
    images = torch.randn(batch_size, 3, 224, 224)
    
    # 执行前向传播
    hook = FeatureHook(num_layers=num_layers)
    # ... 执行模型
    features = hook.get_features()
    
    # 验证属性
    assert features.shape[0] == num_layers
    assert features.shape[1] == batch_size

@given(
    num_layers=st.integers(min_value=1, max_value=12),
    hidden_dim=st.integers(min_value=64, max_value=1024)
)
def test_property_7_softmax_normalization(num_layers, hidden_dim):
    """
    Feature: sdr-clip-visual-decoupling, Property 7: Softmax 权重归一化
    对于任意 alpha 参数，Softmax 后的权重应该非负且和为 1
    """
    afw = AFWModule(num_layers=num_layers)
    weights = F.softmax(afw.alpha, dim=0)
    
    # 验证非负
    assert torch.all(weights >= 0)
    
    # 验证和为 1
    assert torch.abs(weights.sum() - 1.0) < 1e-6
```

### 集成测试

**端到端测试**：
- 完整的训练循环：从数据加载到模型保存
- 跨域迁移测试：在 ISIC 数据集上验证 SDR 效果
- 性能基准测试：对比启用/禁用 SDR 的准确率和速度

**测试数据**：
- 使用 ISIC2018 数据集的 5-way 5-shot 任务
- 固定随机种子确保可重现性
- 记录准确率、损失曲线、显存占用

### 测试覆盖率目标

- 代码行覆盖率：> 85%
- 分支覆盖率：> 80%
- 属性测试覆盖所有 11 个正确性属性
- 单元测试覆盖所有公共接口和边缘情况
