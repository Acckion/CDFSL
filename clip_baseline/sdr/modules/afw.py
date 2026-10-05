"""
AFW (Adaptive Fusion Weight) 自适应融合权重模块

该模块动态决定各层对最终诊断的贡献，自动识别哪些层在目标域最能表达关键信息。
通过可学习的权重参数 α 和 Softmax 归一化，实现各层特征的自适应加权融合。

主要类:
    AFWModule: 自适应融合权重模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class AFWModule(nn.Module):
    """
    自适应融合权重模块
    
    学习各层的融合权重，动态重组特征。通过 Softmax 归一化的可学习参数 α，
    对各层特征进行加权融合，并结合 ScoreMap 进行语义引导的特征提纯。
    
    属性:
        num_layers: 层数（通常为 12）
        alpha: 可学习的层权重参数 [L]
    """
    
    def __init__(self, num_layers: int, temperature: float = 0.1):
        """
        初始化 AFW 模块
        
        参数:
            num_layers: 层数
            temperature: Softmax 温度系数，用于强化层选择（默认 0.1）
                        🔧 从 0.07 回调到 0.1，避免过度集中导致过拟合
                        目标：Max/Min Ratio 保持在 10-50 之间
        """
        super().__init__()
        self.num_layers = num_layers
        self.temperature = temperature
        
        # 可学习的层权重参数 α ∈ R^L
        # 初始化为零，表示初始时各层权重相等（经过 Softmax 后）
        self.alpha = nn.Parameter(torch.zeros(num_layers))
        
    def forward(
        self,
        features: torch.Tensor,      # [L, B, N, C]
        score_maps: torch.Tensor     # [L, B, H, W]
    ) -> torch.Tensor:
        """
        自适应融合各层特征
        
        流程：
        1. 对 alpha 进行 Softmax 归一化得到权重 w
        2. 对每一层：
           a. 使用 ScoreMap 对空间特征进行加权
           b. 进行全局平均池化得到 [B, C] 的特征向量
        3. 使用权重 w 对各层池化特征进行加权求和
        
        参数:
            features: [L, B, N, C] 各层特征
                L: 层数
                B: 批次大小
                N: token 数量（包括 CLS token）
                C: 特征维度
            score_maps: [L, B, H, W] 像素级评分图
                
        返回:
            fused_feature: [B, C] 融合后的特征向量
        """
        L, B, N, C = features.shape
        
        # 验证输入维度
        assert L == self.num_layers, \
            f"特征层数 {L} 与模块配置的层数 {self.num_layers} 不匹配"
        assert score_maps.shape[0] == L, \
            f"ScoreMap 层数 {score_maps.shape[0]} 与特征层数 {L} 不匹配"
        assert score_maps.shape[1] == B, \
            f"ScoreMap 批次大小 {score_maps.shape[1]} 与特征批次大小 {B} 不匹配"
        
        # 步骤 1: 通过 Softmax 归一化 α 得到权重 w = Softmax(α / τ)
        # w ∈ R^L，满足 Σw_l = 1 且 w_l >= 0
        # 关键改进：引入温度系数 τ 来强化层选择
        # τ 越小，权重分布越"尖锐"，强制模型选择少数关键层
        weights = F.softmax(self.alpha / self.temperature, dim=0)  # [L]
        
        # 存储权重用于日志记录（仅在推理时）
        if not self.training:
            self._last_weights = weights.detach().cpu()
        
        # 步骤 2: 对每一层应用 ScoreMap 并池化
        pooled_features = []
        for l in range(L):
            # 获取第 l 层的特征 [B, N, C]
            layer_feat = features[l]  # [B, N, C]
            
            # 获取第 l 层的 ScoreMap [B, H, W]
            layer_score_map = score_maps[l]  # [B, H, W]
            
            # 应用 ScoreMap 并进行归一化加权池化
            # 返回 [B, C] 的池化特征
            pooled_feat = self._apply_score_map(layer_feat, layer_score_map)
            
            pooled_features.append(pooled_feat)
        
        # Stack 成 [L, B, C]
        pooled_features = torch.stack(pooled_features, dim=0)  # [L, B, C]
        
        # 步骤 3: 加权融合
        # f_final = Σ(l=1 to L) w_l · pooled_l
        # weights: [L] -> [L, 1, 1]
        # pooled_features: [L, B, C]
        # 结果: [B, C]
        weights_expanded = weights.view(L, 1, 1)  # [L, 1, 1]
        weighted_pooled = pooled_features * weights_expanded  # [L, B, C]
        fused_feature = torch.sum(weighted_pooled, dim=0)  # [B, C]
        
        return fused_feature
        
    def _apply_score_map(
        self,
        feature: torch.Tensor,   # [B, N, C]
        score_map: torch.Tensor  # [B, H, W]
    ) -> torch.Tensor:
        """
        将 ScoreMap 应用到特征上，并进行归一化加权池化
        
        关键改进：使用归一化因子，防止背景多的图特征变弱
        
        流程：
        1. 分离 CLS token 和 Spatial tokens
        2. 将 ScoreMap [B, H, W] flatten 为 [B, HW, 1]
        3. 与 Spatial tokens [B, HW, C] 进行逐元素乘法
        4. 归一化加权求和（而不是简单平均）
        
        参数:
            feature: [B, N, C] 特征张量（包括 CLS token）
            score_map: [B, H, W] 像素级评分图
                
        返回:
            pooled_feature: [B, C] 归一化加权池化后的特征
        """
        B, N, C = feature.shape
        _, H, W = score_map.shape
        
        # 验证维度一致性
        # N = 1 (CLS token) + H * W (spatial tokens)
        assert N == 1 + H * W, \
            f"特征 token 数量 {N} 与 ScoreMap 尺寸 (1 + {H}*{W} = {1 + H*W}) 不匹配"
        
        # 分离 Spatial Tokens（排除 CLS token）
        # CLS token 是第一个 token（索引 0），spatial tokens 从索引 1 开始
        spatial_features = feature[:, 1:, :]  # [B, HW, C]
        
        # 将 ScoreMap flatten 为 [B, HW]
        score_map_flat = score_map.view(B, H * W)  # [B, HW]
        
        # 扩展维度以便与特征相乘 [B, HW] -> [B, HW, 1]
        score_map_expanded = score_map_flat.unsqueeze(-1)  # [B, HW, 1]
        
        # 逐元素乘法：F^l_osd ⊙ ScoreMap^l
        # [B, HW, C] ⊙ [B, HW, 1] -> [B, HW, C]
        weighted_spatial_features = spatial_features * score_map_expanded
        
        # 关键改进：归一化加权求和
        # 防止背景多的图（score_map 大部分为 0）导致特征变弱
        # pooled = sum(weighted_feat) / (sum(score_map) + epsilon)
        score_sum = score_map_flat.sum(dim=1, keepdim=True) + 1e-6  # [B, 1]
        pooled_feature = weighted_spatial_features.sum(dim=1) / score_sum  # [B, C]
        
        return pooled_feature
