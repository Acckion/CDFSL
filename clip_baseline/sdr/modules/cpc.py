"""
CPC (Cross-modal Prototype Comparison) 跨模式原型比较模块

该模块利用 CLIP 文本原型作为语义过滤器，识别并提纯视觉特征中的语义相关内容。
通过计算视觉特征的空间 token 与文本原型之间的余弦相似度，生成像素级的语义评分图。

主要类:
    CPCModule: 跨模式原型比较模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
import math


class CPCModule(nn.Module):
    """
    跨模式原型比较模块
    
    利用文本原型计算像素级语义相似度评分，识别视觉特征中的语义相关内容。
    
    属性:
        num_layers: 层数（通常为 12）
        hidden_dim: 特征维度（CLIP ViT-B/16 为 768）
        epsilon: 数值稳定性参数，避免除零
    """
    
    def __init__(self, num_layers: int, hidden_dim: int, epsilon: float = 1e-8, temperature: float = 0.05, margin: float = 0.15):
        """
        初始化 CPC 模块
        
        参数:
            num_layers: 层数
            hidden_dim: 特征维度（CLIP ViT-B/16 为 512）
            epsilon: 数值稳定性参数，默认 1e-8
            temperature: 温度参数，用于锐化 ScoreMap，默认 0.05（越小越锐利）
            margin: 相似度阈值，低于此值的区域被抑制，默认 0.15
        """
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.epsilon = epsilon
        self.temperature = temperature
        self.margin = margin
        
    def forward(
        self, 
        visual_features: torch.Tensor,  # [L, B, N, C]
        text_prototype: torch.Tensor,   # [num_class, C]
        labels: torch.Tensor            # [B]
    ) -> torch.Tensor:
        """
        计算每一层的 ScoreMap
        
        对于每个样本，使用其对应类别的文本原型与视觉特征的空间 token 计算余弦相似度，
        生成像素级的语义评分图。
        
        参数:
            visual_features: [L, B, N, C] 各层视觉特征
                L: 层数
                B: 批次大小
                N: token 数量（包括 CLS token）
                C: 特征维度
            text_prototype: [num_class, C] 文本原型特征
            labels: [B] 批次标签，用于选择对应类别的文本原型
                
        返回:
            score_maps: [L, B, H, W] 像素级评分图
        """
        L, B, N, C = visual_features.shape
        
        # 验证输入维度
        assert L == self.num_layers, \
            f"特征层数 {L} 与模块配置的层数 {self.num_layers} 不匹配"
        assert C == self.hidden_dim, \
            f"特征维度 {C} 与模块配置的维度 {self.hidden_dim} 不匹配"
        assert labels.shape[0] == B, \
            f"标签批次大小 {labels.shape[0]} 与特征批次大小 {B} 不匹配"
        
        # 分离 Spatial Tokens（排除 CLS token）
        # CLS token 是第一个 token（索引 0），spatial tokens 从索引 1 开始
        spatial_features = visual_features[:, :, 1:, :]  # [L, B, N-1, C]
        
        # 计算 H 和 W（假设图像是正方形）
        # N-1 = H * W，其中 N-1 是 spatial token 的数量
        num_spatial_tokens = N - 1
        H = W = int(math.sqrt(num_spatial_tokens))
        
        # 验证 spatial token 数量是完全平方数
        assert H * W == num_spatial_tokens, \
            f"Spatial token 数量 {num_spatial_tokens} 不是完全平方数，无法 reshape 为正方形"
        
        # 为每一层计算 ScoreMap
        score_maps = []
        for l in range(L):
            # 获取第 l 层的空间特征 [B, N-1, C]
            layer_spatial_feat = spatial_features[l]  # [B, HW, C]
            
            # 为每个样本计算与其对应类别文本原型的相似度
            layer_scores = []
            for b in range(B):
                # 获取样本 b 的空间特征 [HW, C]
                sample_feat = layer_spatial_feat[b]  # [HW, C]
                
                # 获取样本 b 对应类别的文本原型 [C]
                label_idx = labels[b].item()
                text_proto = text_prototype[label_idx]  # [C]
                
                # 计算余弦相似度 [HW]
                similarity = self._compute_cosine_similarity(sample_feat, text_proto)
                
                layer_scores.append(similarity)
            
            # Stack 成 [B, HW]
            layer_scores = torch.stack(layer_scores, dim=0)  # [B, HW]
            
            # Reshape 为 [B, H, W]
            layer_score_map = layer_scores.view(B, H, W)
            
            score_maps.append(layer_score_map)
        
        # Stack 成 [L, B, H, W]
        score_maps = torch.stack(score_maps, dim=0)
        
        return score_maps
        
    def _compute_cosine_similarity(
        self,
        visual_tokens: torch.Tensor,  # [HW, C]
        text_proto: torch.Tensor      # [C]
    ) -> torch.Tensor:
        """
        计算视觉 token 与文本原型之间的余弦相似度，并进行锐化处理
        
        核心改进：引入 margin 和 temperature 来强制 ScoreMap 产生判别性
        公式：score = sigmoid((similarity - margin) / temperature)
        
        参数:
            visual_tokens: [HW, C] 视觉空间 token
            text_proto: [C] 文本原型向量
                
        返回:
            score: [HW] 锐化后的语义评分，范围 [0, 1]
        """
        # 步骤 1: 严格归一化（确保余弦相似度的准确性）
        visual_tokens_norm = F.normalize(visual_tokens, p=2, dim=-1)  # [HW, C]
        text_proto_norm = F.normalize(text_proto, p=2, dim=-1)  # [C]
        
        # 步骤 2: 计算余弦相似度
        # 归一化后的点积就是余弦相似度，范围 [-1, 1]
        similarity = torch.matmul(visual_tokens_norm, text_proto_norm)  # [HW]
        
        # 步骤 3: 锐化处理（关键改进）
        # 只有相似度 > margin 的区域才会被"点亮"
        # temperature 控制锐化程度：越小越锐利
        # 公式：score = sigmoid((sim - margin) / temperature)
        score = torch.sigmoid((similarity - self.margin) / self.temperature)
        
        # 预期效果：
        # - 相似度 < margin 的背景区域 -> score 接近 0
        # - 相似度 > margin 的病灶区域 -> score 接近 1
        # - score_mean 应该在 0.05-0.15 之间（而不是 0.5）
        
        return score
