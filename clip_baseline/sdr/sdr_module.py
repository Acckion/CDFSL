"""
SDR (Self-Disentanglement and Re-Composition) 集成模块

该模块整合 OSD、CPC、AFW 三个子模块，实现完整的 SDR 流程：
1. OSD: 正交空间解耦，强制不同层学习不同的视觉模式
2. CPC: 跨模式原型比较，利用文本原型识别语义相关内容
3. AFW: 自适应融合权重，动态重组各层特征

主要类:
    SDRModule: SDR 集成模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict

from .modules.osd import OSDModule
from .modules.cpc import CPCModule
from .modules.afw import AFWModule


class SDRModule(nn.Module):
    """
    SDR 集成模块
    
    整合 OSD、CPC、AFW 三个子模块，实现完整的 SDR 前向传播流程和损失计算。
    
    属性:
        num_layers: ViT 层数（通常为 12）
        hidden_dim: 特征维度（CLIP ViT-B/16 为 768）
        lambda_orth: 正交损失权重
        lambda_recon: 重构损失权重
        osd: OSD 正交空间解耦模块
        cpc: CPC 跨模式原型比较模块
        afw: AFW 自适应融合权重模块
    """
    
    def __init__(
        self,
        num_layers: int = 12,
        hidden_dim: int = 768,
        lambda_orth: float = 0.0001,   # 🔧 正交损失权重上限降至 1e-4（避免淹没分类损失）
        lambda_recon: float = 5.0,     # 重构损失权重
        text_dim: int = 512,
        use_text_proj: bool = False,
        clip_visual_proj: torch.Tensor = None
    ):
        """
        初始化 SDR 模块
        
        参数:
            num_layers: ViT 层数，默认 12
            hidden_dim: 视觉特征维度，默认 768（CLIP ViT-B/16）
            lambda_orth: 正交损失权重上限，默认 0.0001（会通过 Orth-Warmup 动态调整）
            lambda_recon: 重构损失权重，默认 5.0（强化约束）
            text_dim: 文本特征维度，默认 512
            use_text_proj: 是否使用文本投影，默认 False
            clip_visual_proj: CLIP 预训练的视觉投影矩阵 [768, 512]
        """
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.text_dim = text_dim
        self.lambda_orth_base = lambda_orth  # 🔧 保存基础权重（1e-4），用于 Orth-Warmup
        self.lambda_orth = lambda_orth * 0.1  # 🔧 初始权重降低到 10%（1e-5）
        self.lambda_recon = lambda_recon
        self.use_text_proj = use_text_proj
        self.current_epoch = 0  # 🔧 用于跟踪当前 epoch，实现 Orth-Warmup
        
        # 🔧 核心修复 1: 使用 CLIP 预训练投影矩阵初始化（静默模式）
        # 目的：保护预训练权重，让 SDR 只做微调而非重新学习
        self.visual_to_text = nn.Linear(hidden_dim, text_dim, bias=False)
        if clip_visual_proj is not None:
            # 使用 CLIP 的投影矩阵初始化（转置后）
            self.visual_to_text.weight.data = clip_visual_proj.t().clone()
        else:
            # 如果没有提供，使用正交初始化
            nn.init.orthogonal_(self.visual_to_text.weight)
        
        # 初始化三个子模块
        self.osd = OSDModule(num_layers, hidden_dim)  # 768 维
        self.cpc = CPCModule(num_layers, text_dim)     # 512 维
        self.afw = AFWModule(num_layers, temperature=0.1)  # 🔧 温度从 0.07 调回 0.1
        
    def update_orth_weight(self, epoch: int, total_epochs: int = 100):
        """
        🔧 核心修复 11: Orth-Warmup 策略
        
        动态调整正交损失权重，让模型在初期更敢于"打破"正交性去匹配分类语义，
        后期再利用强正交约束将其拉回解耦后的正交子空间。
        
        策略（调整后的量级）：
        - Epoch 0-20: lambda_orth = 0.1 * base = 1e-5（允许形变）
        - Epoch 20-60: 线性增长到 1.0 * base = 1e-4（逐步约束）
        - Epoch 60+: 保持 1.0 * base = 1e-4（强正交约束）
        
        理由：我们要的是正交的"趋势"，而不是让正交损失完全淹没分类损失
        
        参数:
            epoch: 当前 epoch
            total_epochs: 总 epoch 数
        """
        self.current_epoch = epoch
        
        if epoch < 20:
            # 前 20 个 epoch：保持低权重（1e-5），允许形变
            self.lambda_orth = self.lambda_orth_base * 0.1
        elif epoch < 60:
            # Epoch 20-60：线性增长到 1e-4
            progress = (epoch - 20) / 40.0  # 0 -> 1
            self.lambda_orth = self.lambda_orth_base * (0.1 + 0.9 * progress)
        else:
            # Epoch 60+：保持完整权重（1e-4）
            self.lambda_orth = self.lambda_orth_base
    
    def forward(
        self,
        layer_features: torch.Tensor,    # [L, B, N, C]
        text_prototype: torch.Tensor,    # [num_class, C]
        labels: torch.Tensor,            # [B]
        original_feature: torch.Tensor   # [B, C] 原始 CLIP 输出
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        完整的 SDR 前向传播
        
        流程：
        1. OSD: 对各层特征进行正交空间投影
        2. 投影到 512 维空间
        3. CPC: 利用文本原型计算像素级语义评分图
        4. AFW: 使用评分图加权融合各层特征
        5. 计算损失：正交损失、重构损失（在 512 维空间）
        
        参数:
            layer_features: [L, B, N, C] 各层特征
                L: 层数
                B: 批次大小
                N: token 数量（包括 CLS token）
                C: 特征维度
            text_prototype: [num_class, C] 文本原型特征
            labels: [B] 批次标签
            original_feature: [B, C] 原始 CLIP 输出（用于计算重构损失）
                
        返回:
            fused_feature: [B, C] 最终融合特征
            losses: 包含各项损失的字典
                - 'loss_orth': 正交损失
                - 'loss_recon': 重构损失
                - 'loss_sdr': 总损失
        """
        # 输入验证
        L, B, N, C = layer_features.shape
        assert L == self.num_layers, \
            f"特征层数 {L} 与模块配置的层数 {self.num_layers} 不匹配"
        assert C == self.hidden_dim, \
            f"特征维度 {C} 与模块配置的维度 {self.hidden_dim} 不匹配"
        assert labels.shape[0] == B, \
            f"标签批次大小 {labels.shape[0]} 与特征批次大小 {B} 不匹配"
        assert original_feature.shape == (B, C), \
            f"原始特征形状 {original_feature.shape} 应为 ({B}, {C})"
        
        # 步骤 1: OSD 正交空间投影（在 768 维空间）
        # [L, B, N, C=768] -> [L, B, N, C=768]
        projected_features = self.osd(layer_features)
        
        # 步骤 1.5: 将视觉特征投影到 512 维空间
        # [L, B, N, C=768] -> [L, B, N, C=512]
        L, B, N, C = projected_features.shape
        projected_features_flat = projected_features.view(L * B * N, C)  # [L*B*N, 768]
        projected_features_512 = self.visual_to_text(projected_features_flat)  # [L*B*N, 512]
        projected_features_512 = projected_features_512.view(L, B, N, self.text_dim)  # [L, B, N, 512]
        
        # 步骤 2: CPC 计算语义评分图（在 512 维空间）
        # [L, B, N, C=512] + [num_class, C=512] + [B] -> [L, B, H, W]
        score_maps = self.cpc(projected_features_512, text_prototype, labels)
        
        # 步骤 3: 计算 CLIP 基础路径（f_base）
        # 🔧 核心修复 2: 残差投影结构
        # 目的：让 SDR 只提供"修正量"，基础语义由预训练矩阵兜底
        # f_base = CLIP_Proj(f_vit)（这是 CLIP 原生的 512 维路径）
        f_base_512 = original_feature @ self.visual_to_text.weight.t()  # [B, 768] @ [768, 512] = [B, 512]
        
        # 步骤 4: AFW 自适应融合得到 SDR 路径（f_delta）
        # [L, B, N, C=512] + [L, B, H, W] -> [B, C=512]
        f_delta_512 = self.afw(projected_features_512, score_maps)
        
        # 🔧 核心修复 3: 特征模长对齐（Norm Alignment）
        # 目的：强制将融合特征的模长缩放到与原始特征一致，消除 feat_diff 的量级偏差
        # 原理：只保留方向改变，消除幅度偏差
        base_norm_512 = f_base_512.norm(dim=-1, keepdim=True)  # [B, 1]
        delta_norm_512 = f_delta_512.norm(dim=-1, keepdim=True) + 1e-6  # [B, 1]
        f_delta_512_aligned = f_delta_512 * (base_norm_512 / delta_norm_512)  # 缩放到相同模长
        
        # 步骤 5: 残差融合（f_fused = f_base + λ_sdr * f_delta）
        # 🔧 核心修复 4: 残差结构，SDR 只提供修正量
        # lambda_sdr 控制 SDR 的影响程度（默认 0.3）
        lambda_sdr = 0.3
        fused_feature_512 = f_base_512 + lambda_sdr * f_delta_512_aligned
        
        # 步骤 6: 将融合后的特征投影回 768 维（用于输出）
        # [B, 512] -> [B, 768]
        fused_feature = fused_feature_512 @ self.visual_to_text.weight  # [B, 512] @ [512, 768] = [B, 768]
        
        # 🔧 核心修复 5: 768 维空间的特征模长对齐
        # 目的：确保输出特征的模长与原始特征接近，解决 feat_diff 过大问题
        original_norm = original_feature.norm(dim=-1, keepdim=True)  # [B, 1]
        fused_norm = fused_feature.norm(dim=-1, keepdim=True) + 1e-6  # [B, 1]
        fused_feature = fused_feature * (original_norm / fused_norm)  # 缩放到相同模长
        
        # 步骤 7: 计算双空间重构损失
        # 🔧 核心修复 6: 双空间约束（768 维 + 512 维）
        losses = self._compute_losses(
            fused_feature_512, f_base_512,  # 512 维空间
            fused_feature, original_feature  # 768 维空间
        )
        
        # 添加诊断信息到损失字典中（用于日志记录）
        with torch.no_grad():
            # 计算特征变化幅度
            feature_diff = torch.norm(fused_feature - original_feature, dim=-1).mean()
            # 计算 ScoreMap 的统计信息
            score_mean = score_maps.mean()
            score_std = score_maps.std()
            score_max = score_maps.max()
            score_min = score_maps.min()
            
            losses['diagnostics'] = {
                'feature_diff': feature_diff.item(),
                'score_mean': score_mean.item(),
                'score_std': score_std.item(),
                'score_range': (score_min.item(), score_max.item())
            }
        
        return fused_feature, losses
        
    def _compute_losses(
        self,
        fused_feature_512: torch.Tensor,      # [B, 512] 融合后的特征（512 维）
        base_feature_512: torch.Tensor,       # [B, 512] CLIP 基础特征（512 维）
        fused_feature_768: torch.Tensor,      # [B, 768] 融合后的特征（768 维）
        original_feature_768: torch.Tensor    # [B, 768] 原始特征（768 维）
    ) -> Dict[str, torch.Tensor]:
        """
        计算 SDR 相关的损失
        
        🔧 核心修复 7: 双空间重构约束（Dual-Space Loss）
        目的：同时在 768 维和 512 维约束特征，防止维度转换中的能量级丢失
        
        损失包括：
        1. 正交损失 (loss_orth): 强制投影矩阵接近正交
        2. 512 维重构损失 (loss_recon_512): 在 512 维空间约束特征
        3. 768 维重构损失 (loss_recon_768): 在 768 维空间约束特征
        
        参数:
            fused_feature_512: [B, 512] 融合后的特征（512 维）
            base_feature_512: [B, 512] CLIP 基础特征（512 维）
            fused_feature_768: [B, 768] 融合后的特征（768 维）
            original_feature_768: [B, 768] 原始特征（768 维）
                
        返回:
            losses: 包含各项损失的字典
        """
        # 计算正交损失
        # L_orth = Σ(l=1 to L) ||(W^l)^T W^l - I||_F^2
        loss_orth = self.osd.compute_orthogonal_loss()
        
        # 🔧 核心修复 7: 双空间重构约束
        # 512 维 Loss：计算融合特征在 512 维空间与 CLIP 原生投影输出的 MSE
        loss_recon_512 = F.mse_loss(fused_feature_512, base_feature_512)
        
        # 768 维 Loss：计算融合特征回传到 768 维后与原始 ViT 特征的 MSE
        loss_recon_768 = F.mse_loss(fused_feature_768, original_feature_768)
        
        # 双空间损失加权求和（512 维权重更高，因为分类在 512 维）
        loss_recon = 0.7 * loss_recon_512 + 0.3 * loss_recon_768
        
        # 计算加权后的总损失
        loss_total = self.lambda_orth * loss_orth + self.lambda_recon * loss_recon
        
        # 返回损失字典
        losses = {
            'loss_orth': loss_orth,
            'loss_recon': loss_recon,
            'loss_recon_512': loss_recon_512,  # 用于诊断
            'loss_recon_768': loss_recon_768,  # 用于诊断
            'loss_sdr': loss_total  # SDR 相关损失的总和
        }
        
        return losses

