"""
OSD (Orthogonal Space Disentanglement) 正交空间解耦模块 - Rank-8 Bottleneck 版本

该模块通过极简的 Rank-8 Bottleneck 结构实现正交空间解耦，大幅降低参数量（从 59万降至 1.2万）。
核心思想：
1. 降维层将 768 维特征压缩至 8 个核心分量（病灶核心、边缘轮廓等）
2. 升维层将解耦后的 8 个"零件"重新放回 768 维空间
3. 正交损失约束升维层权重，确保 8 个组件相互独立

主要类:
    OSDModule: 正交空间解耦模块（Rank-8 Bottleneck）
"""

import torch
import torch.nn as nn
from typing import Tuple


class OSDModule(nn.Module):
    """
    正交空间解耦模块 - Rank-8 Bottleneck 结构
    
    为每一层创建独立的 Bottleneck 投影（降维 -> 非线性 -> 升维），通过正交约束
    强制不同层学习不同的视觉模式，同时大幅降低参数量。
    
    属性:
        num_layers: 层数（通常为 12）
        hidden_dim: 特征维度（CLIP ViT-B/16 为 768）
        bottleneck_dim: Bottleneck 维度（固定为 8）
        down_projections: 降维层 ModuleList (768 -> 8)
        up_projections: 升维层 ModuleList (8 -> 768)
        alphas: 残差系数，控制每层解耦信息的介入程度
    """
    
    def __init__(self, num_layers: int, hidden_dim: int, bottleneck_dim: int = 8):
        """
        初始化 OSD 模块（Rank-8 Bottleneck）
        
        参数:
            num_layers: 层数
            hidden_dim: 特征维度（CLIP ViT-B/16 为 768）
            bottleneck_dim: Bottleneck 维度（默认为 8）
        """
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        
        # 为每一层创建独立的 Bottleneck 结构
        self.down_projections = nn.ModuleList()
        self.up_projections = nn.ModuleList()
        
        for _ in range(num_layers):
            # 降维层: 768 -> 8 (使用 1x1 卷积实现，等价于 Linear)
            # 目的：将 768 维特征压缩至 8 个核心分量
            down_proj = nn.Conv2d(hidden_dim, bottleneck_dim, kernel_size=1, bias=False)
            
            # 升维层: 8 -> 768
            # 目的：将解耦后的 8 个"零件"重新放回 768 维空间
            up_proj = nn.Conv2d(bottleneck_dim, hidden_dim, kernel_size=1, bias=False)
            
            # 初始化策略
            # 降维层：Kaiming 初始化（适合 ReLU/GELU 激活函数）
            nn.init.kaiming_normal_(down_proj.weight, mode='fan_out', nonlinearity='relu')
            
            # 升维层：正交初始化 + 探索扰动
            # 由于 Conv2d 权重形状为 [out_channels, in_channels, H, W]
            # 我们需要对 [768, 8, 1, 1] 进行正交初始化
            # 将其 reshape 为 [768, 8] 进行正交初始化，然后 reshape 回去
            weight_2d = up_proj.weight.data.view(hidden_dim, bottleneck_dim)
            nn.init.orthogonal_(weight_2d)
            
            # 🔧 抢救操作 5: 增大扰动至 0.05（原来 0.001 太小）
            # 目的：让初始 loss_orth 显著偏离 0，强制模型进入学习状态
            # 如果 loss_orth 变大但依然不动，100% 是梯度传播断点
            weight_2d += torch.randn_like(weight_2d) * 0.02
            
            up_proj.weight.data = weight_2d.view(hidden_dim, bottleneck_dim, 1, 1)
            
            self.down_projections.append(down_proj)
            self.up_projections.append(up_proj)
        
        # 残差系数 alpha：控制每层解耦信息的介入程度
        # 初始化为 0.1，由模型学习最优值
        self.alphas = nn.Parameter(torch.ones(num_layers) * 0.1)
        
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        对每层特征应用对应的 Bottleneck 投影
        
        参数:
            features: [L, B, N, C] 各层特征
                L: 层数
                B: 批次大小
                N: token 数量
                C: 特征维度
                
        返回:
            projected_features: [L, B, N, C] 投影后的特征
        """
        L, B, N, C = features.shape
        
        # 验证输入维度
        assert L == self.num_layers, \
            f"特征层数 {L} 与模块配置的层数 {self.num_layers} 不匹配"
        assert C == self.hidden_dim, \
            f"特征维度 {C} 与模块配置的维度 {self.hidden_dim} 不匹配"
        
        # 对每一层应用对应的 Bottleneck 投影
        projected_features = []
        for l in range(L):
            # 获取第 l 层的特征 [B, N, C]
            layer_feat = features[l]  # [B, N, C]
            
            # 将 [B, N, C] reshape 为 [B, C, H, W] 以适配 Conv2d
            # 这里我们将 N 个 token 看作 H*W 的空间维度
            # 为了简化，我们将 N 看作 H=sqrt(N), W=sqrt(N)
            # 但实际上 N=197 (1 + 14*14)，不是完全平方数
            # 因此我们使用 H=1, W=N 的方式
            layer_feat_conv = layer_feat.permute(0, 2, 1).unsqueeze(-1)  # [B, C, N, 1]
            
            # Bottleneck 投影: 768 -> 8 -> 768
            # 降维: 768 -> 8
            bottleneck_feat = self.down_projections[l](layer_feat_conv)  # [B, 8, N, 1]
            
            # 非线性激活
            bottleneck_feat = torch.nn.functional.gelu(bottleneck_feat)
            
            # 升维: 8 -> 768
            projected_feat_conv = self.up_projections[l](bottleneck_feat)  # [B, C, N, 1]
            
            # 将 [B, C, N, 1] reshape 回 [B, N, C]
            projected_feat = projected_feat_conv.squeeze(-1).permute(0, 2, 1)  # [B, N, C]
            
            # 残差连接：使用可学习的 alpha 系数
            # F^l_out = F^l + alpha_l * F^l_osd
            alpha = self.alphas[l]
            projected_feat = layer_feat + alpha * projected_feat
            
            projected_features.append(projected_feat)
        
        # Stack 成 [L, B, N, C] 格式
        projected_features = torch.stack(projected_features, dim=0)
        
        return projected_features
        
    def compute_orthogonal_loss(self) -> torch.Tensor:
        """
        计算正交损失（Rank-8 Bottleneck 版本）
        
        正交损失定义为：L_orth = Σ(l=1 to L) ||W^l_up^T W^l_up - I||_F^2
        其中：
        - W^l_up 是第 l 层的升维层权重 [768, 8]
        - I 是 8x8 单位矩阵
        - ||·||_F 是 Frobenius 范数
        
        该损失强制升维层的 8 个组件相互独立（正交），确保解耦效果。
        
        返回:
            标量损失值
        """
        total_loss = 0.0
        
        for l in range(self.num_layers):
            # 获取第 l 层的升维层权重 W^l_up
            # Conv2d 权重形状: [out_channels, in_channels, H, W] = [768, 8, 1, 1]
            # 我们需要将其 reshape 为 [768, 8] 进行正交约束
            W_up = self.up_projections[l].weight.view(self.hidden_dim, self.bottleneck_dim)  # [768, 8]
            
            # 计算 (W^l_up)^T W^l_up，得到 [8, 8] 矩阵
            WtW = torch.mm(W_up.t(), W_up)  # [8, 8]
            
            # 创建 8x8 单位矩阵 I
            I = torch.eye(self.bottleneck_dim, device=W_up.device, dtype=W_up.dtype)
            
            # 计算 (W^l_up)^T W^l_up - I
            diff = WtW - I
            
            # 计算 Frobenius 范数的平方：||A||_F^2 = Σ a_ij^2
            loss = torch.sum(diff ** 2)
            
            total_loss += loss
        
        return total_loss
