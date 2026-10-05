"""
特征捕获 Hook 模块

该模块实现了在 ViT Transformer 前向传播过程中捕获每一层增量特征的功能。
通过 PyTorch 的 forward hook 机制，在每个 ResidualAttentionBlock 的输入输出处
记录特征，并计算增量 ΔZ^l = output - input。

主要类:
    FeatureHook: 特征捕获和管理类
"""

import torch
import torch.nn as nn
from typing import List, Optional


class FeatureHook:
    """
    特征捕获 Hook 类
    
    在 ViT Transformer 的每个 ResidualAttentionBlock 上注册 forward hook，
    捕获每一层的增量特征 ΔZ^l = Block_l(Z^(l-1))。
    
    属性:
        num_layers: ViT 的层数（通常为 12）
        features: 存储各层特征的列表
        input_features: 存储各层输入特征的列表（用于计算增量）
        hooks: 注册的 hook 句柄列表
    """
    
    def __init__(self, num_layers: int):
        """
        初始化 FeatureHook
        
        参数:
            num_layers: ViT 的层数（通常为 12）
        """
        self.num_layers = num_layers
        self.features: List[torch.Tensor] = []
        self.input_features: List[torch.Tensor] = []
        self.hooks: List = []
        
    def _make_hook(self, layer_idx: int):
        """
        创建 hook 函数的工厂方法
        
        参数:
            layer_idx: 当前层的索引
            
        返回:
            hook 函数
        """
        def hook(module, input, output):
            """
            Forward hook 函数
            
            在 ResidualAttentionBlock 的 forward 方法执行后被调用。
            记录输入和输出特征，用于后续计算增量。
            
            参数:
                module: 被 hook 的模块（ResidualAttentionBlock）
                input: 模块的输入（tuple 类型）
                output: 模块的输出
            """
            # 获取输入特征（input 是 tuple，取第一个元素）
            input_feat = input[0].detach()  # [L, B, C] 格式（LND）
            output_feat = output.detach()   # [L, B, C] 格式（LND）
            
            # 存储输入和输出特征
            # 注意：这里存储的是 LND 格式，后续需要转换为 BNC 格式
            self.input_features.append(input_feat)
            self.features.append(output_feat)
            
        return hook
        
    def register_hooks(self, transformer: nn.Module):
        """
        在 Transformer 的每个 ResidualAttentionBlock 上注册 hook
        
        参数:
            transformer: Transformer 模块，包含 resblocks 属性
        """
        # 清空之前的 hooks
        self.clear_hooks()
        
        # 在每个 ResidualAttentionBlock 上注册 hook
        for idx, block in enumerate(transformer.resblocks):
            hook = block.register_forward_hook(self._make_hook(idx))
            self.hooks.append(hook)
            
    def get_features(self) -> torch.Tensor:
        """
        获取捕获的增量特征
        
        返回:
            形状 [L, B, N, C] 的特征张量
            L: 层数, B: 批次大小, N: token数量, C: 通道数
            
        注意:
            - 返回的是增量特征 ΔZ^l = output - input
            - 如果没有捕获到特征，返回空张量
        """
        if len(self.features) == 0:
            return torch.empty(0)
            
        # 计算增量特征：ΔZ^l = output - input
        delta_features = []
        for input_feat, output_feat in zip(self.input_features, self.features):
            # 计算增量
            delta = output_feat - input_feat  # [L, B, C] 格式（LND）
            
            # 转换为 [B, N, C] 格式（BNC）
            delta = delta.permute(1, 0, 2)  # LND -> BND
            
            delta_features.append(delta)
        
        # Stack 成 [L, B, N, C] 格式
        stacked_features = torch.stack(delta_features, dim=0)
        
        return stacked_features
        
    def clear(self):
        """
        清空已存储的特征
        
        在每个 forward pass 结束后应该调用此方法，避免显存累积。
        """
        self.features.clear()
        self.input_features.clear()
        
    def clear_hooks(self):
        """
        移除所有注册的 hooks
        
        在不再需要捕获特征时调用，释放资源。
        """
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        
    def __del__(self):
        """
        析构函数，确保 hooks 被正确移除
        """
        self.clear_hooks()
