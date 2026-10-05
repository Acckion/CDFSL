"""
SDR (Self-Disentanglement and Re-Composition) 模块

该模块实现了 CLIP 视觉端分层解耦重构功能，包括：
- 特征捕获 Hook 机制
- OSD (Orthogonal Space Disentanglement) 正交空间解耦
- CPC (Cross-modal Prototype Comparison) 跨模式原型比较
- AFW (Adaptive Fusion Weight) 自适应融合权重
- SDR 集成模块

主要组件:
    FeatureHook: 特征捕获类
    OSDModule: 正交空间解耦模块
    CPCModule: 跨模式原型比较模块
    AFWModule: 自适应融合权重模块
    SDRModule: SDR 集成模块
"""

from .feature_hook import FeatureHook
from .modules.osd import OSDModule
from .modules.cpc import CPCModule
from .modules.afw import AFWModule
from .sdr_module import SDRModule

__all__ = [
    'FeatureHook',
    'OSDModule',
    'CPCModule',
    'AFWModule',
    'SDRModule',
]
