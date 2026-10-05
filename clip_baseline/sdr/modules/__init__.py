"""
SDR 子模块

包含 SDR 框架的核心组件：
- OSDModule: 正交空间解耦模块
- CPCModule: 跨模式原型比较模块
- AFWModule: 自适应融合权重模块
"""

from .osd import OSDModule
from .cpc import CPCModule
from .afw import AFWModule

__all__ = [
    'OSDModule',
    'CPCModule',
    'AFWModule',
]
