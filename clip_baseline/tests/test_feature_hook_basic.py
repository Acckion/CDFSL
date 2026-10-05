"""
FeatureHook 基本功能验证脚本

该脚本用于验证 FeatureHook 的基本功能，包括：
1. 初始化
2. Hook 注册
3. 特征捕获
4. 特征清理
"""

import sys
import os

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
from sdr import FeatureHook


class SimpleTransformerBlock(nn.Module):
    """简单的 Transformer Block 用于测试"""
    
    def __init__(self, dim=768):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        
    def forward(self, x):
        # 简单的残差连接
        return x + self.linear(x)


class SimpleTransformer(nn.Module):
    """简单的 Transformer 用于测试"""
    
    def __init__(self, num_layers=12, dim=768):
        super().__init__()
        self.resblocks = nn.Sequential(*[
            SimpleTransformerBlock(dim) for _ in range(num_layers)
        ])
        
    def forward(self, x):
        return self.resblocks(x)


def test_feature_hook_initialization():
    """测试 FeatureHook 初始化"""
    print("测试 1: FeatureHook 初始化")
    
    hook = FeatureHook(num_layers=12)
    
    assert hook.num_layers == 12, "层数应该为 12"
    assert len(hook.features) == 0, "初始特征列表应该为空"
    assert len(hook.input_features) == 0, "初始输入特征列表应该为空"
    assert len(hook.hooks) == 0, "初始 hooks 列表应该为空"
    
    print("✓ 初始化测试通过")


def test_hook_registration():
    """测试 Hook 注册"""
    print("\n测试 2: Hook 注册")
    
    hook = FeatureHook(num_layers=12)
    transformer = SimpleTransformer(num_layers=12)
    
    hook.register_hooks(transformer)
    
    assert len(hook.hooks) == 12, "应该注册 12 个 hooks"
    
    print("✓ Hook 注册测试通过")


def test_feature_capture():
    """测试特征捕获"""
    print("\n测试 3: 特征捕获")
    
    # 创建测试数据
    batch_size = 4
    num_tokens = 197  # 196 patches + 1 CLS token
    dim = 768
    num_layers = 12
    
    # 创建模型和 hook
    transformer = SimpleTransformer(num_layers=num_layers, dim=dim)
    hook = FeatureHook(num_layers=num_layers)
    hook.register_hooks(transformer)
    
    # 创建输入（LND 格式）
    x = torch.randn(num_tokens, batch_size, dim)
    
    # 前向传播
    with torch.no_grad():
        output = transformer(x)
    
    # 获取捕获的特征
    features = hook.get_features()
    
    # 验证形状
    expected_shape = (num_layers, batch_size, num_tokens, dim)
    assert features.shape == expected_shape, \
        f"特征形状应该为 {expected_shape}，实际为 {features.shape}"
    
    print(f"✓ 特征捕获测试通过，特征形状: {features.shape}")


def test_feature_clear():
    """测试特征清理"""
    print("\n测试 4: 特征清理")
    
    # 创建测试数据
    batch_size = 4
    num_tokens = 197
    dim = 768
    num_layers = 12
    
    # 创建模型和 hook
    transformer = SimpleTransformer(num_layers=num_layers, dim=dim)
    hook = FeatureHook(num_layers=num_layers)
    hook.register_hooks(transformer)
    
    # 第一次前向传播
    x = torch.randn(num_tokens, batch_size, dim)
    with torch.no_grad():
        _ = transformer(x)
    
    # 清理特征
    hook.clear()
    
    assert len(hook.features) == 0, "清理后特征列表应该为空"
    assert len(hook.input_features) == 0, "清理后输入特征列表应该为空"
    
    # 第二次前向传播
    with torch.no_grad():
        _ = transformer(x)
    
    features = hook.get_features()
    
    # 验证特征数量正确（没有累积）
    assert features.shape[0] == num_layers, \
        f"清理后应该只有 {num_layers} 层特征，实际有 {features.shape[0]} 层"
    
    print("✓ 特征清理测试通过")


def test_incremental_feature_calculation():
    """测试增量特征计算"""
    print("\n测试 5: 增量特征计算")
    
    # 创建简单的恒等变换 block
    class IdentityBlock(nn.Module):
        def forward(self, x):
            # 返回输入加上一个常数
            return x + 1.0
    
    class SimpleTransformer2(nn.Module):
        def __init__(self, num_layers=3):
            super().__init__()
            self.resblocks = nn.Sequential(*[
                IdentityBlock() for _ in range(num_layers)
            ])
        
        def forward(self, x):
            return self.resblocks(x)
    
    # 创建测试数据
    batch_size = 2
    num_tokens = 10
    dim = 8
    num_layers = 3
    
    transformer = SimpleTransformer2(num_layers=num_layers)
    hook = FeatureHook(num_layers=num_layers)
    hook.register_hooks(transformer)
    
    # 创建输入
    x = torch.zeros(num_tokens, batch_size, dim)
    
    # 前向传播
    with torch.no_grad():
        _ = transformer(x)
    
    # 获取增量特征
    delta_features = hook.get_features()
    
    # 验证增量特征的值（应该全为 1.0）
    expected_delta = torch.ones_like(delta_features)
    assert torch.allclose(delta_features, expected_delta, atol=1e-6), \
        "增量特征应该全为 1.0"
    
    print("✓ 增量特征计算测试通过")


def main():
    """运行所有测试"""
    print("=" * 60)
    print("FeatureHook 基本功能验证")
    print("=" * 60)
    
    try:
        test_feature_hook_initialization()
        test_hook_registration()
        test_feature_capture()
        test_feature_clear()
        test_incremental_feature_calculation()
        
        print("\n" + "=" * 60)
        print("所有测试通过！✓")
        print("=" * 60)
        
    except AssertionError as e:
        print(f"\n✗ 测试失败: {e}")
        return 1
    except Exception as e:
        print(f"\n✗ 发生错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
