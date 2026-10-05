"""
SDR 模块验证脚本

该脚本用于验证 SDR 集成模块的基本功能，包括：
1. 模块初始化
2. 前向传播
3. 损失计算
4. 形状验证
"""

import torch
from sdr_module import SDRModule


def test_sdr_module_initialization():
    """测试 SDR 模块初始化"""
    print("=" * 60)
    print("测试 1: SDR 模块初始化")
    print("=" * 60)
    
    # 创建 SDR 模块
    sdr = SDRModule(
        num_layers=12,
        hidden_dim=768,
        lambda_orth=0.01,
        lambda_recon=0.1
    )
    
    print(f"✓ SDR 模块创建成功")
    print(f"  - 层数: {sdr.num_layers}")
    print(f"  - 特征维度: {sdr.hidden_dim}")
    print(f"  - 正交损失权重: {sdr.lambda_orth}")
    print(f"  - 重构损失权重: {sdr.lambda_recon}")
    print(f"  - OSD 投影层数量: {len(sdr.osd.projections)}")
    print(f"  - AFW alpha 参数形状: {sdr.afw.alpha.shape}")
    print()


def test_sdr_module_forward():
    """测试 SDR 模块前向传播"""
    print("=" * 60)
    print("测试 2: SDR 模块前向传播")
    print("=" * 60)
    
    # 参数设置
    num_layers = 12
    batch_size = 4
    num_tokens = 197  # 1 (CLS) + 196 (14x14 spatial tokens)
    hidden_dim = 768
    num_classes = 5
    
    # 创建 SDR 模块
    sdr = SDRModule(
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        lambda_orth=0.01,
        lambda_recon=0.1
    )
    
    # 创建模拟输入
    layer_features = torch.randn(num_layers, batch_size, num_tokens, hidden_dim)
    text_prototype = torch.randn(num_classes, hidden_dim)
    labels = torch.randint(0, num_classes, (batch_size,))
    original_feature = torch.randn(batch_size, hidden_dim)
    
    print(f"输入形状:")
    print(f"  - layer_features: {layer_features.shape}")
    print(f"  - text_prototype: {text_prototype.shape}")
    print(f"  - labels: {labels.shape}")
    print(f"  - original_feature: {original_feature.shape}")
    print()
    
    # 前向传播
    fused_feature, losses = sdr(
        layer_features,
        text_prototype,
        labels,
        original_feature
    )
    
    print(f"✓ 前向传播成功")
    print(f"输出形状:")
    print(f"  - fused_feature: {fused_feature.shape}")
    print(f"损失值:")
    print(f"  - loss_orth: {losses['loss_orth'].item():.6f}")
    print(f"  - loss_recon: {losses['loss_recon'].item():.6f}")
    print(f"  - loss_sdr: {losses['loss_sdr'].item():.6f}")
    print()
    
    # 验证输出形状
    assert fused_feature.shape == (batch_size, hidden_dim), \
        f"融合特征形状错误: 期望 ({batch_size}, {hidden_dim}), 实际 {fused_feature.shape}"
    
    # 验证损失字典包含所有必需的键
    required_keys = ['loss_orth', 'loss_recon', 'loss_sdr']
    for key in required_keys:
        assert key in losses, f"损失字典缺少键: {key}"
    
    print(f"✓ 所有形状验证通过")
    print()


def test_sdr_module_loss_computation():
    """测试 SDR 模块损失计算的数学正确性"""
    print("=" * 60)
    print("测试 3: 损失计算数学正确性")
    print("=" * 60)
    
    # 参数设置
    num_layers = 12
    batch_size = 4
    num_tokens = 197
    hidden_dim = 768
    num_classes = 5
    lambda_orth = 0.01
    lambda_recon = 0.1
    
    # 创建 SDR 模块
    sdr = SDRModule(
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        lambda_orth=lambda_orth,
        lambda_recon=lambda_recon
    )
    
    # 创建模拟输入
    layer_features = torch.randn(num_layers, batch_size, num_tokens, hidden_dim)
    text_prototype = torch.randn(num_classes, hidden_dim)
    labels = torch.randint(0, num_classes, (batch_size,))
    original_feature = torch.randn(batch_size, hidden_dim)
    
    # 前向传播
    fused_feature, losses = sdr(
        layer_features,
        text_prototype,
        labels,
        original_feature
    )
    
    # 验证损失计算公式
    # loss_sdr = lambda_orth * loss_orth + lambda_recon * loss_recon
    expected_loss_sdr = lambda_orth * losses['loss_orth'] + lambda_recon * losses['loss_recon']
    actual_loss_sdr = losses['loss_sdr']
    
    print(f"损失计算验证:")
    print(f"  - loss_orth: {losses['loss_orth'].item():.6f}")
    print(f"  - loss_recon: {losses['loss_recon'].item():.6f}")
    print(f"  - 期望 loss_sdr: {expected_loss_sdr.item():.6f}")
    print(f"  - 实际 loss_sdr: {actual_loss_sdr.item():.6f}")
    print(f"  - 误差: {abs(expected_loss_sdr.item() - actual_loss_sdr.item()):.10f}")
    print()
    
    # 验证误差在可接受范围内（1e-5）
    assert torch.abs(expected_loss_sdr - actual_loss_sdr) < 1e-5, \
        f"损失计算错误: 期望 {expected_loss_sdr.item()}, 实际 {actual_loss_sdr.item()}"
    
    print(f"✓ 损失计算数学正确性验证通过")
    print()


def test_sdr_module_gradient():
    """测试 SDR 模块梯度反向传播"""
    print("=" * 60)
    print("测试 4: 梯度反向传播")
    print("=" * 60)
    
    # 参数设置
    num_layers = 12
    batch_size = 4
    num_tokens = 197
    hidden_dim = 768
    num_classes = 5
    
    # 创建 SDR 模块
    sdr = SDRModule(
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        lambda_orth=0.01,
        lambda_recon=0.1
    )
    
    # 创建模拟输入
    layer_features = torch.randn(num_layers, batch_size, num_tokens, hidden_dim)
    text_prototype = torch.randn(num_classes, hidden_dim)
    labels = torch.randint(0, num_classes, (batch_size,))
    original_feature = torch.randn(batch_size, hidden_dim)
    
    # 前向传播
    fused_feature, losses = sdr(
        layer_features,
        text_prototype,
        labels,
        original_feature
    )
    
    # 反向传播
    loss_total = losses['loss_sdr']
    loss_total.backward()
    
    # 验证 OSD 投影层参数有梯度
    osd_has_grad = all(
        proj.weight.grad is not None 
        for proj in sdr.osd.projections
    )
    
    # 验证 AFW alpha 参数有梯度
    afw_has_grad = sdr.afw.alpha.grad is not None
    
    print(f"梯度验证:")
    print(f"  - OSD 投影层参数有梯度: {osd_has_grad}")
    print(f"  - AFW alpha 参数有梯度: {afw_has_grad}")
    
    if osd_has_grad:
        # 显示第一个投影层的梯度统计
        first_proj_grad = sdr.osd.projections[0].weight.grad
        print(f"  - OSD 第一层梯度统计:")
        print(f"    - 形状: {first_proj_grad.shape}")
        print(f"    - 均值: {first_proj_grad.mean().item():.6f}")
        print(f"    - 标准差: {first_proj_grad.std().item():.6f}")
    
    if afw_has_grad:
        print(f"  - AFW alpha 梯度: {sdr.afw.alpha.grad}")
    
    print()
    
    assert osd_has_grad, "OSD 投影层参数没有梯度"
    assert afw_has_grad, "AFW alpha 参数没有梯度"
    
    print(f"✓ 梯度反向传播验证通过")
    print()


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("SDR 模块验证测试")
    print("=" * 60 + "\n")
    
    try:
        test_sdr_module_initialization()
        test_sdr_module_forward()
        test_sdr_module_loss_computation()
        test_sdr_module_gradient()
        
        print("=" * 60)
        print("✓ 所有测试通过！")
        print("=" * 60)
        
    except Exception as e:
        print("=" * 60)
        print(f"✗ 测试失败: {e}")
        print("=" * 60)
        raise


if __name__ == "__main__":
    main()
