"""
SDR 模块验证脚本

该脚本用于验证 OSD、CPC、AFW 三个模块的独立功能，包括：
1. 模块初始化
2. 输入输出形状验证
3. 损失计算验证
4. 梯度传播验证
5. 模块集成测试

使用方法：
    python sdr/verify_modules.py

注意：根据 WSL 环境规范，此脚本需要用户手动运行。

测试覆盖：
- OSD 模块：初始化、前向传播、正交损失计算、梯度传播
- CPC 模块：初始化、前向传播、余弦相似度计算、ScoreMap 生成
- AFW 模块：初始化、Softmax 归一化、特征融合、ScoreMap 应用、梯度传播
- 集成测试：完整 SDR 流程、端到端梯度传播
"""

import torch
import torch.nn as nn
import sys
import traceback
from typing import Dict, Tuple

# 导入三个核心模块
from modules.osd import OSDModule
from modules.cpc import CPCModule
from modules.afw import AFWModule


class ModuleVerifier:
    """模块验证器类"""
    
    def __init__(self):
        """初始化验证器"""
        # 配置参数（与 CLIP ViT-B/16 一致）
        self.num_layers = 12
        self.hidden_dim = 768
        self.batch_size = 4
        self.num_tokens = 197  # 1 (CLS) + 196 (14x14 spatial tokens)
        self.num_classes = 5
        self.image_size = 224
        self.patch_size = 16
        
        # 计算 H 和 W
        self.H = self.W = (self.image_size // self.patch_size)  # 14
        
        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")
        
        # 测试结果统计
        self.passed_tests = 0
        self.failed_tests = 0
        self.test_results = []
        
    def print_section(self, title: str):
        """打印分节标题"""
        print("\n" + "=" * 80)
        print(f"  {title}")
        print("=" * 80)
        
    def print_test(self, test_name: str, passed: bool, message: str = ""):
        """打印测试结果"""
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"[{status}] {test_name}")
        if message:
            print(f"    {message}")
        
        if passed:
            self.passed_tests += 1
        else:
            self.failed_tests += 1
        
        self.test_results.append({
            'name': test_name,
            'passed': passed,
            'message': message
        })
        
    def generate_test_data(self) -> Dict[str, torch.Tensor]:
        """
        生成测试数据
        
        返回:
            包含测试数据的字典
        """
        data = {
            # 各层特征 [L, B, N, C]
            'layer_features': torch.randn(
                self.num_layers, 
                self.batch_size, 
                self.num_tokens, 
                self.hidden_dim,
                device=self.device
            ),
            # 文本原型 [num_class, C]
            'text_prototype': torch.randn(
                self.num_classes,
                self.hidden_dim,
                device=self.device
            ),
            # 标签 [B]
            'labels': torch.randint(
                0, 
                self.num_classes, 
                (self.batch_size,),
                device=self.device
            ),
            # ScoreMap [L, B, H, W]
            'score_maps': torch.rand(
                self.num_layers,
                self.batch_size,
                self.H,
                self.W,
                device=self.device
            )
        }
        return data
        
    def verify_osd_module(self) -> bool:
        """
        验证 OSD 模块
        
        测试内容：
        1. 模块初始化
        2. 前向传播形状
        3. 正交损失计算
        4. 梯度传播
        
        返回:
            是否所有测试通过
        """
        self.print_section("验证 OSD (正交空间解耦) 模块")
        
        all_passed = True
        
        try:
            # 测试 1: 模块初始化
            osd = OSDModule(
                num_layers=self.num_layers,
                hidden_dim=self.hidden_dim
            ).to(self.device)
            
            # 验证投影层数量
            num_projections = len(osd.projections)
            passed = (num_projections == self.num_layers)
            self.print_test(
                "OSD 初始化 - 投影层数量",
                passed,
                f"期望 {self.num_layers} 层，实际 {num_projections} 层"
            )
            all_passed = all_passed and passed
            
            # 验证投影层形状
            proj_shape = osd.projections[0].weight.shape
            expected_shape = (self.hidden_dim, self.hidden_dim)
            passed = (proj_shape == expected_shape)
            self.print_test(
                "OSD 初始化 - 投影层形状",
                passed,
                f"期望 {expected_shape}，实际 {proj_shape}"
            )
            all_passed = all_passed and passed
            
            # 测试 2: 前向传播
            data = self.generate_test_data()
            layer_features = data['layer_features']
            
            projected_features = osd(layer_features)
            
            # 验证输出形状
            expected_shape = layer_features.shape
            passed = (projected_features.shape == expected_shape)
            self.print_test(
                "OSD 前向传播 - 输出形状",
                passed,
                f"期望 {expected_shape}，实际 {projected_features.shape}"
            )
            all_passed = all_passed and passed
            
            # 测试 3: 正交损失计算
            orth_loss = osd.compute_orthogonal_loss()
            
            # 验证损失是标量
            passed = (orth_loss.dim() == 0)
            self.print_test(
                "OSD 正交损失 - 标量输出",
                passed,
                f"损失维度: {orth_loss.dim()}"
            )
            all_passed = all_passed and passed
            
            # 验证损失非负
            passed = (orth_loss.item() >= 0)
            self.print_test(
                "OSD 正交损失 - 非负值",
                passed,
                f"损失值: {orth_loss.item():.6f}"
            )
            all_passed = all_passed and passed
            
            # 测试 4: 梯度传播
            orth_loss.backward()
            
            # 验证投影层有梯度
            has_grad = all(
                proj.weight.grad is not None 
                for proj in osd.projections
            )
            self.print_test(
                "OSD 梯度传播 - 投影层梯度",
                has_grad,
                "所有投影层都有梯度" if has_grad else "部分投影层缺少梯度"
            )
            all_passed = all_passed and has_grad
            
        except Exception as e:
            self.print_test(
                "OSD 模块验证",
                False,
                f"异常: {str(e)}"
            )
            traceback.print_exc()
            all_passed = False
            
        return all_passed
        
    def verify_cpc_module(self) -> bool:
        """
        验证 CPC 模块
        
        测试内容：
        1. 模块初始化
        2. 前向传播形状
        3. 余弦相似度范围
        4. ScoreMap 值范围
        
        返回:
            是否所有测试通过
        """
        self.print_section("验证 CPC (跨模式原型比较) 模块")
        
        all_passed = True
        
        try:
            # 测试 1: 模块初始化
            cpc = CPCModule(
                num_layers=self.num_layers,
                hidden_dim=self.hidden_dim
            ).to(self.device)
            
            passed = True
            self.print_test(
                "CPC 初始化",
                passed,
                f"成功创建 CPC 模块"
            )
            all_passed = all_passed and passed
            
            # 测试 2: 前向传播
            data = self.generate_test_data()
            layer_features = data['layer_features']
            text_prototype = data['text_prototype']
            labels = data['labels']
            
            score_maps = cpc(layer_features, text_prototype, labels)
            
            # 验证输出形状
            expected_shape = (self.num_layers, self.batch_size, self.H, self.W)
            passed = (score_maps.shape == expected_shape)
            self.print_test(
                "CPC 前向传播 - 输出形状",
                passed,
                f"期望 {expected_shape}，实际 {score_maps.shape}"
            )
            all_passed = all_passed and passed
            
            # 测试 3: 余弦相似度范围
            min_val = score_maps.min().item()
            max_val = score_maps.max().item()
            passed = (min_val >= -1.0 and max_val <= 1.0)
            self.print_test(
                "CPC ScoreMap - 值范围 [-1, 1]",
                passed,
                f"范围: [{min_val:.4f}, {max_val:.4f}]"
            )
            all_passed = all_passed and passed
            
            # 测试 4: 测试单个样本的余弦相似度计算
            visual_tokens = torch.randn(self.H * self.W, self.hidden_dim, device=self.device)
            text_proto = torch.randn(self.hidden_dim, device=self.device)
            
            similarity = cpc._compute_cosine_similarity(visual_tokens, text_proto)
            
            # 验证形状
            expected_shape = (self.H * self.W,)
            passed = (similarity.shape == expected_shape)
            self.print_test(
                "CPC 余弦相似度 - 输出形状",
                passed,
                f"期望 {expected_shape}，实际 {similarity.shape}"
            )
            all_passed = all_passed and passed
            
            # 验证范围
            min_sim = similarity.min().item()
            max_sim = similarity.max().item()
            passed = (min_sim >= -1.0 and max_sim <= 1.0)
            self.print_test(
                "CPC 余弦相似度 - 值范围 [-1, 1]",
                passed,
                f"范围: [{min_sim:.4f}, {max_sim:.4f}]"
            )
            all_passed = all_passed and passed
            
        except Exception as e:
            self.print_test(
                "CPC 模块验证",
                False,
                f"异常: {str(e)}"
            )
            traceback.print_exc()
            all_passed = False
            
        return all_passed
        
    def verify_afw_module(self) -> bool:
        """
        验证 AFW 模块
        
        测试内容：
        1. 模块初始化
        2. Softmax 权重归一化
        3. 前向传播形状
        4. ScoreMap 应用
        5. 梯度传播
        
        返回:
            是否所有测试通过
        """
        self.print_section("验证 AFW (自适应融合权重) 模块")
        
        all_passed = True
        
        try:
            # 测试 1: 模块初始化
            afw = AFWModule(num_layers=self.num_layers).to(self.device)
            
            # 验证 alpha 参数形状
            alpha_shape = afw.alpha.shape
            expected_shape = (self.num_layers,)
            passed = (alpha_shape == expected_shape)
            self.print_test(
                "AFW 初始化 - alpha 参数形状",
                passed,
                f"期望 {expected_shape}，实际 {alpha_shape}"
            )
            all_passed = all_passed and passed
            
            # 测试 2: Softmax 权重归一化
            import torch.nn.functional as F
            weights = F.softmax(afw.alpha, dim=0)
            
            # 验证非负
            all_non_negative = torch.all(weights >= 0).item()
            self.print_test(
                "AFW Softmax - 权重非负",
                all_non_negative,
                f"最小权重: {weights.min().item():.6f}"
            )
            all_passed = all_passed and all_non_negative
            
            # 验证和为 1
            weight_sum = weights.sum().item()
            passed = abs(weight_sum - 1.0) < 1e-6
            self.print_test(
                "AFW Softmax - 权重和为 1",
                passed,
                f"权重和: {weight_sum:.8f}"
            )
            all_passed = all_passed and passed
            
            # 测试 3: 前向传播
            data = self.generate_test_data()
            layer_features = data['layer_features']
            score_maps = data['score_maps']
            
            fused_feature = afw(layer_features, score_maps)
            
            # 验证输出形状
            expected_shape = (self.batch_size, self.hidden_dim)
            passed = (fused_feature.shape == expected_shape)
            self.print_test(
                "AFW 前向传播 - 输出形状",
                passed,
                f"期望 {expected_shape}，实际 {fused_feature.shape}"
            )
            all_passed = all_passed and passed
            
            # 测试 4: ScoreMap 应用
            single_feature = layer_features[0]  # [B, N, C]
            single_score_map = score_maps[0]    # [B, H, W]
            
            weighted_feat = afw._apply_score_map(single_feature, single_score_map)
            
            # 验证输出形状
            expected_shape = (self.batch_size, self.H * self.W, self.hidden_dim)
            passed = (weighted_feat.shape == expected_shape)
            self.print_test(
                "AFW ScoreMap 应用 - 输出形状",
                passed,
                f"期望 {expected_shape}，实际 {weighted_feat.shape}"
            )
            all_passed = all_passed and passed
            
            # 测试 5: 梯度传播
            # 创建一个简单的损失函数
            loss = fused_feature.sum()
            loss.backward()
            
            # 验证 alpha 参数有梯度
            has_grad = (afw.alpha.grad is not None)
            self.print_test(
                "AFW 梯度传播 - alpha 参数梯度",
                has_grad,
                "alpha 参数有梯度" if has_grad else "alpha 参数缺少梯度"
            )
            all_passed = all_passed and has_grad
            
        except Exception as e:
            self.print_test(
                "AFW 模块验证",
                False,
                f"异常: {str(e)}"
            )
            traceback.print_exc()
            all_passed = False
            
        return all_passed
        
    def verify_integration(self) -> bool:
        """
        验证三个模块的集成功能
        
        测试内容：
        1. 完整的 SDR 流程
        2. 端到端的梯度传播
        
        返回:
            是否所有测试通过
        """
        self.print_section("验证模块集成功能")
        
        all_passed = True
        
        try:
            # 创建三个模块
            osd = OSDModule(
                num_layers=self.num_layers,
                hidden_dim=self.hidden_dim
            ).to(self.device)
            
            cpc = CPCModule(
                num_layers=self.num_layers,
                hidden_dim=self.hidden_dim
            ).to(self.device)
            
            afw = AFWModule(num_layers=self.num_layers).to(self.device)
            
            # 生成测试数据
            data = self.generate_test_data()
            layer_features = data['layer_features']
            text_prototype = data['text_prototype']
            labels = data['labels']
            
            # 完整的 SDR 流程
            # 1. OSD 投影
            projected_features = osd(layer_features)
            
            # 2. CPC 生成 ScoreMap
            score_maps = cpc(projected_features, text_prototype, labels)
            
            # 3. AFW 融合
            fused_feature = afw(projected_features, score_maps)
            
            # 验证最终输出形状
            expected_shape = (self.batch_size, self.hidden_dim)
            passed = (fused_feature.shape == expected_shape)
            self.print_test(
                "集成测试 - 最终输出形状",
                passed,
                f"期望 {expected_shape}，实际 {fused_feature.shape}"
            )
            all_passed = all_passed and passed
            
            # 测试端到端梯度传播
            # 创建一个简单的损失
            loss = fused_feature.sum() + osd.compute_orthogonal_loss()
            loss.backward()
            
            # 验证所有模块都有梯度
            osd_has_grad = all(
                proj.weight.grad is not None 
                for proj in osd.projections
            )
            afw_has_grad = (afw.alpha.grad is not None)
            
            passed = osd_has_grad and afw_has_grad
            self.print_test(
                "集成测试 - 端到端梯度传播",
                passed,
                f"OSD 梯度: {osd_has_grad}, AFW 梯度: {afw_has_grad}"
            )
            all_passed = all_passed and passed
            
        except Exception as e:
            self.print_test(
                "集成测试",
                False,
                f"异常: {str(e)}"
            )
            traceback.print_exc()
            all_passed = False
            
        return all_passed
        
    def print_summary(self):
        """打印测试摘要"""
        self.print_section("测试摘要")
        
        total_tests = self.passed_tests + self.failed_tests
        pass_rate = (self.passed_tests / total_tests * 100) if total_tests > 0 else 0
        
        print(f"\n总测试数: {total_tests}")
        print(f"通过: {self.passed_tests}")
        print(f"失败: {self.failed_tests}")
        print(f"通过率: {pass_rate:.1f}%")
        
        if self.failed_tests > 0:
            print("\n失败的测试:")
            for result in self.test_results:
                if not result['passed']:
                    print(f"  - {result['name']}")
                    if result['message']:
                        print(f"    {result['message']}")
        
        print("\n" + "=" * 80)
        if self.failed_tests == 0:
            print("✓ 所有测试通过！模块功能正常。")
        else:
            print("✗ 部分测试失败，请检查上述错误信息。")
        print("=" * 80 + "\n")
        
    def run_all_tests(self):
        """运行所有测试"""
        print("\n" + "=" * 80)
        print("  SDR 模块验证脚本")
        print("  验证 OSD、CPC、AFW 三个模块的独立功能")
        print("=" * 80)
        
        # 运行各模块测试
        osd_passed = self.verify_osd_module()
        cpc_passed = self.verify_cpc_module()
        afw_passed = self.verify_afw_module()
        integration_passed = self.verify_integration()
        
        # 打印摘要
        self.print_summary()
        
        # 返回总体结果
        return osd_passed and cpc_passed and afw_passed and integration_passed


def main():
    """主函数"""
    verifier = ModuleVerifier()
    success = verifier.run_all_tests()
    
    # 返回退出码
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
