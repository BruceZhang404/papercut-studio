"""手写 ResUNet：ResNet-18 风格编码器 + Attention U-Net 解码器（显著性分割）。

本文件不使用 torchvision.models / segmentation_models_pytorch 的任何网络类，
所有模块（stem、残差块、解码块、注意力门、深监督头）都在这里手写。

唯一的外部依赖是「预训练权重」：ImageNet 预训练的 resnet18 权重通过
`load_imagenet_encoder()` 按参数名映射进我们自己的编码器（strict=False），
映射关系见该函数的注释。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# ImageNet 归一化常数（编码器用 ImageNet 权重初始化，输入需同样归一化）
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# 编码器
# --------------------------------------------------------------------------- #
class BasicBlock(nn.Module):
    """两层 3x3 卷积 + 恒等/下采样分支的残差块（参数名与 torchvision 保持一致）。"""

    expansion = 1

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        # 维度或步幅变化时用 1x1 卷积对齐捷径分支
        self.downsample: nn.Module | None = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """残差前向：ReLU(BN(conv2(ReLU(BN(conv1(x))))) + shortcut)。"""
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResNet18Encoder(nn.Module):
    """ResNet-18 风格编码器：7x7 stem + maxpool + 4 个 stage，返回 5 级特征。"""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)   # 1/2
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)                 # 1/4
        self.layer1 = self._make_stage(64, 64, stride=1)     # 1/4,  64 通道
        self.layer2 = self._make_stage(64, 128, stride=2)    # 1/8,  128 通道
        self.layer3 = self._make_stage(128, 256, stride=2)   # 1/16, 256 通道
        self.layer4 = self._make_stage(256, 512, stride=2)   # 1/32, 512 通道

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, stride: int, blocks: int = 2) -> nn.Sequential:
        """堆叠 blocks 个 BasicBlock，首个块负责下采样/变通道。"""
        layers = [BasicBlock(in_ch, out_ch, stride)]
        layers += [BasicBlock(out_ch, out_ch, 1) for _ in range(blocks - 1)]
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor):
        """返回 (f0..f4)，分辨率分别为输入的 1/2, 1/4, 1/8, 1/16, 1/32。"""
        f0 = self.relu(self.bn1(self.conv1(x)))
        f1 = self.layer1(self.maxpool(f0))
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return f0, f1, f2, f3, f4


# --------------------------------------------------------------------------- #
# 解码器
# --------------------------------------------------------------------------- #
class AttentionGate(nn.Module):
    """Attention U-Net 注意力门：用上采样后的解码特征 g 去筛选跳跃特征 x。"""

    def __init__(self, gate_ch: int, skip_ch: int, inter_ch: int) -> None:
        super().__init__()
        self.theta = nn.Conv2d(skip_ch, inter_ch, 1)   # 跳跃分支
        self.phi = nn.Conv2d(gate_ch, inter_ch, 1)     # 门控分支
        self.psi = nn.Conv2d(inter_ch, 1, 1)           # 压成单通道注意力图

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """返回 x * sigmoid(psi(relu(theta(x) + phi(g))))，即加权后的跳跃特征。"""
        att = torch.sigmoid(self.psi(F.relu(self.theta(x) + self.phi(g), inplace=True)))
        return x * att


class DecoderBlock(nn.Module):
    """解码块：双线性上采样到跳跃特征尺寸 → 注意力门 → 通道拼接 → 两层 3x3 卷积。"""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.gate = AttentionGate(in_ch, skip_ch, max(skip_ch // 2, 8))
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """x 为更粗一级的解码特征，skip 为同分辨率的编码特征。"""
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, self.gate(x, skip)], dim=1))


# --------------------------------------------------------------------------- #
# 整体网络
# --------------------------------------------------------------------------- #
class SaliencyResUNet(nn.Module):
    """显著性分割网络：手写 ResNet-18 编码器 + 4 级注意力解码器 + 可选深监督。"""

    def __init__(self, deep_supervision: bool = True) -> None:
        super().__init__()
        self.deep_supervision = deep_supervision
        self.encoder = ResNet18Encoder()
        # 逐级恢复分辨率：1/32 → 1/16 → 1/8 → 1/4 → 1/2
        self.up16 = DecoderBlock(512, 256, 256)
        self.up8 = DecoderBlock(256, 128, 128)
        self.up4 = DecoderBlock(128, 64, 64)
        self.up2 = DecoderBlock(64, 64, 32)
        # 输出头：1/2 分辨率再卷一次，最后上采样到输入尺寸
        self.head = nn.Sequential(
            nn.Conv2d(32, 16, 3, 1, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
        )
        if deep_supervision:
            # 深监督：给 1/16、1/8、1/4 三个中间尺度各挂一个 1x1 输出头
            self.aux16 = nn.Conv2d(256, 1, 1)
            self.aux8 = nn.Conv2d(128, 1, 1)
            self.aux4 = nn.Conv2d(64, 1, 1)

    def forward(self, x: torch.Tensor):
        """返回全分辨率 logits；训练模式下额外返回 3 个辅助 logits（已插值到输入尺寸）。"""
        size = x.shape[-2:]
        f0, f1, f2, f3, f4 = self.encoder(x)
        d16 = self.up16(f4, f3)
        d8 = self.up8(d16, f2)
        d4 = self.up4(d8, f1)
        d2 = self.up2(d4, f0)
        logits = F.interpolate(self.head(d2), size=size, mode="bilinear", align_corners=False)
        if self.training and self.deep_supervision:
            aux = [
                F.interpolate(head(d), size=size, mode="bilinear", align_corners=False)
                for head, d in ((self.aux16, d16), (self.aux8, d8), (self.aux4, d4))
            ]
            return logits, aux
        return logits


# --------------------------------------------------------------------------- #
# 预训练权重映射
# --------------------------------------------------------------------------- #
def load_imagenet_encoder(model: nn.Module) -> bool:
    """把 torchvision 的 ImageNet 预训练 resnet18 权重映射进手写编码器，成功返回 True。

    参数名映射（左侧为 torchvision 的 state_dict 键，右侧为我们的模块路径）::

        conv1.weight            -> encoder.conv1.weight
        bn1.*                   -> encoder.bn1.*
        layer{1,2,3,4}.*        -> encoder.layer{1,2,3,4}.*

    我们的 BasicBlock 内部同样叫 conv1/bn1/conv2/bn2/downsample，stage 编号也一致，
    所以除了加前缀之外不需要任何改写；分类头 fc.* 直接丢弃。加载用 strict=False，
    未命中的只会是解码器/注意力门/输出头（这些本来就该随机初始化）。
    """
    try:
        from torchvision.models import ResNet18_Weights, resnet18

        src = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).state_dict()
    except Exception as exc:  # 离线或下载失败时退回随机初始化
        print(f"[unet] 加载 ImageNet 预训练权重失败，改用随机初始化：{exc}")
        return False

    prefix_map = {
        "conv1.": "encoder.conv1.",
        "bn1.": "encoder.bn1.",
        "layer1.": "encoder.layer1.",
        "layer2.": "encoder.layer2.",
        "layer3.": "encoder.layer3.",
        "layer4.": "encoder.layer4.",
    }
    mapped = {}
    for key, value in src.items():
        for src_prefix, dst_prefix in prefix_map.items():
            if key.startswith(src_prefix):
                mapped[dst_prefix + key[len(src_prefix):]] = value
                break  # fc.weight / fc.bias 不会命中任何前缀，直接跳过

    own = model.state_dict()
    shape_mismatch = [k for k, v in mapped.items() if k not in own or own[k].shape != v.shape]
    mapped = {k: v for k, v in mapped.items() if k not in shape_mismatch}
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    unexpected = [k for k in unexpected if not k.startswith("fc.")]
    encoder_missing = [k for k in missing if k.startswith("encoder.")]
    if encoder_missing or unexpected or shape_mismatch:
        print(f"[unet] 预训练映射告警：未覆盖={encoder_missing[:4]} 多余={unexpected[:4]} 形状不符={shape_mismatch[:4]}")
    print(f"[unet] 已载入 ImageNet 预训练编码器权重：{len(mapped)} 个张量")
    return True


def build_model(pretrained: bool = True, deep_supervision: bool = True) -> SaliencyResUNet:
    """构建 SaliencyResUNet；pretrained=True 时用 ImageNet resnet18 权重初始化编码器。"""
    model = SaliencyResUNet(deep_supervision=deep_supervision)
    if pretrained:
        load_imagenet_encoder(model)
    return model
