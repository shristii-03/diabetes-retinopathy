# models/architectures.py
# ─────────────────────────────────────────────────────────────────────────────
# RetinaScan AI — Architecture Comparison
# Implements LeNet, AlexNet, ResNet50 + CBAM Attention
# ─────────────────────────────────────────────────────────────────────────────

import torch
import   torch.nn as nn
import torch.nn.functional as F
from torchvision import models

NUM_CLASSES = 5   # DR severity grades 0-4


# ══════════════════════════════════════════════════════════════════════════════
# 1. LeNet-5  (adapted for 224×224 colour input)
# ══════════════════════════════════════════════════════════════════════════════
class LeNet(nn.Module):
    """
    Classic LeNet-5 architecture (LeCun, 1998) — adapted for:
      • 3-channel (RGB) input instead of grayscale
      • 224×224 input instead of 32×32
      • 5-class output for DR grading

    Architecture:
      Conv(6) → Pool → Conv(16) → Pool → Flatten → FC(120) → FC(84) → FC(5)
    """
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 6, kernel_size=5),          # 224→220
            nn.Tanh(),
            nn.AvgPool2d(2, 2),                       # 220→110

            # Block 2
            nn.Conv2d(6, 16, kernel_size=5),          # 110→106
            nn.Tanh(),
            nn.AvgPool2d(2, 2),                       # 106→53
        )
        # After two poolings: 53×53×16 = 44944
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 53 * 53, 120),
            nn.Tanh(),
            nn.Dropout(0.5),
            nn.Linear(120, 84),
            nn.Tanh(),
            nn.Dropout(0.5),
            nn.Linear(84, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# ══════════════════════════════════════════════════════════════════════════════
# 2. AlexNet (adapted)
# ══════════════════════════════════════════════════════════════════════════════
class AlexNet(nn.Module):
    """
    AlexNet (Krizhevsky et al., 2012) adapted for 5-class DR grading.
    Key innovations it demonstrates:
      • ReLU activations instead of tanh
      • Dropout regularization
      • Local Response Normalisation (replaced with BatchNorm here)
      • Overlapping pooling
    """
    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            # Layer 1
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),  # 224→55
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(3, stride=2),                               # 55→27

            # Layer 2
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(192),
            nn.MaxPool2d(3, stride=2),                               # 27→13

            # Layer 3
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            # Layer 4
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            # Layer 5
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2),                               # 13→6
        )
        self.avgpool    = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(4096, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# ══════════════════════════════════════════════════════════════════════════════
# 3. CBAM — Convolutional Block Attention Module
# ══════════════════════════════════════════════════════════════════════════════
class ChannelAttention(nn.Module):
    """
    Channel attention: 'what' to focus on.
    Uses both avg-pool and max-pool features through a shared MLP.
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        scale   = self.sigmoid(avg_out + max_out)
        return x * scale.view(x.size(0), x.size(1), 1, 1)


class SpatialAttention(nn.Module):
    """
    Spatial attention: 'where' to focus on.
    Produces a 2D attention map from avg+max across channel dimension.
    """
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv    = nn.Conv2d(2, 1, kernel_size=kernel_size,
                                 padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat  = torch.cat([avg_out, max_out], dim=1)
        scale   = self.sigmoid(self.conv(concat))
        return x * scale


class CBAM(nn.Module):
    """
    Full CBAM block: Channel Attention → Spatial Attention (sequential).
    Woo et al., ECCV 2018.
    """
    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_att = ChannelAttention(channels, reduction)
        self.spatial_att = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x


# ══════════════════════════════════════════════════════════════════════════════
# 4. ResNet50 + CBAM Attention (Main Model)
# ══════════════════════════════════════════════════════════════════════════════
class ResNetWithAttention(nn.Module):
    """
    ResNet50 with CBAM Attention injected after layer3 and layer4.
    Pre-trained on ImageNet (transfer learning).

    Why ResNet?
      • Residual connections solve the vanishing gradient problem
      • Skip connections allow gradients to flow directly through network
      • Enables very deep networks (50, 101, 152 layers) to train effectively

    Why CBAM?
      • Forces the model to focus on clinically relevant retinal lesions
      • Both channel and spatial attention improve DR feature localisation
    """
    def __init__(self, num_classes: int = NUM_CLASSES,
                 dropout: float = 0.5, pretrained: bool = True):
        super().__init__()

        # Load pretrained ResNet50
        weights   = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        backbone  = models.resnet50(weights=weights)

        # Keep all layers except the final FC
        self.layer0 = nn.Sequential(backbone.conv1, backbone.bn1,
                                    backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1   # out: 256 ch
        self.layer2 = backbone.layer2   # out: 512 ch
        self.layer3 = backbone.layer3   # out: 1024 ch
        self.layer4 = backbone.layer4   # out: 2048 ch

        # CBAM attention after layer3 and layer4
        self.cbam3  = CBAM(1024)
        self.cbam4  = CBAM(2048)

        # Classification head
        self.avgpool    = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.cbam3(x)        # ← Attention after layer3
        x = self.layer4(x)
        x = self.cbam4(x)        # ← Attention after layer4
        x = self.avgpool(x)
        return self.classifier(x)

    def get_cam_layer(self):
        """Return the target layer for Grad-CAM."""
        return self.layer4[-1]


# ══════════════════════════════════════════════════════════════════════════════
# 5. Model Factory
# ══════════════════════════════════════════════════════════════════════════════
def get_model(name: str, num_classes: int = NUM_CLASSES,
              pretrained: bool = True) -> nn.Module:
    """
    Factory function — returns model by name.
    name: 'lenet' | 'alexnet' | 'resnet_attention'
    """
    name = name.lower()
    if name == "lenet":
        return LeNet(num_classes)
    elif name == "alexnet":
        return AlexNet(num_classes)
    elif name in ("resnet", "resnet_attention", "resnet50"):
        return ResNetWithAttention(num_classes, pretrained=pretrained)
    else:
        raise ValueError(f"Unknown model: {name}. "
                         f"Choose from: lenet, alexnet, resnet_attention")


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    dummy = torch.randn(2, 3, 224, 224)

    for name in ["lenet", "alexnet", "resnet_attention"]:
        model  = get_model(name, pretrained=False)
        output = model(dummy)
        params = sum(p.numel() for p in model.parameters())
        print(f"{name:20s} | Output: {output.shape} | Params: {params:,}")

    print("\nAll models built ✓")
