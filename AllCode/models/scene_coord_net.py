import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import ResNet34_Weights, ResNet50_Weights, ResNet18_Weights


class FeaturePyramidNetwork(nn.Module):
    """特征金字塔网络"""

    def __init__(self, in_channels_list, out_channels):
        super().__init__()

        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_ch, out_channels, 1) for in_ch in in_channels_list
        ])

        self.fpn_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ) for _ in in_channels_list
        ])

    def forward(self, features):
        """
        Args:
            features: list of feature maps [c2, c3, c4, c5] 从浅到深
        Returns:
            融合后的特征图 (使用最高分辨率)
        """
        # Lateral connections
        laterals = [conv(f) for conv, f in zip(self.lateral_convs, features)]

        # Top-down pathway
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i],
                size=laterals[i - 1].shape[2:],
                mode='bilinear',
                align_corners=False
            )

        # FPN convolutions
        outputs = [conv(lat) for conv, lat in zip(self.fpn_convs, laterals)]

        return outputs


class SceneCoordinateHead(nn.Module):
    """场景坐标预测头"""

    def __init__(self, in_channels, hidden_channels=256, num_blocks=3):
        super().__init__()

        layers = []
        for i in range(num_blocks):
            layers.extend([
                nn.Conv2d(in_channels if i == 0 else hidden_channels,
                          hidden_channels, 3, padding=1),
                nn.BatchNorm2d(hidden_channels),
                nn.ReLU(inplace=True),
            ])

        self.layers = nn.Sequential(*layers)

        # 场景坐标输出 (x, y, z)
        self.coord_out = nn.Conv2d(hidden_channels, 3, 1)

        # 置信度输出
        self.conf_out = nn.Sequential(
            nn.Conv2d(hidden_channels, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, x):
        feat = self.layers(x)
        coords = self.coord_out(feat)
        confidence = torch.sigmoid(self.conf_out(feat))
        return coords, confidence


class SceneCoordinateNet(nn.Module):
    """
    场景坐标回归网络

    预测每个像素对应的3D世界坐标
    """

    BACKBONE_CONFIGS = {
        'resnet18': (ResNet18_Weights.DEFAULT, [64, 128, 256, 512]),
        'resnet34': (ResNet34_Weights.DEFAULT, [64, 128, 256, 512]),
        'resnet50': (ResNet50_Weights.DEFAULT, [256, 512, 1024, 2048]),
    }

    def __init__(
            self,
            backbone_name='resnet34',
            pretrained=True,
            fpn_channels=256,
            num_head_blocks=3,
            output_subsample=8,  # 输出相对于输入的下采样倍数
    ):
        super().__init__()

        self.output_subsample = output_subsample

        # ========== 1. Backbone ==========
        if backbone_name not in self.BACKBONE_CONFIGS:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        weights, feat_dims = self.BACKBONE_CONFIGS[backbone_name]
        backbone = getattr(models, backbone_name)(
            weights=weights if pretrained else None
        )

        # 分解backbone
        self.stem = nn.Sequential(
            backbone.conv1,  # stride 2
            backbone.bn1,
            backbone.relu,
            backbone.maxpool  # stride 2 -> 总共 1/4
        )
        self.layer1 = backbone.layer1  # 1/4
        self.layer2 = backbone.layer2  # 1/8
        self.layer3 = backbone.layer3  # 1/16
        self.layer4 = backbone.layer4  # 1/32

        # ========== 2. Feature Pyramid Network ==========
        self.fpn = FeaturePyramidNetwork(feat_dims, fpn_channels)

        # ========== 3. Scene Coordinate Head ==========
        self.head = SceneCoordinateHead(
            in_channels=fpn_channels,
            hidden_channels=fpn_channels,
            num_blocks=num_head_blocks
        )

        # ========== 4. 上采样层 (可选) ==========
        # 如果需要更高分辨率输出
        self.upsample = nn.Sequential(
            nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
            nn.BatchNorm2d(fpn_channels),
            nn.ReLU(inplace=True),
        )

        self._init_weights()

    def _init_weights(self):
        """初始化非预训练层的权重"""
        for m in [self.fpn, self.head, self.upsample]:
            for module in m.modules():
                if isinstance(module, nn.Conv2d):
                    nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.BatchNorm2d):
                    nn.init.ones_(module.weight)
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) 输入图像

        Returns:
            scene_coords: (B, 3, H/8, W/8) 场景坐标
            confidence: (B, 1, H/8, W/8) 置信度
        """
        # Backbone
        x = self.stem(x)  # 1/4
        c1 = self.layer1(x)  # 1/4
        c2 = self.layer2(c1)  # 1/8
        c3 = self.layer3(c2)  # 1/16
        c4 = self.layer4(c3)  # 1/32

        # FPN
        fpn_features = self.fpn([c1, c2, c3, c4])

        # 使用1/8分辨率的特征 (fpn_features[1])
        feat = fpn_features[1]  # 1/8
        feat = self.upsample(feat)

        # 预测场景坐标和置信度
        scene_coords, confidence = self.head(feat)

        return scene_coords, confidence

    def get_output_size(self, input_size):
        """计算输出尺寸"""
        H, W = input_size
        return H // self.output_subsample, W // self.output_subsample


# ============================================================================
# 可选: 带Transformer的增强版本
# ============================================================================

class TransformerSceneCoordNet(SceneCoordinateNet):
    """
    使用Transformer增强的场景坐标网络
    用于捕获全局上下文信息
    """

    def __init__(self, *args, num_transformer_layers=2, **kwargs):
        super().__init__(*args, **kwargs)

        # 添加Transformer层
        fpn_channels = kwargs.get('fpn_channels', 256)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=fpn_channels,
            nhead=8,
            dim_feedforward=fpn_channels * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_transformer_layers
        )

        # 位置编码
        self.pos_encoding = None  # 动态生成

    def _get_pos_encoding(self, H, W, device):
        """生成2D位置编码"""
        y = torch.arange(H, device=device).float()
        x = torch.arange(W, device=device).float()
        yy, xx = torch.meshgrid(y, x, indexing='ij')

        # 归一化到 [-1, 1]
        yy = yy / (H - 1) * 2 - 1
        xx = xx / (W - 1) * 2 - 1

        return torch.stack([xx, yy], dim=0)  # (2, H, W)

    def forward(self, x):
        # Backbone
        x = self.stem(x)
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)

        # FPN
        fpn_features = self.fpn([c1, c2, c3, c4])
        feat = fpn_features[1]  # 1/8

        B, C, H, W = feat.shape

        # Transformer
        feat_flat = feat.flatten(2).transpose(1, 2)  # (B, H*W, C)
        feat_flat = self.transformer(feat_flat)
        feat = feat_flat.transpose(1, 2).reshape(B, C, H, W)

        feat = self.upsample(feat)

        # 预测
        scene_coords, confidence = self.head(feat)

        return scene_coords, confidence