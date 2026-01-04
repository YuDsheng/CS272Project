import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import (
    ResNet18_Weights, ResNet34_Weights, ResNet50_Weights,
    ResNet101_Weights, ResNet152_Weights,
    Wide_ResNet50_2_Weights, Wide_ResNet101_2_Weights,
)


# ============================================================================
# 注意力模块
# ============================================================================

class ChannelAttention(nn.Module):
    """通道注意力模块"""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False)
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        attention = torch.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * attention


class SpatialAttention(nn.Module):
    """空间注意力模块"""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm2d(1)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attention = torch.sigmoid(self.bn(self.conv(torch.cat([avg_out, max_out], dim=1))))
        return x * attention


class CBAM(nn.Module):
    """CBAM: Convolutional Block Attention Module"""

    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class CoordAttention(nn.Module):
    """Coordinate Attention - 捕获长距离依赖和精确位置信息"""

    def __init__(self, channels, reduction=32):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mid_channels = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mid_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act = nn.ReLU(inplace=True)

        self.conv_h = nn.Conv2d(mid_channels, channels, 1, bias=False)
        self.conv_w = nn.Conv2d(mid_channels, channels, 1, bias=False)

    def forward(self, x):
        b, c, h, w = x.size()

        x_h = self.pool_h(x)  # (B, C, H, 1)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)  # (B, C, W, 1)

        y = torch.cat([x_h, x_w], dim=2)  # (B, C, H+W, 1)
        y = self.act(self.bn1(self.conv1(y)))

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = torch.sigmoid(self.conv_h(x_h))
        a_w = torch.sigmoid(self.conv_w(x_w))

        return x * a_h * a_w


# ============================================================================
# 多尺度特征融合模块
# ============================================================================

class FeaturePyramidFusion(nn.Module):
    """特征金字塔融合模块"""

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

        # 融合所有尺度
        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels * len(in_channels_list), out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, features):
        # features: [c2, c3, c4] 从小到大
        laterals = [conv(f) for conv, f in zip(self.lateral_convs, features)]

        # Top-down pathway
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[2:],
                mode='bilinear', align_corners=False
            )

        # Apply FPN convs
        fpn_outs = [conv(lat) for conv, lat in zip(self.fpn_convs, laterals)]

        # Resize all to smallest size and concatenate
        target_size = fpn_outs[-1].shape[2:]
        aligned = [F.interpolate(f, size=target_size, mode='bilinear', align_corners=False)
                   for f in fpn_outs]

        return self.fusion(torch.cat(aligned, dim=1))


class AdaptiveFeatureFusion(nn.Module):
    """自适应特征融合 - 学习每个尺度的权重"""

    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, out_channels, 1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ) for in_ch in in_channels_list
        ])

        # 学习每个尺度的权重
        self.weight_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(out_channels * len(in_channels_list), len(in_channels_list)),
            nn.Softmax(dim=1)
        )

    def forward(self, features):
        target_size = features[-1].shape[2:]
        aligned = []

        for conv, feat in zip(self.convs, features):
            aligned.append(F.interpolate(
                conv(feat), size=target_size,
                mode='bilinear', align_corners=False
            ))

        # 计算自适应权重
        concat = torch.cat(aligned, dim=1)
        weights = self.weight_net(concat)  # (B, num_scales)

        # 加权融合
        out = sum(w.view(-1, 1, 1, 1) * f for w, f in zip(weights.t(), aligned))
        return out


# ============================================================================
# 改进的回归头
# ============================================================================

class MLPHead(nn.Module):
    """改进的MLP回归头，带残差连接和层归一化"""

    def __init__(self, in_dim, hidden_dims, out_dim, dropout_p=0.5, use_residual=True):
        super().__init__()
        self.use_residual = use_residual

        layers = []
        prev_dim = in_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout_p))
            prev_dim = hidden_dim

        self.layers = nn.Sequential(*layers)
        self.out = nn.Linear(prev_dim, out_dim)

        # 残差连接的投影层
        if use_residual and in_dim != hidden_dims[-1]:
            self.residual_proj = nn.Linear(in_dim, hidden_dims[-1])
        else:
            self.residual_proj = None

    def forward(self, x):
        identity = x
        out = self.layers(x)

        if self.use_residual:
            if self.residual_proj is not None:
                identity = self.residual_proj(identity)
            out = out + identity

        return self.out(out)


class TransformerHead(nn.Module):
    """Transformer风格的回归头"""

    def __init__(self, in_dim, out_dim, num_heads=8, num_layers=2, dropout_p=0.5):
        super().__init__()

        self.pos_embedding = nn.Parameter(torch.randn(1, 1, in_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=in_dim,
            nhead=num_heads,
            dim_feedforward=in_dim * 4,
            dropout=dropout_p,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim)
        )

    def forward(self, x):
        # x: (B, dim)
        x = x.unsqueeze(1) + self.pos_embedding  # (B, 1, dim)
        x = self.transformer(x)
        x = x.squeeze(1)  # (B, dim)
        return self.head(x)


# ============================================================================
# 旋转表示模块
# ============================================================================

class Rotation6DHead(nn.Module):
    """
    6D旋转表示 - 比四元数更稳定，避免万向锁问题
    Reference: "On the Continuity of Rotation Representations in Neural Networks"
    """

    def __init__(self, in_dim, hidden_dims, dropout_p=0.5):
        super().__init__()
        self.mlp = MLPHead(in_dim, hidden_dims, 6, dropout_p)

    def forward(self, x):
        # 预测6D表示 (旋转矩阵的前两列)
        raw = self.mlp(x)  # (B, 6)
        return self.compute_rotation_matrix_from_6d(raw)

    @staticmethod
    def compute_rotation_matrix_from_6d(d6):
        """将6D表示转换为3x3旋转矩阵"""
        a1, a2 = d6[..., :3], d6[..., 3:6]

        b1 = F.normalize(a1, dim=-1)
        b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
        b2 = F.normalize(b2, dim=-1)
        b3 = torch.cross(b1, b2, dim=-1)

        return torch.stack([b1, b2, b3], dim=-1)  # (B, 3, 3)

    @staticmethod
    def rotation_matrix_to_quaternion(rot_mat):
        """将旋转矩阵转换为四元数 [w, x, y, z]"""
        batch_size = rot_mat.shape[0]
        m00, m01, m02 = rot_mat[:, 0, 0], rot_mat[:, 0, 1], rot_mat[:, 0, 2]
        m10, m11, m12 = rot_mat[:, 1, 0], rot_mat[:, 1, 1], rot_mat[:, 1, 2]
        m20, m21, m22 = rot_mat[:, 2, 0], rot_mat[:, 2, 1], rot_mat[:, 2, 2]

        trace = m00 + m11 + m22

        quat = torch.zeros((batch_size, 4), device=rot_mat.device, dtype=rot_mat.dtype)

        # 使用数值稳定的方法
        s = torch.sqrt(torch.clamp(trace + 1.0, min=1e-10)) * 2
        quat[:, 0] = 0.25 * s
        quat[:, 1] = (m21 - m12) / s
        quat[:, 2] = (m02 - m20) / s
        quat[:, 3] = (m10 - m01) / s

        return F.normalize(quat, dim=-1)


# ============================================================================
# 增强版 PoseNet
# ============================================================================

class EnhancedPoseNet(nn.Module):
    """
    增强版PoseNet，包含以下改进:
    1. CBAM/CoordAttention 注意力机制
    2. 多尺度特征融合 (FPN)
    3. 改进的回归头 (MLP/Transformer)
    4. 6D旋转表示
    5. 可选的不确定性估计
    """

    BACKBONE_CONFIGS = {
        'resnet18': (ResNet18_Weights.DEFAULT, [64, 128, 256, 512]),
        'resnet34': (ResNet34_Weights.DEFAULT, [64, 128, 256, 512]),
        'resnet50': (ResNet50_Weights.DEFAULT, [256, 512, 1024, 2048]),
        'resnet101': (ResNet101_Weights.DEFAULT, [256, 512, 1024, 2048]),
        'resnet152': (ResNet152_Weights.DEFAULT, [256, 512, 1024, 2048]),
        'wide_resnet50_2': (Wide_ResNet50_2_Weights.DEFAULT, [256, 512, 1024, 2048]),
        'wide_resnet101_2': (Wide_ResNet101_2_Weights.DEFAULT, [256, 512, 1024, 2048]),
    }

    def __init__(
            self,
            backbone_name: str = 'resnet34',
            pretrained: bool = True,
            dropout_p: float = 0.5,
            # 新增配置选项
            attention_type: str = 'cbam',  # 'cbam', 'coord', 'none'
            use_multiscale: bool = True,
            fusion_type: str = 'fpn',  # 'fpn', 'adaptive'
            rotation_type: str = '6d',  # '6d', 'quaternion'
            head_type: str = 'mlp',  # 'mlp', 'transformer'
            predict_uncertainty: bool = False,
    ):
        super().__init__()

        self.attention_type = attention_type
        self.use_multiscale = use_multiscale
        self.rotation_type = rotation_type
        self.predict_uncertainty = predict_uncertainty

        # ========== 1. Backbone ==========
        if backbone_name not in self.BACKBONE_CONFIGS:
            raise ValueError(f"Backbone {backbone_name} not supported.")

        weights, feat_dims = self.BACKBONE_CONFIGS[backbone_name]
        base_model = getattr(models, backbone_name)(
            weights=weights if pretrained else None
        )

        # 分解backbone为多个stage
        self.stem = nn.Sequential(
            base_model.conv1, base_model.bn1, base_model.relu, base_model.maxpool
        )
        self.layer1 = base_model.layer1  # feat_dims[0]
        self.layer2 = base_model.layer2  # feat_dims[1]
        self.layer3 = base_model.layer3  # feat_dims[2]
        self.layer4 = base_model.layer4  # feat_dims[3]

        self.avgpool = nn.AdaptiveAvgPool2d(1)

        # ========== 2. 注意力模块 ==========
        if attention_type == 'cbam':
            self.attention2 = CBAM(feat_dims[1]) if use_multiscale else nn.Identity()
            self.attention3 = CBAM(feat_dims[2]) if use_multiscale else nn.Identity()
            self.attention4 = CBAM(feat_dims[3])
        elif attention_type == 'coord':
            self.attention2 = CoordAttention(feat_dims[1]) if use_multiscale else nn.Identity()
            self.attention3 = CoordAttention(feat_dims[2]) if use_multiscale else nn.Identity()
            self.attention4 = CoordAttention(feat_dims[3])
        else:
            self.attention2 = nn.Identity()
            self.attention3 = nn.Identity()
            self.attention4 = nn.Identity()

        # ========== 3. 多尺度特征融合 ==========
        if use_multiscale:
            if fusion_type == 'fpn':
                self.fusion = FeaturePyramidFusion(feat_dims[1:], feat_dims[3])
            else:
                self.fusion = AdaptiveFeatureFusion(feat_dims[1:], feat_dims[3])
        else:
            self.fusion = None

        final_dim = feat_dims[3]

        # ========== 4. 全局特征增强 ==========
        self.global_context = nn.Sequential(
            nn.Linear(final_dim, final_dim),
            nn.LayerNorm(final_dim),
            nn.GELU(),
            nn.Dropout(dropout_p)
        )

        # ========== 5. 位置回归头 ==========
        if head_type == 'transformer':
            self.pos_head = TransformerHead(final_dim, 3, dropout_p=dropout_p)
        else:
            self.pos_head = MLPHead(final_dim, [1024, 512], 3, dropout_p)

        # ========== 6. 旋转回归头 ==========
        if rotation_type == '6d':
            self.rot_head = Rotation6DHead(final_dim, [1024, 512], dropout_p)
        else:
            if head_type == 'transformer':
                self.rot_head = TransformerHead(final_dim, 4, dropout_p=dropout_p)
            else:
                self.rot_head = MLPHead(final_dim, [1024, 512], 4, dropout_p)

        # ========== 7. 不确定性预测头 (可选) ==========
        if predict_uncertainty:
            self.pos_var_head = MLPHead(final_dim, [512, 256], 3, dropout_p)
            self.rot_var_head = MLPHead(final_dim, [512, 256], 4, dropout_p)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) 输入图像

        Returns:
            pos: (B, 3) 位置预测
            rot: (B, 3, 3) 或 (B, 4) 旋转预测
            pos_var: (B, 3) 位置不确定性 (如果启用)
            rot_var: (B, 4) 旋转不确定性 (如果启用)
        """
        # ========== 特征提取 ==========
        x = self.stem(x)
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)

        # ========== 注意力增强 ==========
        c2 = self.attention2(c2)
        c3 = self.attention3(c3)
        c4 = self.attention4(c4)

        # ========== 特征融合 ==========
        if self.use_multiscale and self.fusion is not None:
            feat = self.fusion([c2, c3, c4])
        else:
            feat = c4

        # ========== 全局特征 ==========
        feat = self.avgpool(feat).flatten(1)
        feat = self.global_context(feat)

        # ========== 位姿预测 ==========
        pos = self.pos_head(feat)

        if self.rotation_type == '6d':
            rot = self.rot_head(feat)  # (B, 3, 3) 旋转矩阵
        else:
            rot = F.normalize(self.rot_head(feat), dim=-1)  # (B, 4) 四元数

        # ========== 不确定性预测 ==========
        if self.predict_uncertainty:
            pos_var = self.pos_var_head(feat)  # log variance
            rot_var = self.rot_var_head(feat)
            return pos, rot, pos_var, rot_var

        return pos, rot

    def get_quaternion(self, rot):
        """将旋转表示统一转换为四元数"""
        if self.rotation_type == '6d':
            return Rotation6DHead.rotation_matrix_to_quaternion(rot)
        return rot


# ============================================================================
# 损失函数
# ============================================================================

class PoseLoss(nn.Module):
    """
    位姿估计损失函数
    支持:
    - 学习权重平衡位置和旋转损失
    - 不确定性加权损失
    - 几何一致性正则化
    """

    def __init__(
            self,
            learn_weights: bool = True,
            use_uncertainty: bool = False,
            rotation_type: str = '6d',
            pos_weight: float = 1.0,
            rot_weight: float = 1.0,
    ):
        super().__init__()
        self.use_uncertainty = use_uncertainty
        self.rotation_type = rotation_type

        if learn_weights:
            # 可学习的损失权重 (log scale)
            self.log_pos_weight = nn.Parameter(torch.tensor(0.0))
            self.log_rot_weight = nn.Parameter(torch.tensor(-3.0))
        else:
            self.register_buffer('log_pos_weight', torch.log(torch.tensor(pos_weight)))
            self.register_buffer('log_rot_weight', torch.log(torch.tensor(rot_weight)))

    def forward(self, pred_pos, pred_rot, gt_pos, gt_rot,
                pred_pos_var=None, pred_rot_var=None):
        """
        Args:
            pred_pos: (B, 3) 预测位置
            pred_rot: (B, 3, 3) 或 (B, 4) 预测旋转
            gt_pos: (B, 3) 真值位置
            gt_rot: (B, 4) 真值四元数
            pred_pos_var: (B, 3) 位置log方差 (可选)
            pred_rot_var: (B, 4) 旋转log方差 (可选)
        """
        # 位置损失
        if self.use_uncertainty and pred_pos_var is not None:
            pos_loss = (torch.exp(-pred_pos_var) * (pred_pos - gt_pos) ** 2 +
                        pred_pos_var).mean()
        else:
            pos_loss = F.mse_loss(pred_pos, gt_pos)

        # 旋转损失
        if self.rotation_type == '6d':
            # 将真值四元数转换为旋转矩阵
            gt_rot_mat = self.quaternion_to_rotation_matrix(gt_rot)
            rot_loss = F.mse_loss(pred_rot, gt_rot_mat)
        else:
            # 四元数损失 (考虑q和-q等价)
            rot_loss = 1 - torch.abs((pred_rot * gt_rot).sum(dim=-1)).mean()

        # 加权组合
        pos_weight = torch.exp(-self.log_pos_weight)
        rot_weight = torch.exp(-self.log_rot_weight)

        total_loss = (pos_weight * pos_loss + self.log_pos_weight +
                      rot_weight * rot_loss + self.log_rot_weight)

        return {
            'total': total_loss,
            'pos': pos_loss,
            'rot': rot_loss,
            'pos_weight': pos_weight.item(),
            'rot_weight': rot_weight.item(),
        }

    @staticmethod
    def quaternion_to_rotation_matrix(q):
        """四元数转旋转矩阵 [w, x, y, z] -> (B, 3, 3)"""
        q = F.normalize(q, dim=-1)
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

        rot = torch.stack([
            1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w,
            2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w,
            2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y
        ], dim=-1).reshape(-1, 3, 3)

        return rot


# ============================================================================
# 使用示例
# ============================================================================

def create_model(config: dict = None):
    """创建模型的工厂函数"""
    default_config = {
        'backbone_name': 'resnet34',
        'pretrained': True,
        'dropout_p': 0.5,
        'attention_type': 'cbam',  # 'cbam', 'coord', 'none'
        'use_multiscale': True,
        'fusion_type': 'fpn',  # 'fpn', 'adaptive'
        'rotation_type': '6d',  # '6d', 'quaternion'
        'head_type': 'mlp',  # 'mlp', 'transformer'
        'predict_uncertainty': False,
    }

    if config:
        default_config.update(config)

    return EnhancedPoseNet(**default_config)


if __name__ == '__main__':
    # 测试代码
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 创建模型
    model = create_model({
        'backbone_name': 'resnet34',
        'attention_type': 'cbam',
        'use_multiscale': True,
        'rotation_type': '6d',
        'predict_uncertainty': True,
    }).to(device)

    # 测试前向传播
    x = torch.randn(4, 3, 224, 224).to(device)

    if model.predict_uncertainty:
        pos, rot, pos_var, rot_var = model(x)
        print(f"Position: {pos.shape}")  # (4, 3)
        print(f"Rotation: {rot.shape}")  # (4, 3, 3)
        print(f"Pos Uncertainty: {pos_var.shape}")  # (4, 3)
        print(f"Rot Uncertainty: {rot_var.shape}")  # (4, 4)
    else:
        pos, rot = model(x)
        print(f"Position: {pos.shape}")
        print(f"Rotation: {rot.shape}")

    # 参数量统计
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")