import torch
import torch.nn as nn
import torch.nn.functional as F


class SceneCoordinateLoss(nn.Module):
    """
    场景坐标回归损失函数

    包含:
    1. 坐标回归损失 (L1/Huber)
    2. 重投影损失 (可选)
    3. 置信度监督损失
    """

    def __init__(
            self,
            coord_loss_type='huber',
            huber_delta=0.5,
            reprojection_weight=0.1,
            confidence_weight=0.01,
            invalid_coord_weight=0.01,
    ):
        super().__init__()

        self.coord_loss_type = coord_loss_type
        self.huber_delta = huber_delta
        self.reprojection_weight = reprojection_weight
        self.confidence_weight = confidence_weight
        self.invalid_coord_weight = invalid_coord_weight

    def forward(
            self,
            pred_coords,  # (B, 3, H, W) 预测的场景坐标
            gt_coords,  # (B, 3, H, W) 真值场景坐标
            pred_confidence,  # (B, 1, H, W) 预测的置信度
            valid_mask,  # (B, 1, H, W) 有效点mask
            intrinsics=None,  # (B, 3, 3) 内参（用于重投影损失）
            gt_pose=None,  # (B, 4, 4) 真值位姿（用于重投影损失）
    ):
        B, C, H, W = pred_coords.shape

        # 确保mask是float类型
        valid_mask = valid_mask.float()
        num_valid = valid_mask.sum().clamp(min=1.0)

        # ========== 1. 坐标回归损失 ==========
        if self.coord_loss_type == 'huber':
            coord_diff = pred_coords - gt_coords
            coord_loss = F.smooth_l1_loss(
                pred_coords * valid_mask,
                gt_coords * valid_mask,
                beta=self.huber_delta,
                reduction='sum'
            ) / num_valid
        else:  # L1
            coord_loss = (torch.abs(pred_coords - gt_coords) * valid_mask).sum() / num_valid

        # ========== 2. 重投影损失 (可选) ==========
        reproj_loss = torch.tensor(0.0, device=pred_coords.device)

        if self.reprojection_weight > 0 and gt_pose is not None and intrinsics is not None:
            reproj_loss = self._compute_reprojection_loss(
                pred_coords, gt_pose, intrinsics, valid_mask
            )

        # ========== 3. 置信度损失 ==========
        # 预测误差越小，置信度应该越高
        with torch.no_grad():
            coord_error = torch.norm(pred_coords - gt_coords, dim=1, keepdim=True)  # (B, 1, H, W)
            # 使用指数衰减作为目标置信度
            target_confidence = torch.exp(-coord_error / 0.1)
            target_confidence = target_confidence * valid_mask

        confidence_loss = F.binary_cross_entropy(
            pred_confidence * valid_mask,
            target_confidence,
            reduction='sum'
        ) / num_valid

        # ========== 4. 无效区域正则化 ==========
        # 鼓励无效区域的置信度为0
        invalid_mask = 1.0 - valid_mask
        num_invalid = invalid_mask.sum().clamp(min=1.0)
        invalid_conf_loss = (pred_confidence * invalid_mask).sum() / num_invalid

        # ========== 总损失 ==========
        total_loss = (
                coord_loss +
                self.reprojection_weight * reproj_loss +
                self.confidence_weight * confidence_loss +
                self.invalid_coord_weight * invalid_conf_loss
        )

        return {
            'total': total_loss,
            'coord': coord_loss,
            'reproj': reproj_loss,
            'confidence': confidence_loss,
            'invalid_conf': invalid_conf_loss,
        }

    def _compute_reprojection_loss(self, pred_coords, gt_pose, intrinsics, valid_mask):
        """
        计算重投影损失

        使用预测的3D坐标和真值位姿，计算重投影误差
        """
        B, C, H, W = pred_coords.shape
        device = pred_coords.device

        # 生成像素坐标网格
        v, u = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing='ij'
        )

        # 尺度因子（场景坐标输出分辨率 -> 原始图像分辨率）
        # 假设原始图像是 480x640，输出是 60x80
        scale_factor = 8  # 可以作为参数传入
        u = u * scale_factor + scale_factor / 2
        v = v * scale_factor + scale_factor / 2

        # 展开坐标
        pred_coords_flat = pred_coords.view(B, 3, -1)  # (B, 3, H*W)

        # 世界坐标 -> 相机坐标
        # pose 是相机到世界变换，需要求逆
        R = gt_pose[:, :3, :3]  # (B, 3, 3)
        t = gt_pose[:, :3, 3:4]  # (B, 3, 1)

        # 使用逆变换: cam = R^T @ (world - t) = R^T @ world - R^T @ t
        R_inv = R.transpose(1, 2)  # (B, 3, 3)
        t_inv = -torch.bmm(R_inv, t)  # (B, 3, 1)

        cam_coords = torch.bmm(R_inv, pred_coords_flat) + t_inv  # (B, 3, H*W)

        # 相机坐标 -> 像素坐标
        fx = intrinsics[:, 0, 0].view(B, 1)  # (B, 1)
        fy = intrinsics[:, 1, 1].view(B, 1)
        cx = intrinsics[:, 0, 2].view(B, 1)
        cy = intrinsics[:, 1, 2].view(B, 1)

        z = cam_coords[:, 2:3, :].clamp(min=0.1)  # (B, 1, H*W)
        proj_u = fx.unsqueeze(-1) * cam_coords[:, 0:1, :] / z + cx.unsqueeze(-1)
        proj_v = fy.unsqueeze(-1) * cam_coords[:, 1:2, :] / z + cy.unsqueeze(-1)

        # 真值像素坐标
        gt_u = u.view(1, 1, -1).expand(B, -1, -1)  # (B, 1, H*W)
        gt_v = v.view(1, 1, -1).expand(B, -1, -1)

        # 计算重投影误差
        reproj_error = torch.sqrt(
            (proj_u - gt_u) ** 2 + (proj_v - gt_v) ** 2 + 1e-8
        )  # (B, 1, H*W)

        # 应用有效mask
        valid_flat = valid_mask.view(B, 1, -1)
        num_valid = valid_flat.sum().clamp(min=1.0)

        # Huber loss on reprojection error
        reproj_loss = F.smooth_l1_loss(
            reproj_error * valid_flat,
            torch.zeros_like(reproj_error),
            beta=10.0,  # 10像素
            reduction='sum'
        ) / num_valid

        return reproj_loss


class AdaptiveSceneCoordinateLoss(SceneCoordinateLoss):
    """
    自适应权重的场景坐标损失

    自动学习各损失项的权重
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # 可学习的损失权重 (log scale)
        self.log_sigma_coord = nn.Parameter(torch.tensor(0.0))
        self.log_sigma_reproj = nn.Parameter(torch.tensor(0.0))
        self.log_sigma_conf = nn.Parameter(torch.tensor(0.0))

    def forward(self, *args, **kwargs):
        loss_dict = super().forward(*args, **kwargs)

        # 使用不确定性加权
        weighted_coord = torch.exp(-self.log_sigma_coord) * loss_dict['coord'] + self.log_sigma_coord
        weighted_reproj = torch.exp(-self.log_sigma_reproj) * loss_dict['reproj'] + self.log_sigma_reproj
        weighted_conf = torch.exp(-self.log_sigma_conf) * loss_dict['confidence'] + self.log_sigma_conf

        loss_dict['total'] = weighted_coord + weighted_reproj + weighted_conf + loss_dict['invalid_conf']

        # 添加权重信息
        loss_dict['w_coord'] = torch.exp(-self.log_sigma_coord).item()
        loss_dict['w_reproj'] = torch.exp(-self.log_sigma_reproj).item()
        loss_dict['w_conf'] = torch.exp(-self.log_sigma_conf).item()

        return loss_dict