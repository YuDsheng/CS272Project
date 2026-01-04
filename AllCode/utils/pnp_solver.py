import numpy as np
import cv2
import torch
from scipy.spatial.transform import Rotation as R


class PnPSolver:
    """
    PnP + RANSAC 位姿求解器

    从2D-3D对应关系求解相机位姿
    """

    def __init__(
            self,
            intrinsics,
            reprojection_threshold=5.0,
            num_iterations=1000,
            min_inliers=100,
            subsample=8,
    ):
        """
        Args:
            intrinsics: (3, 3) 相机内参矩阵
            reprojection_threshold: RANSAC内点阈值（像素）
            num_iterations: RANSAC迭代次数
            min_inliers: 最小内点数
            subsample: 场景坐标相对于输入图像的下采样倍数
        """
        if isinstance(intrinsics, torch.Tensor):
            intrinsics = intrinsics.cpu().numpy()

        self.intrinsics = intrinsics.astype(np.float64)
        self.reprojection_threshold = reprojection_threshold
        self.num_iterations = num_iterations
        self.min_inliers = min_inliers
        self.subsample = subsample

    def solve(self, scene_coords, confidence=None, max_points=10000):
        """
        求解相机位姿

        Args:
            scene_coords: (3, H, W) 预测的场景坐标
            confidence: (1, H, W) 置信度图（可选）
            max_points: 最大采样点数

        Returns:
            success: 是否成功
            pose: (4, 4) 位姿矩阵（世界到相机），失败返回None
            info: 附加信息字典
        """
        if isinstance(scene_coords, torch.Tensor):
            scene_coords = scene_coords.cpu().numpy()
        if confidence is not None and isinstance(confidence, torch.Tensor):
            confidence = confidence.cpu().numpy()

        C, H, W = scene_coords.shape

        # 生成2D像素坐标网格（原始图像分辨率）
        u = np.arange(W) * self.subsample + self.subsample / 2
        v = np.arange(H) * self.subsample + self.subsample / 2
        uu, vv = np.meshgrid(u, v)

        # 展平
        points_2d = np.stack([uu.flatten(), vv.flatten()], axis=1)
        points_3d = scene_coords.reshape(3, -1).T

        # 过滤无效点
        valid_mask = np.all(np.isfinite(points_3d), axis=1)
        valid_mask &= np.all(np.abs(points_3d) < 100, axis=1)  # 过滤异常值

        if confidence is not None:
            conf_flat = confidence.flatten()
            valid_mask &= (conf_flat > 0.1)

        points_2d = points_2d[valid_mask].astype(np.float64)
        points_3d = points_3d[valid_mask].astype(np.float64)

        if len(points_2d) < 4:
            return False, None, {'num_inliers': 0, 'reason': 'too_few_points'}

        # 随机采样以加速
        if len(points_2d) > max_points:
            indices = np.random.choice(len(points_2d), max_points, replace=False)
            points_2d = points_2d[indices]
            points_3d = points_3d[indices]

        # PnP + RANSAC
        try:
            success, rvec, tvec, inliers = cv2.solvePnPRansac(
                points_3d,
                points_2d,
                self.intrinsics,
                None,
                iterationsCount=self.num_iterations,
                reprojectionError=self.reprojection_threshold,
                flags=cv2.SOLVEPNP_P3P
            )

            if not success or inliers is None or len(inliers) < self.min_inliers:
                return False, None, {
                    'num_inliers': len(inliers) if inliers is not None else 0,
                    'reason': 'ransac_failed'
                }

            # 使用所有内点进行精化
            inlier_indices = inliers.flatten()
            success, rvec, tvec = cv2.solvePnP(
                points_3d[inlier_indices],
                points_2d[inlier_indices],
                self.intrinsics,
                None,
                rvec=rvec,
                tvec=tvec,
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE
            )

            if not success:
                return False, None, {'num_inliers': len(inliers), 'reason': 'refinement_failed'}

            # 构建位姿矩阵
            pose = self._rvec_tvec_to_pose(rvec.flatten(), tvec.flatten())

            return True, pose, {
                'num_inliers': len(inliers),
                'rvec': rvec.flatten(),
                'tvec': tvec.flatten(),
            }

        except Exception as e:
            return False, None, {'num_inliers': 0, 'reason': str(e)}

    def _rvec_tvec_to_pose(self, rvec, tvec):
        """
        将旋转向量和平移向量转换为4x4位姿矩阵

        注意：OpenCV的solvePnP返回的是世界到相机的变换
        """
        R_mat, _ = cv2.Rodrigues(rvec)
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = R_mat
        pose[:3, 3] = tvec
        return pose

    def pose_to_camera_center(self, pose):
        """从位姿矩阵提取相机中心（世界坐标）"""
        R_mat = pose[:3, :3]
        t = pose[:3, 3]
        camera_center = -R_mat.T @ t
        return camera_center

    def invert_pose(self, pose):
        """求位姿矩阵的逆（世界到相机 <-> 相机到世界）"""
        R_mat = pose[:3, :3]
        t = pose[:3, 3]

        inv_pose = np.eye(4, dtype=pose.dtype)
        inv_pose[:3, :3] = R_mat.T
        inv_pose[:3, 3] = -R_mat.T @ t

        return inv_pose


class BatchPnPSolver:
    """批量PnP求解器"""

    def __init__(self, intrinsics, **kwargs):
        self.solver = PnPSolver(intrinsics, **kwargs)

    def solve_batch(self, scene_coords_batch, confidence_batch=None):
        """
        批量求解位姿

        Args:
            scene_coords_batch: (B, 3, H, W)
            confidence_batch: (B, 1, H, W) 可选

        Returns:
            poses: list of (4, 4) 位姿矩阵
            infos: list of info字典
        """
        B = scene_coords_batch.shape[0]
        poses = []
        infos = []

        for i in range(B):
            sc = scene_coords_batch[i]
            conf = confidence_batch[i] if confidence_batch is not None else None

            success, pose, info = self.solver.solve(sc, conf)

            if success:
                poses.append(pose)
            else:
                poses.append(None)
            infos.append(info)

        return poses, infos