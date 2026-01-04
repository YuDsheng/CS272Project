import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import cv2
from scipy.spatial.transform import Rotation as R
import torchvision.transforms as transforms


class SevenScenesSceneCoordDataset(Dataset):
    """
    7-Scenes 场景坐标数据集

    返回:
    - RGB图像
    - 场景坐标真值 (从深度图生成)
    - 有效点mask
    - 位姿
    """

    # 7-Scenes 官方训练/测试划分
    TRAIN_SEQS = {
        'chess': ['seq-01', 'seq-02', 'seq-04', 'seq-06'],
        'fire': ['seq-01', 'seq-02'],
        'heads': ['seq-02'],
        'office': ['seq-01', 'seq-03', 'seq-04', 'seq-05', 'seq-08', 'seq-10'],
        'pumpkin': ['seq-02', 'seq-03', 'seq-06', 'seq-08'],
        'redkitchen': ['seq-01', 'seq-02', 'seq-05', 'seq-07', 'seq-08', 'seq-11', 'seq-13'],
        'stairs': ['seq-01', 'seq-02', 'seq-03', 'seq-05']
    }

    TEST_SEQS = {
        'chess': ['seq-03', 'seq-05'],
        'fire': ['seq-03', 'seq-04'],
        'heads': ['seq-01'],
        'office': ['seq-02', 'seq-06', 'seq-07', 'seq-09'],
        'pumpkin': ['seq-01', 'seq-07'],
        'redkitchen': ['seq-03', 'seq-04', 'seq-06', 'seq-12', 'seq-14'],
        'stairs': ['seq-04', 'seq-06']
    }

    def __init__(
            self,
            root_dir,
            scene,
            mode='train',
            image_size=(480, 640),  # 输入图像尺寸 (H, W)
            output_size=(60, 80),  # 场景坐标输出尺寸 (H, W)
            augment=True,
            depth_scale=1000.0,  # 深度图缩放因子 (mm -> m)
            max_depth=10.0,  # 最大有效深度 (米)
            min_depth=0.1,  # 最小有效深度 (米)
    ):
        super().__init__()

        self.root_dir = root_dir
        self.scene = scene
        self.mode = mode
        self.image_size = image_size
        self.output_size = output_size
        self.augment = augment and (mode == 'train')
        self.depth_scale = depth_scale
        self.max_depth = max_depth
        self.min_depth = min_depth

        # 7-Scenes 深度相机内参 (官方提供)
        # Principle point (320, 240), Focal length (585, 585)
        self.intrinsics = np.array([
            [585.0, 0.0, 320.0],
            [0.0, 585.0, 240.0],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)

        # 根据图像缩放调整内参
        self.scaled_intrinsics = self._scale_intrinsics(
            self.intrinsics,
            original_size=(480, 640),
            target_size=image_size
        )

        # 加载样本列表
        self.samples = self._load_samples()

        # 图像变换
        self.transform = self._get_transform()

        print(f"[7-Scenes SC] {scene.upper()} ({mode}): Loaded {len(self.samples)} frames")

    def _scale_intrinsics(self, intrinsics, original_size, target_size):
        """根据图像缩放调整内参"""
        scale_y = target_size[0] / original_size[0]
        scale_x = target_size[1] / original_size[1]

        scaled = intrinsics.copy()
        scaled[0, 0] *= scale_x  # fx
        scaled[1, 1] *= scale_y  # fy
        scaled[0, 2] *= scale_x  # cx
        scaled[1, 2] *= scale_y  # cy

        return scaled

    def _load_samples(self):
        """加载样本列表"""
        if self.mode == 'train':
            sequences = self.TRAIN_SEQS.get(self.scene, [])
        else:
            sequences = self.TEST_SEQS.get(self.scene, [])

        samples = []
        scene_dir = os.path.join(self.root_dir, self.scene)

        for seq in sequences:
            # 处理可能的目录结构差异
            seq_dir = os.path.join(scene_dir, seq)
            if os.path.exists(os.path.join(seq_dir, seq)):
                seq_dir = os.path.join(seq_dir, seq)

            if not os.path.exists(seq_dir):
                print(f"Warning: Sequence directory not found: {seq_dir}")
                continue

            # 查找color图像
            color_files = sorted(glob.glob(os.path.join(seq_dir, '*.color.png')))

            for color_path in color_files:
                depth_path = color_path.replace('.color.png', '.depth.png')
                pose_path = color_path.replace('.color.png', '.pose.txt')

                if os.path.exists(depth_path) and os.path.exists(pose_path):
                    samples.append({
                        'color': color_path,
                        'depth': depth_path,
                        'pose': pose_path,
                    })

        return samples

    def _get_transform(self):
        """获取图像变换"""
        if self.augment:
            return transforms.Compose([
                transforms.Resize(self.image_size),
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2,
                    hue=0.1
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
            ])
        else:
            return transforms.Compose([
                transforms.Resize(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
            ])

    def _load_depth(self, depth_path):
        """加载深度图"""
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise ValueError(f"Failed to load depth: {depth_path}")

        # 转换为米
        depth = depth.astype(np.float32) / self.depth_scale

        return depth

    def _load_pose(self, pose_path):
        """加载位姿矩阵"""
        pose = np.loadtxt(pose_path).astype(np.float32)
        return pose  # 4x4 矩阵

    def _depth_to_scene_coords(self, depth, pose):
        """
        将深度图转换为场景坐标

        Args:
            depth: (H, W) 深度图，单位：米
            pose: (4, 4) 相机位姿（相机到世界变换）

        Returns:
            scene_coords: (3, H_out, W_out) 世界坐标
            valid_mask: (1, H_out, W_out) 有效点mask
        """
        H_in, W_in = depth.shape
        H_out, W_out = self.output_size

        # 下采样深度图到输出尺寸
        depth_resized = cv2.resize(
            depth,
            (W_out, H_out),
            interpolation=cv2.INTER_NEAREST
        )

        # 计算像素坐标（对应原始图像尺寸）
        # 每个输出像素对应输入图像中心位置
        scale_x = self.image_size[1] / W_out
        scale_y = self.image_size[0] / H_out

        u = (np.arange(W_out) + 0.5) * scale_x
        v = (np.arange(H_out) + 0.5) * scale_y
        uu, vv = np.meshgrid(u, v)

        # 使用缩放后的内参
        fx = self.scaled_intrinsics[0, 0]
        fy = self.scaled_intrinsics[1, 1]
        cx = self.scaled_intrinsics[0, 2]
        cy = self.scaled_intrinsics[1, 2]

        # 反投影到相机坐标系
        z = depth_resized
        x = (uu - cx) * z / fx
        y = (vv - cy) * z / fy

        # 相机坐标 (3, H, W)
        cam_coords = np.stack([x, y, z], axis=0)

        # 转换到世界坐标系
        R_mat = pose[:3, :3]
        t_vec = pose[:3, 3]

        cam_coords_flat = cam_coords.reshape(3, -1)  # (3, H*W)
        world_coords_flat = R_mat @ cam_coords_flat + t_vec[:, None]
        world_coords = world_coords_flat.reshape(3, H_out, W_out)

        # 有效点mask
        valid = (depth_resized > self.min_depth) & (depth_resized < self.max_depth)
        valid_mask = valid[None, :, :].astype(np.float32)

        return world_coords.astype(np.float32), valid_mask

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 1. 加载RGB图像
        img = Image.open(sample['color']).convert('RGB')
        img = self.transform(img)

        # 2. 加载深度图
        depth = self._load_depth(sample['depth'])

        # 调整深度图尺寸以匹配图像尺寸
        depth = cv2.resize(depth, (self.image_size[1], self.image_size[0]),
                           interpolation=cv2.INTER_NEAREST)

        # 3. 加载位姿
        pose = self._load_pose(sample['pose'])

        # 4. 生成场景坐标真值
        scene_coords, valid_mask = self._depth_to_scene_coords(depth, pose)

        # 5. 提取四元数用于评估
        q_xyzw = R.from_matrix(pose[:3, :3]).as_quat()
        q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float32)
        translation = pose[:3, 3].astype(np.float32)

        return {
            'image': img,  # (3, H, W)
            'scene_coords': torch.from_numpy(scene_coords),  # (3, H_out, W_out)
            'valid_mask': torch.from_numpy(valid_mask),  # (1, H_out, W_out)
            'pose': torch.from_numpy(pose),  # (4, 4)
            'quaternion': torch.from_numpy(q_wxyz),  # (4,) [w, x, y, z]
            'translation': torch.from_numpy(translation),  # (3,)
            'intrinsics': torch.from_numpy(self.scaled_intrinsics),  # (3, 3)
        }


def get_sc_dataset(dataset_name, root_dir, scene, mode='train', **kwargs):
    """数据集工厂函数"""
    if dataset_name == '7scenes':
        return SevenScenesSceneCoordDataset(root_dir, scene, mode, **kwargs)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


# ============================================================================
# 测试代码
# ============================================================================

if __name__ == '__main__':
    import matplotlib.pyplot as plt

    # 测试数据集
    dataset = SevenScenesSceneCoordDataset(
        root_dir='/path/to/7scenes',
        scene='chess',
        mode='train',
        image_size=(480, 640),
        output_size=(60, 80),
    )

    print(f"Dataset size: {len(dataset)}")

    # 获取一个样本
    sample = dataset[0]

    print(f"Image shape: {sample['image'].shape}")
    print(f"Scene coords shape: {sample['scene_coords'].shape}")
    print(f"Valid mask shape: {sample['valid_mask'].shape}")
    print(f"Pose shape: {sample['pose'].shape}")

    # 可视化
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # RGB图像
    img = sample['image'].permute(1, 2, 0).numpy()
    img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    img = np.clip(img, 0, 1)
    axes[0, 0].imshow(img)
    axes[0, 0].set_title('RGB Image')

    # 场景坐标 X
    sc = sample['scene_coords'].numpy()
    valid = sample['valid_mask'].numpy()[0]

    axes[0, 1].imshow(sc[0] * valid, cmap='jet')
    axes[0, 1].set_title('Scene Coord X')

    axes[1, 0].imshow(sc[1] * valid, cmap='jet')
    axes[1, 0].set_title('Scene Coord Y')

    axes[1, 1].imshow(sc[2] * valid, cmap='jet')
    axes[1, 1].set_title('Scene Coord Z')

    plt.tight_layout()
    plt.savefig('scene_coords_vis.png')
    plt.show()