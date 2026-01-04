"""
SC (Scene Coordinate) Predictor Module
Loads SC model and performs camera pose prediction
"""

import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader
from typing import Optional, List

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.scene_coord_net import SceneCoordinateNet
from data_loader.dataset_sc import get_sc_dataset
from utils.pnp_solver import PnPSolver
from scipy.spatial.transform import Rotation as R


class SCPredictor:
    def __init__(self, config):
        self.config = config
        self.device = self._get_safe_device()
        self.model = None

    def _get_safe_device(self) -> torch.device:
        """
        Safely determine the best device to use, falling back to CPU if CUDA fails.
        """
        if not torch.cuda.is_available():
            print("CUDA not available, using CPU")
            return torch.device('cpu')

        # Try to use CUDA, fall back to CPU if it fails
        try:
            test_tensor = torch.zeros(1).cuda()
            test_tensor.cpu()
            device = torch.device('cuda')
            print(f"Using device: {device} ({torch.cuda.get_device_name(0)})")
            return device
        except RuntimeError as e:
            print(f"CUDA initialization failed: {e}")
            print("Falling back to CPU")
            return torch.device('cpu')

    def load_model(self, checkpoint_path: str, backbone: str = 'resnet34') -> None:
        """
        Load trained SC model from checkpoint

        Args:
            checkpoint_path: Path to model checkpoint file (.pth)
            backbone: Backbone network name (default: resnet34)
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        # Create model
        self.model = SceneCoordinateNet(backbone_name=backbone).to(self.device)

        # Load checkpoint
        ckpt = torch.load(checkpoint_path, map_location=self.device,weights_only=False)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.eval()

        print(f"Loaded SC checkpoint from epoch {ckpt.get('epoch', '?')}")

    def predict(self, checkpoint_path: str, scene_name: str,
                data_root: str, mode: str = 'test',
                backbone: str = 'resnet34', index: int = None) -> np.ndarray:
        """
        Generate SC predictions for a scene

        Args:
            checkpoint_path: Path to model checkpoint
            scene_name: Name of the scene
            data_root: Root directory of the dataset
            mode: 'train' or 'test' split
            backbone: Backbone network name
            index: If specified, only return prediction at this index (0-based)

        Returns:
            Numpy array of shape (N, 7) where each row is [qw, qx, qy, qz, tx, ty, tz]
        """
        # Load model if not already loaded
        if self.model is None:
            self.load_model(checkpoint_path, backbone=backbone)

        # Load dataset
        test_set = get_sc_dataset(
            '7scenes', data_root, scene_name, mode,
            image_size=(480, 640), output_size=(60, 80), augment=False
        )
        test_loader = DataLoader(test_set, batch_size=8, shuffle=False)

        # Create PnP solver
        intrinsics = np.array([
            [585.0, 0.0, 320.0],
            [0.0, 585.0, 240.0],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)

        pnp_solver = PnPSolver(intrinsics, subsample=8)

        # Predict with fallback to CPU if CUDA fails
        poses_7dof = []
        self.model.eval()
        cuda_failed = False

        try:
            print(f"Starting SC prediction on device: {self.device}")
            with torch.no_grad():
                for batch_idx, batch in enumerate(test_loader):
                    if batch_idx % 10 == 0:
                        print(f"  Processing batch {batch_idx}/{len(test_loader)}...")

                    images = batch['image'].to(self.device)
                    gt_pose = batch['pose'].numpy()

                    pred_coords, pred_confidence = self.model(images)

                    B = images.shape[0]
                    for i in range(B):
                        success, pred_pose, _ = pnp_solver.solve(
                            pred_coords[i].cpu(),
                            pred_confidence[i].cpu()
                        )

                        if success and pred_pose is not None:
                            # Invert to get camera-to-world transform
                            pred_pose_inv = pnp_solver.invert_pose(pred_pose)

                            # Convert to 7-DOF format [qw, qx, qy, qz, tx, ty, tz]
                            pose_7dof = self.pose_4x4_to_7dof(pred_pose_inv)
                            poses_7dof.append(pose_7dof)
                        # else:
                        #     # If PnP fails, use GT pose as fallback (you can also skip)
                        #     pose_7dof = self.pose_4x4_to_7dof(gt_pose[i])
                        #     poses_7dof.append(pose_7dof)

                        #     print(f"Warning: PnP failed for batch {batch_idx}, sample {i}, using GT pose")
                        else:
                                # If PnP fails, skip this sample
                                print(f"Warning: PnP failed for batch {batch_idx}, sample {i}, skipping")

            print(f"SC prediction completed. Generated {len(poses_7dof)} poses.")

        except RuntimeError as e:
            if "CUDA" in str(e) or "kernel image" in str(e):
                print(f"\nCUDA error during inference: {e}")
                print("Falling back to CPU...")

                # Reload model on CPU
                cuda_failed = True
                self.device = torch.device('cpu')
                self.load_model(checkpoint_path, backbone=backbone)

                # Clear previous predictions and recreate DataLoader
                poses_7dof = []
                test_loader = DataLoader(test_set, batch_size=8, shuffle=False)

                print(f"Retrying SC prediction on CPU...")
                with torch.no_grad():
                    for batch_idx, batch in enumerate(test_loader):
                        if batch_idx % 10 == 0:
                            print(f"  Processing batch {batch_idx}/{len(test_loader)}...")

                        images = batch['image'].to(self.device)
                        gt_pose = batch['pose'].numpy()

                        pred_coords, pred_confidence = self.model(images)

                        B = images.shape[0]
                        for i in range(B):
                            success, pred_pose, _ = pnp_solver.solve(
                                pred_coords[i].cpu(),
                                pred_confidence[i].cpu()
                            )

                            if success and pred_pose is not None:
                                # Invert to get camera-to-world transform
                                pred_pose_inv = pnp_solver.invert_pose(pred_pose)

                                # Convert to 7-DOF format [qw, qx, qy, qz, tx, ty, tz]
                                pose_7dof = self.pose_4x4_to_7dof(pred_pose_inv)
                                poses_7dof.append(pose_7dof)
                            # else:
                            #     # If PnP fails, use GT pose as fallback (you can also skip)
                            #     pose_7dof = self.pose_4x4_to_7dof(gt_pose[i])
                            #     poses_7dof.append(pose_7dof)

                            #     print(f"Warning: PnP failed for batch {batch_idx}, sample {i}, using GT pose")
                            else:
                                # If PnP fails, skip this sample
                                print(f"Warning: PnP failed for batch {batch_idx}, sample {i}, skipping")

                print(f"Successfully fell back to CPU. Generated {len(poses_7dof)} poses.")
            else:
                raise

        poses_7dof = np.array(poses_7dof)

        # Filter by index if specified
        if index is not None:
            poses_7dof = poses_7dof[index:index+1]

        return poses_7dof

    def pose_4x4_to_7dof(self, pose_4x4: np.ndarray) -> np.ndarray:
        """
        Convert 4x4 transformation matrix to 7-DOF format [qw, qx, qy, qz, tx, ty, tz]

        Args:
            pose_4x4: 4x4 transformation matrix

        Returns:
            7-element array [qw, qx, qy, qz, tx, ty, tz]
        """
        # Extract translation
        translation = pose_4x4[0:3, 3]

        # Extract rotation matrix and convert to quaternion
        rotation_matrix = pose_4x4[0:3, 0:3]
        rotation = R.from_matrix(rotation_matrix)
        quaternion = rotation.as_quat()  # [qx, qy, qz, qw]

        # Reorder to [qw, qx, qy, qz] format
        quaternion = np.array([quaternion[3], quaternion[0], quaternion[1], quaternion[2]])

        # Combine: [qw, qx, qy, qz, tx, ty, tz]
        pose_7dof = np.concatenate([quaternion, translation])

        return pose_7dof
