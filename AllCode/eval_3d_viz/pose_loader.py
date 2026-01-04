"""
Pose Loader Module
Loads and parses camera pose data from 7Scenes dataset
"""

import os
import numpy as np
from typing import List, Dict
from scipy.spatial.transform import Rotation as R


class PoseLoader:
    def __init__(self, config):
        self.dataset_root = config['paths']['dataset_root']
        self.config = config

        # Mapping from split file names to actual directory names
        self.seq_name_mapping = {
            'sequence1': 'seq-01',
            'sequence2': 'seq-02',
            'sequence3': 'seq-03',
            'sequence4': 'seq-04',
            'sequence5': 'seq-05',
            'sequence6': 'seq-06',
            'sequence7': 'seq-07',
            'sequence8': 'seq-08',
            'sequence9': 'seq-09',
            'sequence10': 'seq-10',
            'sequence11': 'seq-11',
            'sequence12': 'seq-12',
            'sequence13': 'seq-13',
            'sequence14': 'seq-14',
        }

    def load_gt_poses(self, scene_name: str, mode: str = 'test') -> np.ndarray:
        """
        Load ground truth camera poses for a scene
        
        Args:
            scene_name: Name of the scene (e.g., 'chess', 'fire')
            mode: 'train' or 'test' split
            
        Returns:
            Numpy array of shape (N, 7) where each row is [qw, qx, qy, qz, tx, ty, tz]
        """
        scene_dir = os.path.join(self.dataset_root, scene_name)
        split_file = os.path.join(scene_dir, f"{mode.capitalize()}Split.txt")
        
        if not os.path.exists(split_file):
            raise FileNotFoundError(f"Split file not found: {split_file}")
        
        # Read test sequences
        with open(split_file, 'r') as f:
            sequences = [line.strip() for line in f.readlines() if line.strip()]
        
        poses = []

        # Load poses from each test sequence
        for seq_name in sequences:
            # Map sequence name to actual directory
            actual_seq_name = self.seq_name_mapping.get(seq_name, seq_name)
            seq_dir = os.path.join(scene_dir, actual_seq_name, actual_seq_name)

            if not os.path.exists(seq_dir):
                print(f"Warning: Sequence directory not found: {seq_dir}")
                continue

            # Find all pose files
            pose_files = sorted([f for f in os.listdir(seq_dir) if f.endswith('.pose.txt')])
            
            for pose_file in pose_files:
                pose_path = os.path.join(seq_dir, pose_file)
                pose = self._load_single_pose(pose_path)
                poses.append(pose)
        
        if not poses:
            raise ValueError(f"No poses found for scene {scene_name} in {mode} split")
        
        return np.array(poses)

    def _load_single_pose(self, pose_path: str) -> np.ndarray:
        """
        Load a single 4x4 pose matrix and convert to [qw, qx, qy, qz, tx, ty, tz] format
        
        Args:
            pose_path: Path to pose file
            
        Returns:
            7-element array [qw, qx, qy, qz, tx, ty, tz]
        """
        pose_mat = np.loadtxt(pose_path)
        
        # Extract translation
        translation = pose_mat[0:3, 3]
        
        # Extract rotation matrix and convert to quaternion
        rotation_matrix = pose_mat[0:3, 0:3]
        rotation = R.from_matrix(rotation_matrix)
        quaternion = rotation.as_quat()  # [qx, qy, qz, qw]
        
        # Reorder to [qw, qx, qy, qz] format
        quaternion = np.array([quaternion[3], quaternion[0], quaternion[1], quaternion[2]])
        
        # Combine: [qw, qx, qy, qz, tx, ty, tz]
        pose_7dof = np.concatenate([quaternion, translation])
        
        return pose_7dof

    def pose_7dof_to_4x4(self, pose_7dof: np.ndarray) -> np.ndarray:
        """
        Convert 7-DOF pose format to 4x4 transformation matrix
        
        Args:
            pose_7dof: 7-element array [qw, qx, qy, qz, tx, ty, tz]
            
        Returns:
            4x4 transformation matrix
        """
        quaternion = pose_7dof[0:4]  # [qw, qx, qy, qz]
        translation = pose_7dof[4:7]  # [tx, ty, tz]
        
        # Reorder to scipy format [qx, qy, qz, qw]
        quaternion_scipy = np.array([quaternion[1], quaternion[2], quaternion[3], quaternion[0]])
        
        rotation = R.from_quat(quaternion_scipy)
        rotation_matrix = rotation.as_matrix()
        
        pose_mat = np.eye(4)
        pose_mat[0:3, 0:3] = rotation_matrix
        pose_mat[0:3, 3] = translation
        
        return pose_mat

    def load_train_poses(self, scene_name: str) -> np.ndarray:
        """Load training poses"""
        return self.load_gt_poses(scene_name, mode='train')
