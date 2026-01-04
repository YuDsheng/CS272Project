"""
Predictor Module
Loads trained model and performs camera pose prediction
"""

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from typing import Optional, List
import warnings

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.posenet import create_model
from data_loader.dataset import SevenScenesDataset


class Predictor:
    def __init__(self, config):
        self.config = config
        self.checkpoint_dir = config['paths']['model_checkpoint_dir']
        self.device = self._get_safe_device()
        self.model = None
        self.dataset = None
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

    def _get_safe_device(self) -> torch.device:
        """
        Safely determine the best device to use, falling back to CPU if CUDA fails.
        """
        if not torch.cuda.is_available():
            print("CUDA not available, using CPU")
            return torch.device('cpu')

        # Try to use CUDA, fall back to CPU if it fails
        try:
            # Test CUDA by creating a simple tensor
            test_tensor = torch.zeros(1).cuda()
            test_tensor.cpu()  # Force a GPU operation
            device = torch.device('cuda')
            print(f"Using device: {device} ({torch.cuda.get_device_name(0)})")
            return device
        except RuntimeError as e:
            print(f"CUDA initialization failed: {e}")
            print("Falling back to CPU")
            return torch.device('cpu')

    def load_model(self, checkpoint_path: str) -> None:
        """
        Load trained model from checkpoint

        Args:
            checkpoint_path: Path to model checkpoint file (.pth)
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location='cpu',weights_only=False)

        # Create model (use default config or extract from checkpoint if available)
        model_config = {
            'backbone_name': 'resnet34',
            'pretrained': False,
            'dropout_p': 0.5,
            'attention_type': 'cbam',
            'use_multiscale': True,
            'fusion_type': 'fpn',
            'rotation_type': '6d',
            'head_type': 'mlp',
            'predict_uncertainty': False,
        }

        # Extract config from checkpoint if available
        if 'config' in checkpoint:
            model_config.update(checkpoint['config'])

        self.model = create_model(model_config)
        self.model.load_state_dict(checkpoint['model_state_dict'])

        # Try to move to device, fall back to CPU if CUDA fails
        if self.device.type == 'cuda':
            try:
                self.model = self.model.to(self.device)
                # Test with a dummy forward pass
                dummy_input = torch.zeros(1, 3, 224, 224).to(self.device)
                with torch.no_grad():
                    self.model(dummy_input)
            except RuntimeError as e:
                print(f"CUDA execution failed: {e}")
                print("Falling back to CPU")
                self.device = torch.device('cpu')
                self.model = self.model.to(self.device)
        else:
            self.model = self.model.to(self.device)

        self.model.eval()

        print(f"Model loaded from: {checkpoint_path}")
        print(f"Using device: {self.device}")

    def predict_single_image(self, image_path: str) -> np.ndarray:
        """
        Predict pose for a single image
        
        Args:
            image_path: Path to input image
            
        Returns:
            7-element array [qw, qx, qy, qz, tx, ty, tz]
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            pos, rot = self.model(image_tensor)
            
            # Convert rotation to quaternion if needed
            if self.model.rotation_type == '6d':
                # rot is (B, 3, 3) rotation matrix
                quat = self.model.get_quaternion(rot)  # (B, 4) [qx, qy, qz, qw]
                quat = quat[0].cpu().numpy()
                # Reorder to [qw, qx, qy, qz]
                quat = np.array([quat[3], quat[0], quat[1], quat[2]])
            else:
                # rot is (B, 4) quaternion
                quat = rot[0].cpu().numpy()
            
            pos = pos[0].cpu().numpy()
        
        # Combine: [qw, qx, qy, qz, tx, ty, tz]
        pose_7dof = np.concatenate([quat, pos])
        
        return pose_7dof

    def predict_dataset(self, scene_name: str, mode: str = 'test') -> np.ndarray:
        """
        Predict poses for entire dataset (train/test split)
        
        Args:
            scene_name: Name of the scene (e.g., 'chess', 'fire')
            mode: 'train' or 'test' split
            
        Returns:
            Numpy array of shape (N, 7) where each row is [qw, qx, qy, qz, tx, ty, tz]
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Create dataset
        dataset = SevenScenesDataset(
            root_dir=self.config['paths']['dataset_root'],
            scene=scene_name,
            mode=mode
        )
        
        # Create dataloader
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=32,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        poses = []
        
        # Predict for all images
        with torch.no_grad():
            for batch in dataloader:
                # Handle both tuple and dict formats
                if isinstance(batch, dict):
                    images = batch['image'].to(self.device)
                else:
                    # batch is tuple (images, targets)
                    images = batch[0].to(self.device)
                
                pos, rot = self.model(images)
                
                # Process each sample in batch
                for i in range(pos.shape[0]):
                    if self.model.rotation_type == '6d':
                        quat = self.model.get_quaternion(rot[i:i+1])
                        quat = quat[0].cpu().numpy()
                        quat = np.array([quat[3], quat[0], quat[1], quat[2]])
                    else:
                        quat = rot[i].cpu().numpy()
                    
                    position = pos[i].cpu().numpy()
                    pose = np.concatenate([quat, position])
                    poses.append(pose)
        
        return np.array(poses)

    def predict(self, model_path: str, scene_name: str, mode: str = 'test', index: int = None) -> np.ndarray:
        """
        Main prediction interface

        Args:
            model_path: Path to trained model checkpoint
            scene_name: Name of the scene
            mode: 'train' or 'test' split
            index: If specified, only predict for this index (0-based). If None, predict all.

        Returns:
            Numpy array of predicted poses (N, 7)
        """
        # Load model
        self.load_model(model_path)

        # If index is specified, predict single image
        if index is not None:
            return self.predict_single_index(scene_name, mode, index)

        # Otherwise, predict for entire dataset
        return self.predict_dataset(scene_name, mode)

    def predict_single_index(self, scene_name: str, mode: str, index: int) -> np.ndarray:
        """
        Predict pose for a single image by index

        Args:
            scene_name: Name of the scene
            mode: 'train' or 'test' split
            index: Index of the image to predict (0-based)

        Returns:
            Numpy array of shape (1, 7) with a single pose [qw, qx, qy, qz, tx, ty, tz]
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Create dataset
        dataset = SevenScenesDataset(
            root_dir=self.config['paths']['dataset_root'],
            scene=scene_name,
            mode=mode
        )

        # Validate index
        if index < 0 or index >= len(dataset):
            raise IndexError(f"Index {index} is out of range. Dataset size: {len(dataset)}")

        # Get single sample
        image, _ = dataset[index]
        image = image.unsqueeze(0).to(self.device)

        # Predict
        with torch.no_grad():
            pos, rot = self.model(image)

            # Convert rotation to quaternion if needed
            if self.model.rotation_type == '6d':
                quat = self.model.get_quaternion(rot)
                quat = quat[0].cpu().numpy()
                quat = np.array([quat[3], quat[0], quat[1], quat[2]])
            else:
                quat = rot[0].cpu().numpy()

            position = pos[0].cpu().numpy()
            pose = np.concatenate([quat, position])

        return np.array([pose])  # Return as (1, 7) array

    def find_best_checkpoint(self, scene_name: str) -> Optional[str]:
        """
        Find the best checkpoint for a scene

        Args:
            scene_name: Name of the scene

        Returns:
            Path to best checkpoint or None if not found
        """
        # Look for best_* checkpoints in priority order
        checkpoint_names = [
            'best_pos.pth',      # Position error
            'best_rot.pth',      # Rotation error
            'best_loss.pth',     # Loss
            'best_train.pth',    # Training accuracy
            'latest.pth'         # Latest epoch
        ]

        # List of possible checkpoint directories to search
        checkpoint_dirs = []

        # 1. Default checkpoint directory
        default_scene_dir = os.path.join(self.checkpoint_dir, '7scenes', scene_name)
        checkpoint_dirs.append(default_scene_dir)

        # 2. Alternative checkpoint directory
        alt_scene_dir = os.path.join(
            self.config['paths'].get('checkpoint_dir_final', './checkpoints_final'),
            '7scenes', scene_name
        )
        if alt_scene_dir != default_scene_dir:
            checkpoint_dirs.append(alt_scene_dir)

        # Search in each possible directory
        for scene_checkpoint_dir in checkpoint_dirs:
            if not os.path.exists(scene_checkpoint_dir):
                continue

            print(f"Searching for checkpoints in: {scene_checkpoint_dir}")

            # First, try to find checkpoint in subdirectories (e.g., resnet34_cbam_6d_fpn/)
            subdirs = [d for d in os.listdir(scene_checkpoint_dir) if os.path.isdir(os.path.join(scene_checkpoint_dir, d))]

            for subdir in sorted(subdirs):
                subdir_path = os.path.join(scene_checkpoint_dir, subdir)
                for name in checkpoint_names:
                    checkpoint_path = os.path.join(subdir_path, name)
                    if os.path.exists(checkpoint_path):
                        print(f"Found checkpoint: {checkpoint_path}")
                        return checkpoint_path

                # If no best checkpoint found in this subdir, try to find any .pth file
                pth_files = [f for f in os.listdir(subdir_path) if f.endswith('.pth')]
                if pth_files:
                    return os.path.join(subdir_path, pth_files[0])

            # Second, try to find checkpoint directly in the scene directory
            for name in checkpoint_names:
                checkpoint_path = os.path.join(scene_checkpoint_dir, name)
                if os.path.exists(checkpoint_path):
                    print(f"Found checkpoint: {checkpoint_path}")
                    return checkpoint_path

            # If no best checkpoint found, try to find any .pth file
            pth_files = [f for f in os.listdir(scene_checkpoint_dir) if f.endswith('.pth')]
            if pth_files:
                return os.path.join(scene_checkpoint_dir, pth_files[0])

        return None
