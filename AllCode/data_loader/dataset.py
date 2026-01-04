import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
from scipy.spatial.transform import Rotation as R


# --- Global Utility Functions ---

def get_default_transform():
    """
    Standard preprocessing (ImageNet Normalization).
    Adapts to Pretrained ResNet backbones.
    """
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),  # 改为随机裁剪
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

def get_eval_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

# ==========================================
# Class 1: 7-Scenes Dataset
# ==========================================
class SevenScenesDataset(Dataset):
    def __init__(self, root_dir, scene, mode='train', transform=None):
        """
        Args:
            root_dir (string): Root directory of the 7-Scenes dataset.
            scene (string): Scene name, e.g., 'chess', 'fire'.
            mode (string): 'train' or 'test'.
        """
        self.root_dir = root_dir
        self.scene = scene
        self.mode = mode
        self.transform = transform if transform else get_default_transform()

        # Official Train/Test Split
        self.train_seqs = {
            'chess': ['seq-01', 'seq-02', 'seq-04', 'seq-06'],
            'fire': ['seq-01', 'seq-02'],
            'heads': ['seq-02'],
            'office': ['seq-01', 'seq-03', 'seq-04', 'seq-05', 'seq-08', 'seq-10'],
            'pumpkin': ['seq-02', 'seq-03', 'seq-06', 'seq-08'],
            'redkitchen': ['seq-01', 'seq-02', 'seq-05', 'seq-07', 'seq-08', 'seq-11', 'seq-13'],
            'stairs': ['seq-01', 'seq-02', 'seq-03', 'seq-05']
        }
        self.test_seqs = {
            'chess': ['seq-03', 'seq-05'],
            'fire': ['seq-03', 'seq-04'],
            'heads': ['seq-01'],
            'office': ['seq-02', 'seq-06', 'seq-07', 'seq-09'],
            'pumpkin': ['seq-01', 'seq-07'],
            'redkitchen': ['seq-03', 'seq-04', 'seq-06', 'seq-12', 'seq-14'],
            'stairs': ['seq-04', 'seq-06']
        }

        # Select sequences
        if mode == 'train':
            sequences = self.train_seqs.get(scene, [])
        else:
            sequences = self.test_seqs.get(scene, [])

        if transform is not None:
            self.transform = transform
        else:
            if mode == 'train':
                self.transform = get_default_transform()
            else:
                self.transform = get_eval_transform()
        self.samples = []
        scene_dir = os.path.join(root_dir, scene)

        # Iterate sequences
        for seq in sequences:
            seq_dir = os.path.join(scene_dir, seq, seq)
            if not os.path.exists(seq_dir):
                continue

            # Find color images
            color_files = sorted(glob.glob(os.path.join(seq_dir, '*.color.png')))
            for color_path in color_files:
                pose_path = color_path.replace('.color.png', '.pose.txt')
                if os.path.exists(pose_path):
                    self.samples.append({'color': color_path, 'pose': pose_path})

        print(f"[7-Scenes] {scene.upper()} ({mode}): Loaded {len(self.samples)} frames.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 1. Load Image
        img = Image.open(sample['color']).convert('RGB')
        if self.transform:
            img = self.transform(img)

        # 2. Load Pose
        pose_mat = np.loadtxt(sample['pose'])  # 4x4 matrix

        # Extract Translation (tx, ty, tz)
        translation = pose_mat[0:3, 3].astype(np.float32)

        # Extract Rotation -> Quaternion
        # Scipy 'as_quat' returns: (x, y, z, w)
        q_xyzw = R.from_matrix(pose_mat[0:3, 0:3]).as_quat()

        # Convert to (w, x, y, z)
        q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float32)

        # 3. Concatenate Target
        # Format: [qw, qx, qy, qz, tx, ty, tz]
        target = np.concatenate([q_wxyz, translation])
        target = torch.from_numpy(target).float()
        return img, target


# ==========================================
# Class 2: Aachen Dataset (Optimized NVM Loader)
# ==========================================
class AachenPoseDataset(Dataset):
    def __init__(self, root_dir, nvm_file, mode='train', transform=None):
        """
        Args:
            root_dir (string): Directory usually containing 'db' and 'query' folders.
            nvm_file (string): Path to the .nvm file.
            mode (string): 'train' (uses 'db' images) or 'val' (uses 'query' images).
        """
        self.root_dir = root_dir
        self.mode = mode
        self.transform = transform if transform else get_default_transform()

        # Load and Parse NVM
        # Optimization: Only reads headers and cameras, skips 3D points
        all_samples = self._load_nvm_optimized(nvm_file)

        # Filter based on mode
        target_split = 'db' if mode == 'train' or mode == 'val' else 'query'
        self.samples = [s for s in all_samples if s['split'] == target_split]

        # Sort for deterministic behavior
        self.samples.sort(key=lambda x: x['name'])

        print(
            f"[Aachen] Mode: {self.mode.upper()} | Loaded {len(self.samples)} frames (Found {len(all_samples)} total cameras in NVM).")

    def _load_nvm_optimized(self, nvm_path):
        """
        Parses NVM file smartly.
        1. Reads number of cameras.
        2. Reads exactly that many lines.
        3. Stops before reading millions of 3D points (huge speedup).
        """
        if not os.path.exists(nvm_path):
            raise FileNotFoundError(f"NVM file not found: {nvm_path}")

        samples = []

        with open(nvm_path, 'r') as f:
            lines = f.readlines()

            # --- Step 1: Find Header ---
            num_cameras = 0
            start_idx = 0

            for i, line in enumerate(lines):
                parts = line.strip().split()
                if len(parts) == 1 and parts[0].isdigit():
                    num_cameras = int(parts[0])
                    start_idx = i + 1
                    break

            if num_cameras == 0:
                print("[Warning] Could not parse NVM header camera count. Fallback to full read.")
                num_cameras = 100000

            # --- Step 2: Parse Cameras ---
            cameras_processed = 0

            for i in range(start_idx, len(lines)):
                if cameras_processed >= num_cameras:
                    break

                parts = lines[i].split()
                if len(parts) < 10: continue

                name_in_nvm = parts[0]

                # --- Path Logic ---
                full_path = os.path.join(self.root_dir, name_in_nvm)

                # Robustness check for extensions
                if not os.path.exists(full_path):
                    base, ext = os.path.splitext(full_path)
                    found = False
                    for try_ext in ['.jpg', '.png', '.jpeg', '.JPG', '.PNG']:
                        if os.path.exists(base + try_ext):
                            full_path = base + try_ext
                            found = True
                            break
                    if not found:
                        if cameras_processed < 3:
                            print(f"[Warning] File not found: {full_path}")
                        cameras_processed += 1
                        continue

                # --- Split Logic ---
                norm_name = name_in_nvm.replace('\\', '/').lower()
                split = 'query' if 'query' in norm_name else 'db'

                # --- Parse Pose ---
                # NVM format: <File> <f> <qw qx qy qz> <cx cy cz> ...
                # It is ALREADY in (w, x, y, z) order usually
                qw = float(parts[2])
                qx = float(parts[3])
                qy = float(parts[4])
                qz = float(parts[5])

                cx = float(parts[6])
                cy = float(parts[7])
                cz = float(parts[8])

                translation = np.array([cx, cy, cz], dtype=np.float32)

                # Store as [w, x, y, z] to match 7-Scenes new format
                rotation = np.array([qw, qx, qy, qz], dtype=np.float32)

                samples.append({
                    'name': name_in_nvm,
                    'path': full_path,
                    'split': split,
                    'translation': translation,
                    'rotation': rotation
                })

                cameras_processed += 1

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 1. Load Image
        image = Image.open(sample['path']).convert('RGB')
        if self.transform:
            image = self.transform(image)

        # 2. Concatenate Target
        # Format: [qw, qx, qy, qz, tx, ty, tz]
        # (Rotation first, then Translation)
        target = np.concatenate([sample['rotation'], sample['translation']])
        target = torch.from_numpy(target).float()

        return image, target


# ==========================================
# Factory Function
# ==========================================
def get_dataset(name, root_dir, mode='train', **kwargs):
    if name == '7scenes':
        if 'scene' not in kwargs:
            raise ValueError("7-Scenes requires 'scene' argument")
        return SevenScenesDataset(root_dir, kwargs['scene'], mode=mode)

    elif name == 'aachen':
        if 'nvm_file' not in kwargs:
            raise ValueError("Aachen requires 'nvm_file' argument")
        return AachenPoseDataset(root_dir, kwargs['nvm_file'], mode=mode)

    else:
        raise ValueError(f"Unknown dataset: {name}")


# ==========================================
# Test Block
# ==========================================
if __name__ == '__main__':
    # Adjust this path for testing
    os.chdir(r"C:\Users\DELL\Desktop\Courses\CV II\Project")

    print("--- Testing Aachen Interface ---")
    test_root = r'./datasets/Aachen/database_and_query_images/images_upright'
    test_nvm = r'./datasets/Aachen/aachen_cvpr2018_db.nvm'

    if os.path.exists(test_nvm):
        d_train = AachenPoseDataset(root_dir=test_root, nvm_file=test_nvm, mode='train')
        if len(d_train) > 0:
            print(f"Sample 0 Path: {d_train.samples[0]['path']}")
            img, tgt = d_train[0]
            print(f"Train Output: Img {img.shape}, Target {tgt.shape}")
            print(f"Target Vector (Should be qw,qx,qy,qz,tx,ty,tz): {tgt[:4]} (Rot), {tgt[4:]} (Trans)")
        else:
            print("❌ Loaded 0 train frames. Check root_dir.")
    else:
        print("NVM file not found.")