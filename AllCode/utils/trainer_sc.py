import os
import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
from scipy.spatial.transform import Rotation as R

from .pnp_solver import PnPSolver


class SceneCoordTrainer:
    """场景坐标回归训练器"""

    def __init__(
            self,
            model,
            criterion,
            optimizer,
            scheduler,
            device,
            writer,
            save_dir,
            intrinsics,
            grad_clip=1.0,
            pnp_subsample=8,
    ):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.writer = writer
        self.save_dir = save_dir
        self.grad_clip = grad_clip

        # PnP求解器
        self.pnp_solver = PnPSolver(
            intrinsics=intrinsics,
            reprojection_threshold=5.0,
            num_iterations=1000,
            min_inliers=100,
            subsample=pnp_subsample,
        )

        self.best_val_loss = float('inf')
        self.best_pos_error = float('inf')
        self.best_rot_error = float('inf')

    def train_epoch(self, train_loader, epoch):
        self.model.train()

        total_loss = 0.0
        coord_losses = 0.0
        conf_losses = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')

        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            gt_coords = batch['scene_coords'].to(self.device)
            valid_mask = batch['valid_mask'].to(self.device)
            gt_pose = batch['pose'].to(self.device)
            intrinsics = batch['intrinsics'].to(self.device)

            self.optimizer.zero_grad()

            # Forward
            pred_coords, pred_confidence = self.model(images)

            # Loss
            loss_dict = self.criterion(
                pred_coords, gt_coords, pred_confidence, valid_mask,
                intrinsics=intrinsics, gt_pose=gt_pose
            )

            loss = loss_dict['total']

            if torch.isnan(loss):
                print(f"Warning: NaN loss at batch {batch_idx}")
                continue

            # Backward
            loss.backward()

            if self.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

            self.optimizer.step()

            # Accumulate
            total_loss += loss.item()
            coord_losses += loss_dict['coord'].item()
            conf_losses += loss_dict['confidence'].item()
            num_batches += 1

            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'coord': f"{loss_dict['coord'].item():.4f}",
            })

        if num_batches == 0:
            return float('inf')

        avg_loss = total_loss / num_batches

        # Log
        self.writer.add_scalar('Train/Total_Loss', avg_loss, epoch)
        self.writer.add_scalar('Train/Coord_Loss', coord_losses / num_batches, epoch)
        self.writer.add_scalar('Train/Conf_Loss', conf_losses / num_batches, epoch)

        print(f"Epoch {epoch} - Train Loss: {avg_loss:.4f}")

        self.save_checkpoint(epoch, 'latest.pth')

        return avg_loss

    @torch.no_grad()
    def validate(self, val_loader, epoch):
        self.model.eval()

        total_loss = 0.0
        pos_errors = []
        rot_errors = []
        num_batches = 0
        success_count = 0
        total_count = 0

        pbar = tqdm(val_loader, desc=f'Epoch {epoch} [Val]')

        for batch in pbar:
            images = batch['image'].to(self.device)
            gt_coords = batch['scene_coords'].to(self.device)
            valid_mask = batch['valid_mask'].to(self.device)
            gt_pose = batch['pose'].numpy()  # (B, 4, 4)
            gt_translation = batch['translation'].numpy()  # (B, 3)
            gt_quaternion = batch['quaternion'].numpy()  # (B, 4)
            intrinsics = batch['intrinsics']

            # Forward
            pred_coords, pred_confidence = self.model(images)

            # Loss
            loss_dict = self.criterion(
                pred_coords, gt_coords, pred_confidence, valid_mask,
                intrinsics=intrinsics.to(self.device)
            )
            total_loss += loss_dict['total'].item()
            num_batches += 1

            # PnP位姿估计
            B = images.shape[0]
            for i in range(B):
                success, pred_pose, info = self.pnp_solver.solve(
                    pred_coords[i].cpu(),
                    pred_confidence[i].cpu()
                )

                total_count += 1

                if success and pred_pose is not None:
                    success_count += 1

                    # 计算位置误差
                    # pred_pose是世界到相机，需要求逆得到相机到世界
                    pred_pose_inv = self.pnp_solver.invert_pose(pred_pose)
                    pred_translation = pred_pose_inv[:3, 3]

                    pos_error = np.linalg.norm(pred_translation - gt_translation[i])
                    pos_errors.append(pos_error)

                    # 计算旋转误差
                    pred_rot = pred_pose_inv[:3, :3]
                    gt_rot = gt_pose[i, :3, :3]

                    rot_diff = pred_rot @ gt_rot.T
                    trace = np.trace(rot_diff)
                    angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
                    rot_error = np.degrees(angle)
                    rot_errors.append(rot_error)

        if num_batches == 0:
            return float('inf')

        avg_loss = total_loss / num_batches
        success_rate = success_count / total_count if total_count > 0 else 0

        if len(pos_errors) > 0:
            median_pos = np.median(pos_errors)
            mean_pos = np.mean(pos_errors)
            median_rot = np.median(rot_errors)
            mean_rot = np.mean(rot_errors)
        else:
            median_pos = mean_pos = median_rot = mean_rot = float('inf')

        # Log
        self.writer.add_scalar('Val/Total_Loss', avg_loss, epoch)
        self.writer.add_scalar('Val/Success_Rate', success_rate, epoch)
        self.writer.add_scalar('Val/Median_Pos_Error_m', median_pos, epoch)
        self.writer.add_scalar('Val/Median_Rot_Error_deg', median_rot, epoch)

        print(f"Epoch {epoch} - Val Loss: {avg_loss:.4f} | "
              f"Success: {success_rate:.1%} | "
              f"Pos: {median_pos:.3f}m (med), {mean_pos:.3f}m (mean) | "
              f"Rot: {median_rot:.2f}° (med), {mean_rot:.2f}° (mean)")

        # Save best
        if avg_loss < self.best_val_loss:
            self.best_val_loss = avg_loss
            self.save_checkpoint(epoch, 'best_loss.pth')
            print("  ✓ New best loss!")

        if median_pos < self.best_pos_error:
            self.best_pos_error = median_pos
            self.save_checkpoint(epoch, 'best_pos.pth')
            print("  ✓ New best position!")

        if median_rot < self.best_rot_error:
            self.best_rot_error = median_rot
            self.save_checkpoint(epoch, 'best_rot.pth')
            print("  ✓ New best rotation!")

        return avg_loss

    def save_checkpoint(self, epoch, filename):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_loss': self.best_val_loss,
            'best_pos_error': self.best_pos_error,
            'best_rot_error': self.best_rot_error,
        }
        path = os.path.join(self.save_dir, filename)
        torch.save(checkpoint, path)