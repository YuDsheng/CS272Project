import os
import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np


class Trainer:
    def __init__(
            self,
            model,
            criterion,
            optimizer,
            scheduler,
            device,
            writer,
            save_dir,
            grad_clip=1.0,
            rotation_type='6d',
            predict_uncertainty=False,
    ):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.writer = writer
        self.save_dir = save_dir
        self.grad_clip = grad_clip
        self.rotation_type = rotation_type
        self.predict_uncertainty = predict_uncertainty

        self.best_val_loss = float('inf')
        self.best_train_loss = float('inf')
        self.best_pos_error = float('inf')
        self.best_rot_error = float('inf')

    def _parse_batch(self, batch):
        """
        解析batch数据

        你的数据集格式: (image, target)
        target: [qw, qx, qy, qz, tx, ty, tz] - 7维向量
        """
        if len(batch) == 2:
            images, target = batch

            if target.dim() == 2 and target.shape[1] == 7:
                # target: [qw, qx, qy, qz, tx, ty, tz]
                gt_rot = target[:, 0:4]  # [qw, qx, qy, qz]
                gt_pos = target[:, 4:7]  # [tx, ty, tz]
            else:
                raise ValueError(f"Unexpected target shape: {target.shape}")

        elif len(batch) == 3:
            images, gt_pos, gt_rot = batch
        else:
            raise ValueError(f"Unexpected batch format with {len(batch)} elements")

        return images, gt_pos, gt_rot

    def train_epoch(self, train_loader, epoch, save_best_by_loss=False):
        self.model.train()

        total_loss = 0.0
        pos_losses = 0.0
        rot_losses = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')

        for batch_idx, batch in enumerate(pbar):
            try:
                # 解析batch数据
                images, gt_pos, gt_rot = self._parse_batch(batch)

                images = images.to(self.device)
                gt_pos = gt_pos.to(self.device).float()
                gt_rot = gt_rot.to(self.device).float()

                self.optimizer.zero_grad()

                # Forward pass
                if self.predict_uncertainty:
                    pred_pos, pred_rot, pos_var, rot_var = self.model(images)
                    loss_dict = self.criterion(
                        pred_pos, pred_rot, gt_pos, gt_rot,
                        pred_pos_var=pos_var, pred_rot_var=rot_var
                    )
                else:
                    pred_pos, pred_rot = self.model(images)
                    loss_dict = self.criterion(pred_pos, pred_rot, gt_pos, gt_rot)

                loss = loss_dict['total']

                # 检查 NaN
                if torch.isnan(loss):
                    print(f"Warning: NaN loss detected at batch {batch_idx}")
                    continue

                # Backward pass
                loss.backward()

                # Gradient clipping
                if self.grad_clip > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

                self.optimizer.step()

                # Accumulate losses
                total_loss += loss.item()
                pos_losses += loss_dict['pos'].item()
                rot_losses += loss_dict['rot'].item()
                num_batches += 1

                # Update progress bar
                pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'pos': f"{loss_dict['pos'].item():.4f}",
                    'rot': f"{loss_dict['rot'].item():.4f}",
                })

            except Exception as e:
                print(f"Error in batch {batch_idx}: {e}")
                continue

        if num_batches == 0:
            print("Warning: No valid batches in this epoch!")
            return float('inf')

        # Average losses
        avg_loss = total_loss / num_batches
        avg_pos_loss = pos_losses / num_batches
        avg_rot_loss = rot_losses / num_batches

        # Log to tensorboard
        self.writer.add_scalar('Train/Total_Loss', avg_loss, epoch)
        self.writer.add_scalar('Train/Position_Loss', avg_pos_loss, epoch)
        self.writer.add_scalar('Train/Rotation_Loss', avg_rot_loss, epoch)

        if hasattr(self.criterion, 'log_pos_weight'):
            self.writer.add_scalar('Train/Pos_Weight',
                                   torch.exp(-self.criterion.log_pos_weight).item(), epoch)
            self.writer.add_scalar('Train/Rot_Weight',
                                   torch.exp(-self.criterion.log_rot_weight).item(), epoch)

        print(f"Epoch {epoch} - Train Loss: {avg_loss:.4f} "
              f"(pos: {avg_pos_loss:.4f}, rot: {avg_rot_loss:.4f})")

        # Save best model by training loss (when no validation set)
        if save_best_by_loss and avg_loss < self.best_train_loss:
            self.best_train_loss = avg_loss
            self.save_checkpoint(epoch, 'best_train.pth')

        # Save latest checkpoint
        self.save_checkpoint(epoch, 'latest.pth')

        return avg_loss

    @torch.no_grad()
    def validate(self, val_loader, epoch):
        self.model.eval()

        total_loss = 0.0
        pos_errors = []
        rot_errors = []
        num_batches = 0

        pbar = tqdm(val_loader, desc=f'Epoch {epoch} [Val]')

        for batch in pbar:
            try:
                # 解析batch数据
                images, gt_pos, gt_rot = self._parse_batch(batch)

                images = images.to(self.device)
                gt_pos = gt_pos.to(self.device).float()
                gt_rot = gt_rot.to(self.device).float()

                # Forward pass
                if self.predict_uncertainty:
                    pred_pos, pred_rot, pos_var, rot_var = self.model(images)
                    loss_dict = self.criterion(
                        pred_pos, pred_rot, gt_pos, gt_rot,
                        pred_pos_var=pos_var, pred_rot_var=rot_var
                    )
                else:
                    pred_pos, pred_rot = self.model(images)
                    loss_dict = self.criterion(pred_pos, pred_rot, gt_pos, gt_rot)

                total_loss += loss_dict['total'].item()
                num_batches += 1

                # 计算位置误差 (米)
                pos_error = torch.norm(pred_pos - gt_pos, dim=1).cpu().numpy()
                pos_errors.extend(pos_error.tolist())

                # 计算旋转误差 (度)
                rot_error = self.compute_rotation_error(pred_rot, gt_rot)
                rot_errors.extend(rot_error.tolist())

            except Exception as e:
                print(f"Error in validation batch: {e}")
                continue

        if num_batches == 0:
            print("Warning: No valid batches in validation!")
            return float('inf')

        # Average metrics
        avg_loss = total_loss / num_batches
        median_pos_error = np.median(pos_errors)
        median_rot_error = np.median(rot_errors)
        mean_pos_error = np.mean(pos_errors)
        mean_rot_error = np.mean(rot_errors)

        # Log to tensorboard
        self.writer.add_scalar('Val/Total_Loss', avg_loss, epoch)
        self.writer.add_scalar('Val/Median_Position_Error_m', median_pos_error, epoch)
        self.writer.add_scalar('Val/Median_Rotation_Error_deg', median_rot_error, epoch)
        self.writer.add_scalar('Val/Mean_Position_Error_m', mean_pos_error, epoch)
        self.writer.add_scalar('Val/Mean_Rotation_Error_deg', mean_rot_error, epoch)

        print(f"Epoch {epoch} - Val Loss: {avg_loss:.4f} | "
              f"Pos Error: {median_pos_error:.3f}m (median), {mean_pos_error:.3f}m (mean) | "
              f"Rot Error: {median_rot_error:.2f}° (median), {mean_rot_error:.2f}° (mean)")

        # Save best model
        if avg_loss < self.best_val_loss:
            self.best_val_loss = avg_loss
            self.save_checkpoint(epoch, 'best_loss.pth')
            print(f"  ✓ New best validation loss!")

        if median_pos_error < self.best_pos_error:
            self.best_pos_error = median_pos_error
            self.save_checkpoint(epoch, 'best_pos.pth')
            print(f"  ✓ New best position error!")

        if median_rot_error < self.best_rot_error:
            self.best_rot_error = median_rot_error
            self.save_checkpoint(epoch, 'best_rot.pth')
            print(f"  ✓ New best rotation error!")

        return avg_loss

    def compute_rotation_error(self, pred_rot, gt_rot):
        """
        计算旋转误差（度）

        Args:
            pred_rot: 预测的旋转 - (B, 3, 3) 旋转矩阵 或 (B, 4) 四元数
            gt_rot: 真值四元数 - (B, 4) [qw, qx, qy, qz]
        """
        if self.rotation_type == '6d':
            # pred_rot: (B, 3, 3), gt_rot: (B, 4)
            gt_rot_mat = self.quaternion_to_rotation_matrix(gt_rot)

            # R_err = R_pred^T @ R_gt
            R_err = torch.bmm(pred_rot.transpose(1, 2), gt_rot_mat)

            # angle = arccos((trace(R) - 1) / 2)
            trace = R_err[:, 0, 0] + R_err[:, 1, 1] + R_err[:, 2, 2]
            angle = torch.acos(torch.clamp((trace - 1) / 2, -1 + 1e-7, 1 - 1e-7))
            angle_deg = torch.rad2deg(angle)
        else:
            # 四元数误差
            pred_rot = nn.functional.normalize(pred_rot, dim=-1)
            gt_rot = nn.functional.normalize(gt_rot, dim=-1)

            # 考虑 q 和 -q 表示相同旋转
            dot = torch.abs((pred_rot * gt_rot).sum(dim=-1))
            dot = torch.clamp(dot, -1 + 1e-7, 1 - 1e-7)
            angle = 2 * torch.acos(dot)
            angle_deg = torch.rad2deg(angle)

        return angle_deg.cpu().numpy()

    @staticmethod
    def quaternion_to_rotation_matrix(q):
        """
        四元数转旋转矩阵

        Args:
            q: (B, 4) 四元数 [w, x, y, z]

        Returns:
            rot: (B, 3, 3) 旋转矩阵
        """
        q = nn.functional.normalize(q, dim=-1)
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

        # 计算旋转矩阵元素
        r00 = 1 - 2 * y * y - 2 * z * z
        r01 = 2 * x * y - 2 * z * w
        r02 = 2 * x * z + 2 * y * w
        r10 = 2 * x * y + 2 * z * w
        r11 = 1 - 2 * x * x - 2 * z * z
        r12 = 2 * y * z - 2 * x * w
        r20 = 2 * x * z - 2 * y * w
        r21 = 2 * y * z + 2 * x * w
        r22 = 1 - 2 * x * x - 2 * y * y

        rot = torch.stack([
            r00, r01, r02,
            r10, r11, r12,
            r20, r21, r22
        ], dim=-1).reshape(-1, 3, 3)

        return rot

    def save_checkpoint(self, epoch, filename):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'criterion_state_dict': self.criterion.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_pos_error': self.best_pos_error,
            'best_rot_error': self.best_rot_error,
        }
        path = os.path.join(self.save_dir, filename)
        torch.save(checkpoint, path)