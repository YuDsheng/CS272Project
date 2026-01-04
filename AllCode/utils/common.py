import torch
import numpy as np
import os


class AverageMeter(object):
    """用于统计 Loss 和 Error 的平均值"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def compute_pose_error(pred_pos, pred_ori, target):
    """
    计算单个 Batch 的误差（保持不变）
    """
    # 解包 Target [qw, qx, qy, qz, tx, ty, tz]
    gt_ori = target[:, :4]
    gt_pos = target[:, 4:]

    # 1. 位置误差 (欧氏距离)
    pos_error = torch.norm(pred_pos - gt_pos, dim=1).cpu().numpy()

    # 2. 角度误差
    # 公式: 2 * acos(|<q1, q2>|)
    d = torch.abs(torch.sum(pred_ori * gt_ori, dim=1))
    d = torch.clamp(d, -1.0, 1.0)  # 防止数值越界
    ori_error = (2 * torch.acos(d) * 180 / np.pi).cpu().numpy()

    return pos_error, ori_error


def summarize_metrics(pos_errors, ori_errors):
    """
    [NEW] 计算详细的评估报告
    输入: 整个验证集的所有位置误差和角度误差数组
    输出: 一个包含各项指标的字典
    """
    metrics = {}

    # 1. 基础统计量 (中位数 & 均值)
    metrics['median_pos'] = np.median(pos_errors)
    metrics['median_ori'] = np.median(ori_errors)
    metrics['mean_pos'] = np.mean(pos_errors)
    metrics['mean_ori'] = np.mean(ori_errors)

    # 2. 阈值精度 (Accuracy at thresholds)可能要改
    # 定义常用的阈值组合 (位置m, 角度deg)
    # 5cm/5deg: 室内 (7-Scenes) 常用高精度标准
    # 0.25m/2deg, 0.5m/5deg, 5m/10deg: 室外 (Aachen) 常用标准
    thresholds = [
        (0.05, 5, 'Acc_5cm_5deg'),
        (0.10, 10, 'Acc_10cm_10deg'),
        (0.25, 2, 'Acc_0.25m_2deg'),
        (0.50, 5, 'Acc_0.5m_5deg'),
        (5.00, 10, 'Acc_5m_10deg')
    ]

    for t_pos, t_ori, name in thresholds:
        # 只有位置和角度同时满足阈值才算正确 (Recall)
        num_correct = np.sum((pos_errors <= t_pos) & (ori_errors <= t_ori))
        accuracy = 100.0 * num_correct / len(pos_errors)
        metrics[name] = accuracy

    return metrics


def save_checkpoint(model, save_path, filename='best_model.pth'):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    torch.save(model.state_dict(), os.path.join(save_path, filename))