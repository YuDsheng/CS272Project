import argparse
import os
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.posenet import create_model
from data_loader.dataset import get_dataset
from utils.common import summarize_metrics  # 只导入统计函数，误差计算我们自己写


def get_args():
    parser = argparse.ArgumentParser()
    # --- 基础路径 ---
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--dataset', type=str, default='7scenes')
    parser.add_argument('--scene', type=str, default='chess')
    parser.add_argument('--save_dir', type=str, required=True, help='包含 best_loss.pth 的目录')
    parser.add_argument('--batch_size', type=int, default=32)

    # --- 模型结构参数 ---
    parser.add_argument('--backbone', type=str, default='resnet34')
    parser.add_argument('--rotation_type', type=str, default='6d')
    parser.add_argument('--attention', type=str, default='cbam', dest='attention_type')
    parser.add_argument('--head_type', type=str, default='mlp')
    parser.add_argument('--no_multiscale', action='store_true')
    parser.add_argument('--fusion_type', type=str, default='fpn')

    args = parser.parse_args()
    return args


def compute_pose_error_robust(pred_pos, pred_ori, target, rotation_type='6d'):
    """
    内置的健壮误差计算函数，支持 6d(Matrix) 和 Quaternion
    """
    device = pred_pos.device

    # 1. 解析真值 (Ground Truth)
    # 假设 Dataset 返回的是 [qw, qx, qy, qz, tx, ty, tz] (PoseNet 标准)
    # 如果是 dict 格式则读取 key
    if isinstance(target, dict):
        gt_pos = target['position'].to(device)
        gt_rot = target['orientation'].to(device)  # Quat (B, 4)
    else:
        target = target.to(device)
        gt_rot = target[:, 0:4]  # [qw, qx, qy, qz]
        gt_pos = target[:, 4:7]  # [tx, ty, tz]

    # 2. 计算位置误差 (Euclidean Distance)
    pos_error = torch.norm(pred_pos - gt_pos, dim=1).cpu().numpy()

    # 3. 计算旋转误差 (Angular Error)
    if rotation_type == '6d':
        # --- CASE A: 6D 旋转 (预测值是 3x3 矩阵) ---
        # pred_ori shape: (B, 3, 3)
        # gt_rot shape: (B, 4) -> 需要转成 Matrix 才能对比

        # 3.1 将真值四元数转为旋转矩阵
        gt_rot = F.normalize(gt_rot, dim=-1)
        w, x, y, z = gt_rot[:, 0], gt_rot[:, 1], gt_rot[:, 2], gt_rot[:, 3]

        # 构建旋转矩阵
        r00 = 1 - 2 * y * y - 2 * z * z
        r01 = 2 * x * y - 2 * z * w
        r02 = 2 * x * z + 2 * y * w
        r10 = 2 * x * y + 2 * z * w
        r11 = 1 - 2 * x * x - 2 * z * z
        r12 = 2 * y * z - 2 * x * w
        r20 = 2 * x * z - 2 * y * w
        r21 = 2 * y * z + 2 * x * w
        r22 = 1 - 2 * x * x - 2 * y * y

        gt_rot_mat = torch.stack([r00, r01, r02, r10, r11, r12, r20, r21, r22], dim=-1).reshape(-1, 3, 3)

        # 3.2 计算 Trace(R_pred^T * R_gt)
        # 误差公式: theta = arccos( (tr(R) - 1) / 2 )
        R_err = torch.bmm(pred_ori.transpose(1, 2), gt_rot_mat)
        trace = R_err[:, 0, 0] + R_err[:, 1, 1] + R_err[:, 2, 2]

        # 截断防止数值越界导致 NaN
        trace = torch.clamp((trace - 1) / 2, -1 + 1e-6, 1 - 1e-6)
        rot_error_rad = torch.acos(trace)
        rot_error_deg = torch.rad2deg(rot_error_rad).cpu().numpy()

    else:
        # --- CASE B: 四元数 (预测值是 4维向量) ---
        pred_q = F.normalize(pred_ori, dim=-1)
        gt_q = F.normalize(gt_rot, dim=-1)

        # 误差公式: theta = 2 * arccos( |<q1, q2>| )
        dot = torch.abs(torch.sum(pred_q * gt_q, dim=1))
        dot = torch.clamp(dot, -1 + 1e-6, 1 - 1e-6)
        rot_error_rad = 2 * torch.acos(dot)
        rot_error_deg = torch.rad2deg(rot_error_rad).cpu().numpy()

    return pos_error, rot_error_deg


def evaluate():
    args = get_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model_path = os.path.join(args.save_dir, 'best_loss.pth')
    if not os.path.exists(model_path):
        print(f"❌ 错误: {model_path} 不存在")
        return

    # 1. 数据准备
    # 注意: num_workers 设置为 0 或 4，Windows 下有时多线程会报错，如果卡住请改为 0
    test_dataset = get_dataset(args.dataset, args.data_root, mode='test', scene=args.scene)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # 2. 模型初始化
    model_config = {
        'backbone_name': args.backbone,
        'pretrained': False,
        'dropout_p': 0.0,
        'attention_type': args.attention_type,
        'use_multiscale': not args.no_multiscale,
        'fusion_type': args.fusion_type,
        'rotation_type': args.rotation_type,
        'head_type': args.head_type,
        'predict_uncertainty': False
    }

    print(f"Loading model with config: {model_config}")
    model = create_model(model_config).to(device)

    # 3. 加载权重
    try:
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
    except Exception as e:
        print(f"\n❌ 权重加载失败! 详情: {e}")
        return

    # 4. 推理
    pos_errors, ori_errors = [], []
    print(f"Testing {args.scene}...")

    with torch.no_grad():
        for images, targets in tqdm(test_loader):
            images = images.to(device)

            # 模型前向
            output = model(images)

            # 解包输出
            if len(output) == 3:
                pred_pos, pred_ori, _ = output
            else:
                pred_pos, pred_ori = output

            # 使用内置的 robust 误差计算
            p_err, o_err = compute_pose_error_robust(
                pred_pos, pred_ori, targets,
                rotation_type=args.rotation_type
            )

            pos_errors.extend(p_err)
            ori_errors.extend(o_err)

    # 5. 保存结果
    if len(pos_errors) > 0:
        # 使用 numpy 拼接结果
        pos_errors = np.array(pos_errors)
        ori_errors = np.array(ori_errors)

        metrics = summarize_metrics(pos_errors, ori_errors)

        result_str = (f"\nResults for {args.save_dir}:\n"
                      f"Median: {metrics['median_pos']:.3f}m, {metrics['median_ori']:.3f}°\n"
                      f"Mean: {metrics['mean_pos']:.3f}m, {metrics['mean_ori']:.3f}°\n"
                      f"Acc(5cm, 5°): {metrics['Acc_5cm_5deg']:.2f}%\n"
                      f"Acc(10cm, 10°): {metrics['Acc_10cm_10deg']:.2f}%\n"
                      f"Acc(0.25m, 2°): {metrics['Acc_0.25m_2deg']:.2f}%\n"
                      f"Acc(0.5m, 5°): {metrics['Acc_0.5m_5deg']:.2f}%\n"
                      f"Acc(5m, 10°): {metrics['Acc_5m_10deg']:.2f}%\n")

        print(result_str)
        with open(os.path.join(args.save_dir, "test_results.txt"), "w") as f:
            f.write(result_str)


if __name__ == '__main__':
    evaluate()