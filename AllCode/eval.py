import argparse
import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

# 复用你项目中的模块
from models.posenet import PoseNet
from data_loader.dataset import get_dataset
from utils.common import compute_pose_error, summarize_metrics


def get_args():
    parser = argparse.ArgumentParser(description='Evaluate PoseNet on 7-Scenes')

    parser.add_argument('--data_root', type=str, required=True, help='Path to dataset root')
    parser.add_argument('--scene', type=str, default='chess', help='Scene name')
    parser.add_argument('--model_path', type=str, required=True, help='Path to the .pth model file')

    parser.add_argument('--backbone', type=str, default='resnet34', help='Backbone used for training')
    parser.add_argument('--batch_size', type=int, default=32)

    return parser.parse_args()


def evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n>>> Evaluating Scene: {args.scene} <<<")
    print(f"Model: {args.model_path}")

    # 1. 准备数据 (Mode='test')
    # 注意：7-Scenes 的 dataset.py 里 mode='test' 会加载官方划分的测试序列
    test_dataset = get_dataset(
        name='7scenes',
        root_dir=args.data_root,
        mode='test',
        scene=args.scene
    )

    if len(test_dataset) == 0:
        print("Error: No test data found. Please check paths.")
        return

    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # 2. 加载模型
    model = PoseNet(backbone_name=args.backbone, pretrained=False).to(device)

    if os.path.isfile(args.model_path):
        checkpoint = torch.load(args.model_path, map_location=device)
        # 兼容只保存了 state_dict 或保存了整个 checkpoint 的情况
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print("Checkpoint loaded successfully.")
    else:
        print(f"Error: Model not found at {args.model_path}")
        return

    model.eval()

    # 3. 推理循环
    pos_errors = []
    ori_errors = []

    print(f"Running inference on {len(test_dataset)} frames...")

    with torch.no_grad():
        for images, targets in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            targets = targets.to(device)

            # 前向传播
            pred_pos, pred_ori = model(images)

            # 计算误差 (使用 utils/common.py 中的函数)
            # targets 格式假定为 [qw, qx, qy, qz, tx, ty, tz]
            p_err, o_err = compute_pose_error(pred_pos, pred_ori, targets)

            pos_errors.append(p_err)
            ori_errors.append(o_err)

    # 4. 汇总指标
    # 将 list 转为 numpy 数组
    pos_errors = np.concatenate(pos_errors)
    ori_errors = np.concatenate(ori_errors)

    # 使用 utils/common.py 中的 summarize_metrics 计算所有指标
    metrics = summarize_metrics(pos_errors, ori_errors)

    # 5. 打印报告
    print(f"\n{'-' * 20} Evaluation Results: {args.scene} {'-' * 20}")
    print(f"Median Error: {metrics['median_pos']:.4f}m / {metrics['median_ori']:.4f}°")
    print(f"Mean Error:   {metrics['mean_pos']:.4f}m / {metrics['mean_ori']:.4f}°")
    print("-" * 60)
    print(f"Accuracy (5cm, 5°):    {metrics['Acc_5cm_5deg']:.2f}% (Standard 7-Scenes Metric)")
    print(f"Accuracy (10cm, 10°):  {metrics['Acc_10cm_10deg']:.2f}%")
    print(f"{'-' * 65}\n")
    print(np.sum(pos_errors <= 0.05))
    print(np.sum(ori_errors <= 5))
    return metrics


if __name__ == '__main__':
    args = get_args()
    evaluate(args)