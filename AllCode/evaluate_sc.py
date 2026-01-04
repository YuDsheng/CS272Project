import argparse
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.scene_coord_net import SceneCoordinateNet
from data_loader.dataset_sc import get_sc_dataset
from utils.pnp_solver import PnPSolver


def evaluate(model, dataloader, pnp_solver, device):
    model.eval()

    pos_errors = []
    rot_errors = []
    success_count = 0
    total_count = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating'):
            images = batch['image'].to(device)
            gt_pose = batch['pose'].numpy()
            gt_translation = batch['translation'].numpy()

            pred_coords, pred_confidence = model(images)

            B = images.shape[0]
            for i in range(B):
                success, pred_pose, _ = pnp_solver.solve(
                    pred_coords[i].cpu(),
                    pred_confidence[i].cpu()
                )

                total_count += 1

                if success and pred_pose is not None:
                    success_count += 1

                    # 求逆得到相机到世界变换
                    pred_pose_inv = pnp_solver.invert_pose(pred_pose)
                    pred_translation = pred_pose_inv[:3, 3]

                    # 位置误差
                    pos_error = np.linalg.norm(pred_translation - gt_translation[i])
                    pos_errors.append(pos_error)

                    # 旋转误差
                    pred_rot = pred_pose_inv[:3, :3]
                    gt_rot = gt_pose[i, :3, :3]
                    rot_diff = pred_rot @ gt_rot.T
                    trace = np.trace(rot_diff)
                    angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
                    rot_errors.append(np.degrees(angle))

    # 统计
    results = {
        'success_rate': success_count / total_count,
        'median_pos': np.median(pos_errors) if pos_errors else float('inf'),
        'mean_pos': np.mean(pos_errors) if pos_errors else float('inf'),
        'median_rot': np.median(rot_errors) if rot_errors else float('inf'),
        'mean_rot': np.mean(rot_errors) if rot_errors else float('inf'),
    }

    # 计算不同阈值下的召回率
    thresholds = [(0.05, 5), (0.1, 10), (0.25, 10)]
    for pos_th, rot_th in thresholds:
        recall = sum(1 for p, r in zip(pos_errors, rot_errors)
                     if p < pos_th and r < rot_th) / len(pos_errors) if pos_errors else 0
        results[f'recall_{pos_th}m_{rot_th}deg'] = recall

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--scene', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--backbone', type=str, default='resnet34')
    parser.add_argument('--batch_size', type=int, default=8)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Model
    model = SceneCoordinateNet(backbone_name=args.backbone).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")

    # Data
    test_set = get_sc_dataset(
        '7scenes', args.data_root, args.scene, 'test',
        image_size=(480, 640), output_size=(60, 80), augment=False
    )
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    # PnP Solver
    intrinsics = np.array([
        [585.0, 0.0, 320.0],
        [0.0, 585.0, 240.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)

    pnp_solver = PnPSolver(intrinsics, subsample=8)

    # Evaluate
    results = evaluate(model, test_loader, pnp_solver, device)

    print("\n" + "=" * 50)
    print(f"Results for {args.scene}")
    print("=" * 50)
    print(f"Success Rate: {results['success_rate']:.1%}")
    print(f"Position Error: {results['median_pos'] * 100:.2f}cm (median)")
    print(f"Rotation Error: {results['median_rot']:.2f}° (median)")
    print(f"Recall (5cm, 5°): {results.get('recall_0.05m_5deg', 0):.1%}")
    print(f"Recall (10cm, 10°): {results.get('recall_0.1m_10deg', 0):.1%}")


if __name__ == '__main__':
    main()