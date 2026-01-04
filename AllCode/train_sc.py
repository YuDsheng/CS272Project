import argparse
import os
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from models.scene_coord_net import SceneCoordinateNet
from data_loader.dataset_sc import get_sc_dataset
from utils.loss_sc import SceneCoordinateLoss, AdaptiveSceneCoordinateLoss
from utils.trainer_sc import SceneCoordTrainer


def get_args():
    parser = argparse.ArgumentParser(description='Scene Coordinate Regression Training')

    # Data
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--scene', type=str, default='chess')

    # Output
    parser.add_argument('--save_root', type=str, default='./checkpoints_sc')
    parser.add_argument('--log_root', type=str, default='./logs_sc')
    parser.add_argument('--exp_name', type=str, default='')

    # Model
    parser.add_argument('--backbone', type=str, default='resnet34')
    parser.add_argument('--fpn_channels', type=int, default=256)

    # Training
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--grad_clip', type=float, default=1.0)

    # Loss
    parser.add_argument('--adaptive_loss', action='store_true')
    parser.add_argument('--reproj_weight', type=float, default=0.1)
    parser.add_argument('--conf_weight', type=float, default=0.01)

    # Other
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', type=str, default='')

    return parser.parse_args()


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    args = get_args()
    set_seed(args.seed)

    # ==================== Paths ====================
    exp_name = args.exp_name if args.exp_name else f"{args.backbone}_sc"
    save_dir = os.path.join(args.save_root, args.scene, exp_name)
    log_dir = os.path.join(args.log_root, args.scene, exp_name)
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # ==================== Device ====================
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # ==================== Data ====================
    print("Loading datasets...")

    # 图像和输出尺寸
    image_size = (480, 640)
    output_size = (60, 80)  # 1/8 分辨率

    train_set = get_sc_dataset(
        '7scenes', args.data_root, args.scene, 'train',
        image_size=image_size, output_size=output_size, augment=True
    )
    val_set = get_sc_dataset(
        '7scenes', args.data_root, args.scene, 'test',
        image_size=image_size, output_size=output_size, augment=False
    )

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    print(f"Train: {len(train_set)}, Val: {len(val_set)}")

    # ==================== Model ====================
    print(f"Building model ({args.backbone})...")

    model = SceneCoordinateNet(
        backbone_name=args.backbone,
        pretrained=True,
        fpn_channels=args.fpn_channels,
        output_subsample=8,
    ).to(device)

    # 参数统计
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}, Trainable: {trainable_params:,}")

    # ==================== Loss ====================
    if args.adaptive_loss:
        criterion = AdaptiveSceneCoordinateLoss(
            reprojection_weight=args.reproj_weight,
            confidence_weight=args.conf_weight,
        ).to(device)
    else:
        criterion = SceneCoordinateLoss(
            reprojection_weight=args.reproj_weight,
            confidence_weight=args.conf_weight,
        ).to(device)

    # ==================== Optimizer ====================
    # 分层学习率
    backbone_params = []
    head_params = []

    for name, param in model.named_parameters():
        if 'layer' in name or 'stem' in name:
            backbone_params.append(param)
        else:
            head_params.append(param)

    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': args.lr * 0.1},
        {'params': head_params, 'lr': args.lr},
    ], weight_decay=args.weight_decay)

    # 添加损失函数的可学习参数
    if args.adaptive_loss:
        optimizer.add_param_group({
            'params': criterion.parameters(),
            'lr': args.lr
        })

    # Scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    # ==================== Resume ====================
    start_epoch = 1
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"Loading checkpoint: {args.resume}")
            ckpt = torch.load(args.resume, map_location=device)
            model.load_state_dict(ckpt['model_state_dict'])
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            if ckpt.get('scheduler_state_dict'):
                scheduler.load_state_dict(ckpt['scheduler_state_dict'])
            start_epoch = ckpt.get('epoch', 0) + 1

    # ==================== 7-Scenes 内参 ====================
    intrinsics = np.array([
        [585.0, 0.0, 320.0],
        [0.0, 585.0, 240.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)

    # 根据图像缩放调整
    scale_x = image_size[1] / 640
    scale_y = image_size[0] / 480
    intrinsics[0, 0] *= scale_x
    intrinsics[1, 1] *= scale_y
    intrinsics[0, 2] *= scale_x
    intrinsics[1, 2] *= scale_y

    # ==================== Trainer ====================
    writer = SummaryWriter(log_dir)

    trainer = SceneCoordTrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        writer=writer,
        save_dir=save_dir,
        intrinsics=intrinsics,
        grad_clip=args.grad_clip,
        pnp_subsample=8,
    )

    # ==================== Training ====================
    print(f"\n{'=' * 60}")
    print(f"Training Scene Coordinate Regression")
    print(f"Scene: {args.scene}")
    print(f"Epochs: {args.epochs}")
    print(f"{'=' * 60}\n")

    for epoch in range(start_epoch, args.epochs + 1):
        trainer.train_epoch(train_loader, epoch)
        trainer.validate(val_loader, epoch)
        scheduler.step()

        # 记录学习率
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)

    writer.close()
    print("\n✅ Training Complete!")
    print(f"Best Position Error: {trainer.best_pos_error:.4f}m")
    print(f"Best Rotation Error: {trainer.best_rot_error:.2f}°")


if __name__ == '__main__':
    main()