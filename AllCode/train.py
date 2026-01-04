import argparse
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# Import modules - 更新导入
from models.posenet import EnhancedPoseNet, create_model, PoseLoss
from data_loader.dataset import get_dataset
from utils.trainer import Trainer


def get_args():
    parser = argparse.ArgumentParser(description='Enhanced PoseNet Training Script')

    # ==================== Path Arguments ====================
    parser.add_argument('--dataset', type=str, default='7scenes', choices=['7scenes', 'aachen'])
    parser.add_argument('--data_root', type=str, required=True, help='Path to dataset root folder')
    parser.add_argument('--scene', type=str, default='chess', help='Scene name (only for 7-scenes)')
    parser.add_argument('--nvm_file', type=str, default='', help='Path to NVM file (only for Aachen)')

    # ==================== Output Arguments ====================
    parser.add_argument('--save_root', type=str, default='./checkpoints', help='Root dir to save models')
    parser.add_argument('--log_root', type=str, default='./logs', help='Root dir for tensorboard logs')
    parser.add_argument('--exp_name', type=str, default='', help='Experiment name for saving')

    # ==================== Model Architecture ====================
    parser.add_argument('--backbone', type=str, default='resnet34',
                        choices=['resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152',
                                 'wide_resnet50_2', 'wide_resnet101_2'],
                        help='Backbone architecture')
    parser.add_argument('--attention', type=str, default='cbam',
                        choices=['cbam', 'coord', 'none'],
                        help='Attention mechanism type')
    parser.add_argument('--use_multiscale', action='store_true', default=True,
                        help='Use multi-scale feature fusion')
    parser.add_argument('--no_multiscale', action='store_false', dest='use_multiscale',
                        help='Disable multi-scale feature fusion')
    parser.add_argument('--fusion_type', type=str, default='fpn',
                        choices=['fpn', 'adaptive'],
                        help='Feature fusion type')
    parser.add_argument('--rotation_type', type=str, default='6d',
                        choices=['6d', 'quaternion'],
                        help='Rotation representation type')
    parser.add_argument('--head_type', type=str, default='mlp',
                        choices=['mlp', 'transformer'],
                        help='Regression head type')
    parser.add_argument('--predict_uncertainty', action='store_true', default=False,
                        help='Predict pose uncertainty')
    parser.add_argument('--dropout', type=float, default=0.5, help='Dropout probability')

    # ==================== Training Hyperparameters ====================
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-4, help='Initial learning rate')
    parser.add_argument('--backbone_lr_factor', type=float, default=0.1,
                        help='Learning rate factor for backbone (relative to base lr)')
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--grad_clip', type=float, default=1.0, help='Gradient clipping value')

    # ==================== Loss Configuration ====================
    parser.add_argument('--learn_loss_weights', action='store_true', default=False,
                        help='Learn loss weights automatically')
    parser.add_argument('--pos_weight', type=float, default=1.0, help='Position loss weight')
    parser.add_argument('--rot_weight', type=float, default=100.0, help='Rotation loss weight')

    # ==================== Scheduler ====================
    parser.add_argument('--scheduler', type=str, default='plateau',
                        choices=['plateau', 'cosine', 'step', 'warmup_cosine'],
                        help='Learning rate scheduler')
    parser.add_argument('--warmup_epochs', type=int, default=5, help='Warmup epochs')
    parser.add_argument('--min_lr', type=float, default=1e-6, help='Minimum learning rate')

    # ==================== Other ====================
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--resume', type=str, default='', help='Path to checkpoint to resume from')
    parser.add_argument('--eval_only', action='store_true', help='Only run evaluation')

    return parser.parse_args()


def set_seed(seed):
    """设置随机种子以保证可复现性"""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_parameter_groups(model, args):
    """
    创建参数组，对backbone使用更小的学习率
    """
    backbone_params = []
    head_params = []

    backbone_names = ['stem', 'layer1', 'layer2', 'layer3', 'layer4']

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        is_backbone = any(bn in name for bn in backbone_names)
        if is_backbone:
            backbone_params.append(param)
        else:
            head_params.append(param)

    param_groups = [
        {'params': backbone_params, 'lr': args.lr * args.backbone_lr_factor, 'name': 'backbone'},
        {'params': head_params, 'lr': args.lr, 'name': 'head'},
    ]

    return param_groups


def get_scheduler(optimizer, args, steps_per_epoch=None):
    """创建学习率调度器"""
    if args.scheduler == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, min_lr=args.min_lr
        )
    elif args.scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.min_lr
        )
    elif args.scheduler == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=30, gamma=0.5
        )
    elif args.scheduler == 'warmup_cosine':
        # Warmup + Cosine Annealing
        from torch.optim.lr_scheduler import LambdaLR
        import math

        def lr_lambda(epoch):
            if epoch < args.warmup_epochs:
                return epoch / args.warmup_epochs
            else:
                progress = (epoch - args.warmup_epochs) / (args.epochs - args.warmup_epochs)
                return 0.5 * (1 + math.cos(math.pi * progress))

        scheduler = LambdaLR(optimizer, lr_lambda)
    else:
        raise ValueError(f"Unknown scheduler: {args.scheduler}")

    return scheduler


def print_config(args, model):
    """打印配置信息"""
    print("\n" + "=" * 60)
    print("TRAINING CONFIGURATION")
    print("=" * 60)

    # Dataset info
    print(f"\n📦 Dataset: {args.dataset}")
    if args.dataset == '7scenes':
        print(f"   Scene: {args.scene}")

    # Model architecture
    print(f"\n🏗️  Model Architecture:")
    print(f"   Backbone: {args.backbone}")
    print(f"   Attention: {args.attention}")
    print(f"   Multi-scale: {args.use_multiscale}")
    if args.use_multiscale:
        print(f"   Fusion Type: {args.fusion_type}")
    print(f"   Rotation Type: {args.rotation_type}")
    print(f"   Head Type: {args.head_type}")
    print(f"   Uncertainty: {args.predict_uncertainty}")
    print(f"   Dropout: {args.dropout}")

    # Training params
    print(f"\n⚙️  Training Parameters:")
    print(f"   Batch Size: {args.batch_size}")
    print(f"   Epochs: {args.epochs}")
    print(f"   Base LR: {args.lr}")
    print(f"   Backbone LR Factor: {args.backbone_lr_factor}")
    print(f"   Weight Decay: {args.weight_decay}")
    print(f"   Scheduler: {args.scheduler}")
    print(f"   Gradient Clip: {args.grad_clip}")

    # Model stats
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n📊 Model Statistics:")
    print(f"   Total Parameters: {total_params:,}")
    print(f"   Trainable Parameters: {trainable_params:,}")

    print("=" * 60 + "\n")


def main():
    args = get_args()

    # 设置随机种子
    set_seed(args.seed)

    # ==================== 1. 定义保存路径 ====================
    if args.dataset == '7scenes':
        sub_dir = os.path.join(args.dataset, args.scene)
    else:
        sub_dir = args.dataset

    # 添加实验名称
    if args.exp_name:
        sub_dir = os.path.join(sub_dir, args.exp_name)
    else:
        # 自动生成实验名称
        exp_name = f"{args.backbone}_{args.attention}_{args.rotation_type}"
        if args.use_multiscale:
            exp_name += f"_{args.fusion_type}"
        sub_dir = os.path.join(sub_dir, exp_name)

    save_dir = os.path.join(args.save_root, sub_dir)
    log_dir = os.path.join(args.log_root, sub_dir)
    log_dir = os.path.normpath(log_dir)
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # ==================== 2. 设置设备 ====================
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ==================== 3. 准备数据集 ====================
    print("\nLoading datasets...")
    train_set = get_dataset(
        args.dataset, args.data_root, mode='train',
        scene=args.scene, nvm_file=args.nvm_file
    )
    val_set = get_dataset(
        args.dataset, args.data_root, mode='val',
        scene=args.scene, nvm_file=args.nvm_file
    )

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True  # 避免batch size为1时BatchNorm出问题
    )

    if len(val_set) > 0:
        val_loader = DataLoader(
            val_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True
        )
    else:
        print("[Warning] Validation dataset is empty. Validation will be skipped.")
        val_loader = None

    print(f"Train samples: {len(train_set)}")
    print(f"Val samples: {len(val_set)}")

    # ==================== 4. 初始化模型 ====================
    print(f"\nInitializing Enhanced PoseNet...")

    model_config = {
        'backbone_name': args.backbone,
        'pretrained': True,
        'dropout_p': args.dropout,
        'attention_type': args.attention,
        'use_multiscale': args.use_multiscale,
        'fusion_type': args.fusion_type,
        'rotation_type': args.rotation_type,
        'head_type': args.head_type,
        'predict_uncertainty': args.predict_uncertainty,
    }

    model = create_model(model_config).to(device)

    # ==================== 5. 初始化损失函数 ====================
    criterion = PoseLoss(
        learn_weights=args.learn_loss_weights,
        use_uncertainty=args.predict_uncertainty,
        rotation_type=args.rotation_type,
        pos_weight=args.pos_weight,
        rot_weight=args.rot_weight,
    ).to(device)

    # ==================== 6. 优化器 ====================
    # 使用分层学习率
    param_groups = get_parameter_groups(model, args)

    # 添加损失函数的可学习参数
    if args.learn_loss_weights:
        param_groups.append({
            'params': criterion.parameters(),
            'lr': args.lr,
            'name': 'loss_weights'
        })

    optimizer = optim.AdamW(
        param_groups,
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999)
    )

    # ==================== 7. 学习率调度器 ====================
    scheduler = get_scheduler(optimizer, args, len(train_loader))

    # ==================== 8. 恢复训练（可选）====================
    start_epoch = 1
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"Loading checkpoint: {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint.get('epoch', 0) + 1
            print(f"Resumed from epoch {start_epoch - 1}")
        else:
            print(f"[Warning] Checkpoint not found: {args.resume}")

    # ==================== 9. 打印配置 ====================
    print_config(args, model)

    # ==================== 10. 初始化 Trainer ====================
    writer = SummaryWriter(log_dir=log_dir)

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        writer=writer,
        save_dir=save_dir,
        grad_clip=args.grad_clip,
        rotation_type=args.rotation_type,
        predict_uncertainty=args.predict_uncertainty,
    )

    # ==================== 11. 仅评估模式 ====================
    if args.eval_only:
        if val_loader is not None:
            trainer.validate(val_loader, epoch=0)
        else:
            print("No validation set available for evaluation.")
        return

    # ==================== 12. 训练循环 ====================
    is_val_available = (val_loader is not None)
    print("\n🚀 Starting Training...\n")

    for epoch in range(start_epoch, args.epochs + 1):
        # 训练一个 epoch
        train_loss = trainer.train_epoch(
            train_loader,
            epoch,
            save_best_by_loss=(not is_val_available)
        )

        # 验证
        if is_val_available:
            val_loss = trainer.validate(val_loader, epoch)

            # 更新学习率
            if args.scheduler == 'plateau':
                scheduler.step(val_loss)
            else:
                scheduler.step()
        else:
            if args.scheduler == 'plateau':
                scheduler.step(train_loss)
            else:
                scheduler.step()

        # 记录学习率
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('Learning_Rate', current_lr, epoch)

    writer.close()
    print("\n✅ Training Finished!")
    print(f"Best model saved to: {save_dir}")


if __name__ == '__main__':
    main()