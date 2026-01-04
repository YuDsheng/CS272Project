import argparse
import os
import glob
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm

# 导入你的模型定义
from models.posenet import PoseNet


# ==========================================
# 1. Aachen Query Dataset (No Labels)
# ==========================================
class AachenQueryDataset(Dataset):
    """
    专门用于加载 Aachen Query 图像的 Dataset。
    不读取 NVM 文件，也不需要 Pose 标签。
    会自动搜索 root_dir 下的所有 .jpg 文件 (包括子文件夹 day/night)。
    """

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform

        # 1. 递归搜索所有 jpg 图片
        # Aachen 的 query 通常分布在 query/day 和 query/night 下
        search_pattern = os.path.join(root_dir, '**', '*.jpg')
        self.image_paths = sorted(glob.glob(search_pattern, recursive=True))

        if len(self.image_paths) == 0:
            # 尝试搜索 png
            search_pattern = os.path.join(root_dir, '**', '*.png')
            self.image_paths = sorted(glob.glob(search_pattern, recursive=True))

        if len(self.image_paths) == 0:
            raise ValueError(f"在 {root_dir} 下未找到任何图片 (.jpg/.png)")

        print(f"[Aachen Query] Found {len(self.image_paths)} images to infer.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]

        # Load Image
        image = Image.open(path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        # 获取相对路径作为文件名 (例如: "day/nexus5x/DSC_0001.jpg")
        # 这一步是为了让输出文件里的名字和提交要求匹配
        # 假设 root_dir 是 .../images_upright/query
        # 这里的逻辑是去掉 root_dir 的前缀
        rel_path = os.path.relpath(path, self.root_dir)
        # 统一把反斜杠转为正斜杠 (Windows兼容)
        rel_path = rel_path.replace('\\', '/')

        return image, rel_path


# ==========================================
# 2. Main Evaluation Logic
# ==========================================
def get_args():
    parser = argparse.ArgumentParser(description='Inference for Aachen (No Labels)')

    # 核心路径
    parser.add_argument('--data_root', type=str,
                        default='./datasets/Aachen/database_and_query_images/images_upright/query',
                        help='Path to the query images folder')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to the trained best_model.pth')
    parser.add_argument('--output_file', type=str, default='aachen_submission.txt',
                        help='Path to save the predictions')

    # 模型参数 (必须与训练时一致)
    parser.add_argument('--backbone', type=str, default='resnet34', help='Backbone: resnet18/34/50')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)

    return parser.parse_args()


def run_inference(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading model from: {args.model_path}")

    # 1. 准备模型
    model = PoseNet(backbone_name=args.backbone, pretrained=False).to(device)

    if os.path.isfile(args.model_path):
        checkpoint = torch.load(args.model_path, map_location=device)
        # 兼容 state_dict 加载
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    else:
        raise FileNotFoundError(f"Model file not found: {args.model_path}")

    model.eval()

    # 2. 准备数据
    # 使用与训练时相同的预处理
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    dataset = AachenQueryDataset(root_dir=args.data_root, transform=transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # 3. 预测循环
    results = []
    print(f"Starting inference on {device}...")

    with torch.no_grad():
        for images, names in tqdm(loader, desc="Inferring"):
            images = images.to(device)

            # 模型输出
            # 注意: 你的模型输出顺序是 pos, ori
            pred_pos, pred_ori = model(images)

            # 转移到 CPU
            pred_pos = pred_pos.cpu().numpy()
            pred_ori = pred_ori.cpu().numpy()

            for i in range(len(names)):
                name = names[i]

                # 提取预测值
                tx, ty, tz = pred_pos[i]
                # 注意: 你的模型输出的 Quaternion 顺序通常是 [qx, qy, qz, qw] (Scipy default)
                # 或者如果你在 PoseNet forward 里用了 F.normalize(ori)，它就是 normalized quaternion
                # 这里的 pred_ori[i] 是一个 4 维向量

                # 关键：我们需要按照 [qw, qx, qy, qz, tx, ty, tz] 的格式保存
                # 假设模型输出是 [qx, qy, qz, qw] (常见顺序)，我们需要调整为 [qw, qx, qy, qz]
                # 如果你的 PoseNet 输出就是 [qw, qx, qy, qz]，那就不需要动
                # 这里假设你的 PoseNet.py 是基于 torchvision ResNet 改的，通常线性层输出没有特定顺序，
                # 但我们在 dataset.py 里把 target 设为了 [qw, qx, qy, qz, ...],
                # 所以训练出来的模型输出的第一个维度对应 qw。

                # 既然我们在 Dataset 里强制统一成了 [qw, qx, qy, qz]，那么模型学到的也是 [qw, qx, qy, qz]
                qw, qx, qy, qz = pred_ori[i]

                # 格式化字符串 (Visual Localization Benchmark Format)
                # 格式: name qw qx qy qz tx ty tz
                line = f"{name} {qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f} {tx:.6f} {ty:.6f} {tz:.6f}"
                results.append(line)

    # 4. 保存结果
    with open(args.output_file, 'w') as f:
        # 写入 Header (可选，但有些评测脚本需要)
        # f.write("# name qw qx qy qz tx ty tz\n")
        for line in results:
            f.write(line + "\n")

    print(f"✅ Submission file saved to: {args.output_file}")
    print(f"Total predictions: {len(results)}")


if __name__ == '__main__':
    args = get_args()
    run_inference(args)