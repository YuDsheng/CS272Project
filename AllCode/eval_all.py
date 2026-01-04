import os
import subprocess
import re

# --- 配置区域 ---
PYTHON_EXEC = "python"  # 或者你的 conda python 路径
DATA_ROOT = r"./datasets/7scenes"
CHECKPOINT_ROOT = r"./checkpoints_final"  # 训练时保存模型的根目录
BACKBONE = "resnet101"

SCENES = ['chess', 'fire', 'heads', 'office', 'pumpkin', 'redkitchen', 'stairs']


def parse_output(output_str):
    """从 eval.py 的输出文本中提取中位数误差"""
    # 寻找 "Median Error: 0.1234m / 5.6789°" 这样的字符串
    match = re.search(r"Median Error:\s+([0-9.]+)[a-z]+\s+/\s+([0-9.]+)", output_str)
    if match:
        return float(match.group(1)), float(match.group(2))
    return None, None


def main():
    print(f"🚀 Starting Batch Evaluation on 7-Scenes...")
    print(f"Data Root: {DATA_ROOT}")
    print(f"Model Root: {CHECKPOINT_ROOT}\n")

    results = {}

    for scene in SCENES:
        # 自动推断模型路径: checkpoints_final/7scenes/chess/best_model.pth
        # 注意：这取决于你 train.py 里的保存路径逻辑
        model_path = os.path.join(CHECKPOINT_ROOT, "7scenes", scene, "best_model.pth")

        if not os.path.exists(model_path):
            print(f"⚠️  Skipping {scene}: Model not found at {model_path}")
            continue

        cmd = [
            PYTHON_EXEC, "eval.py",
            "--data_root", DATA_ROOT,
            "--scene", scene,
            "--model_path", model_path,
            "--backbone", BACKBONE
        ]

        try:
            # 运行 eval.py 并捕获输出
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            output = result.stdout

            # 打印实时输出
            print(output)

            # 解析关键指标用于最后汇总
            pos, ori = parse_output(output)
            if pos is not None:
                results[scene] = (pos, ori)

        except subprocess.CalledProcessError as e:
            print(f"❌ Error evaluating {scene}: {e.stderr}")

    # --- 最终汇总报告 ---
    print("\n" + "=" * 40)
    print("       FINAL SUMMARY (Median Error)")
    print("=" * 40)
    print(f"{'Scene':<15} | {'Pos (m)':<10} | {'Ori (deg)':<10}")
    print("-" * 40)

    avg_pos = 0
    avg_ori = 0
    count = 0

    for scene in SCENES:
        if scene in results:
            p, o = results[scene]
            print(f"{scene:<15} | {p:<10.4f} | {o:<10.4f}")
            avg_pos += p
            avg_ori += o
            count += 1
        else:
            print(f"{scene:<15} | {'N/A':<10} | {'N/A':<10}")

    print("-" * 40)
    if count > 0:
        print(f"{'AVERAGE':<15} | {avg_pos / count:<10.4f} | {avg_ori / count:<10.4f}")
    print("=" * 40)


if __name__ == '__main__':
    main()