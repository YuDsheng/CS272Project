import os
import re
import csv
import glob

# ================= 配置区域 =================
# 基础路径 (请确保指向包含 7scenes 文件夹的上级目录)
BASE_SAVE_ROOT = "./checkpoints/exhaustive_ablations"

# 场景列表
ALL_SCENES = ["chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"]

# 输出文件名
OUTPUT_FILE = "ablation_results_all_metrics.csv"


# ===========================================

def extract_metrics(file_path):
    """从 test_results.txt 中提取所有关键指标"""
    # 初始化所有指标为 None (或 "N/A")
    metrics = {
        "median_pos": None,
        "median_ori": None,
        "acc_5cm_5deg": None,
        "acc_10cm_10deg": None,
        "acc_025m_2deg": None,
        "acc_05m_5deg": None,
        "acc_5m_10deg": None
    }

    if not os.path.exists(file_path):
        return metrics

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

            # 1. 匹配中位数误差
            # 格式: Median: 0.178m, 11.468°
            m_match = re.search(r"Median:\s*([\d.]+)m,\s*([\d.]+)°", content)
            if m_match:
                metrics["median_pos"] = m_match.group(1)
                metrics["median_ori"] = m_match.group(2)

            # 2. 匹配各种精度
            # 使用列表定义正则模式，方便扩展
            # 注意: 正则中的 \. 需要转义，\s* 处理空格
            patterns = [
                ("acc_5cm_5deg", r"Acc\(5cm, 5°\s*\):\s*([\d.]+)%"),
                ("acc_10cm_10deg", r"Acc\(10cm, 10°\s*\):\s*([\d.]+)%"),
                ("acc_025m_2deg", r"Acc\(0\.25m, 2°\s*\):\s*([\d.]+)%"),
                ("acc_05m_5deg", r"Acc\(0\.5m, 5°\s*\):\s*([\d.]+)%"),
                ("acc_5m_10deg", r"Acc\(5m, 10°\s*\):\s*([\d.]+)%")
            ]

            for key, pattern in patterns:
                match = re.search(pattern, content)
                if match:
                    metrics[key] = match.group(1)

    except Exception as e:
        print(f"读取文件出错 {file_path}: {e}")

    return metrics


def parse_exp_config(exp_name):
    """
    智能解析实验名称，拆解为详细配置
    """
    config = {
        "Backbone": "Unknown",
        "Attention": "None",
        "Head": "None",
        "Loss": "Fixed",
        "Rot_Rep": "Quat"
    }

    if "baseline" in exp_name.lower():
        if "R18" in exp_name:
            config["Backbone"] = "R18"
        elif "R34" in exp_name:
            config["Backbone"] = "R34"
        elif "R50" in exp_name:
            config["Backbone"] = "R50"
        return config

    parts = exp_name.split('_')

    if len(parts) > 0: config["Backbone"] = parts[0]
    if len(parts) > 1:
        attn = parts[1].upper()
        if attn in ['CBAM', 'COORD', 'NONE']: config["Attention"] = attn

    if len(parts) > 2:
        head = parts[2].upper()
        if head in ['MLP', 'TRANSFORMER']: config["Head"] = head

    if "learnLW" in exp_name: config["Loss"] = "Learn"
    if "6d" in exp_name.lower(): config["Rot_Rep"] = "6D"

    return config


# ================= 主程序 =================

print(f"正在扫描路径: {BASE_SAVE_ROOT}")
print(f"结果将保存至: {OUTPUT_FILE}")

# 定义扩展后的 CSV 表头
header = [
    "Scene",
    "Exp_Name",
    "Backbone",
    "Attention",
    "Head",
    "Loss",
    "Rot_Rep",
    "Med_Pos(m)",
    "Med_Ori(deg)",
    "Acc_5cm_5deg(%)",  # 新增
    "Acc_10cm_10deg(%)",  # 新增
    "Acc_0.25m_2deg(%)",  # 新增
    "Acc_0.5m_5deg(%)",  # 新增
    "Acc_5m_10deg(%)"  # 新增
]

processed_count = 0

with open(OUTPUT_FILE, "w", newline="", encoding='utf-8-sig') as f:
    writer = csv.writer(f)
    writer.writerow(header)

    for scene in ALL_SCENES:
        scene_dir = os.path.join(BASE_SAVE_ROOT, "7scenes", scene)

        if not os.path.exists(scene_dir):
            continue

        exp_folders = sorted(os.listdir(scene_dir))

        for exp_name in exp_folders:
            exp_path = os.path.join(scene_dir, exp_name)

            if not os.path.isdir(exp_path):
                continue

            # 1. 提取所有指标
            res_file = os.path.join(exp_path, "test_results.txt")
            metrics = extract_metrics(res_file)

            if metrics["median_pos"] is None:
                continue

            # 2. 解析配置
            config = parse_exp_config(exp_name)

            # 3. 写入行 (包含所有新指标)
            row = [
                scene,
                exp_name,
                config["Backbone"],
                config["Attention"],
                config["Head"],
                config["Loss"],
                config["Rot_Rep"],
                metrics["median_pos"],
                metrics["median_ori"],
                metrics["acc_5cm_5deg"],
                metrics["acc_10cm_10deg"],
                metrics["acc_025m_2deg"],
                metrics["acc_05m_5deg"],
                metrics["acc_5m_10deg"]
            ]
            writer.writerow(row)
            processed_count += 1

print(f"✅ 处理完成！共生成 {processed_count} 条数据。")
print(f"📄 请查看文件: {OUTPUT_FILE}")