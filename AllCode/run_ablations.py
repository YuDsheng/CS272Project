import subprocess
import os
import itertools
import sys

# ================= 配置区 =================
DATA_ROOT = "./datasets/7scenes"
# SCENES = ["chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"]
# SCENES = ["chess", "fire", "heads", "office", "pumpkin", "redkitchen"]
SCENES = ["chess", "fire", "heads", "stairs"]
BASE_SAVE_ROOT = "./checkpoints/exhaustive_ablations"
EPOCHS = 100
# [建议] ResNet50 显存占用较大，如果只有 12G/16G 显存，建议调小为 64 或 32
BATCH_SIZE_R50 = 256
NUM_WORKERS = 8

DATASET_NAME = os.path.basename(os.path.normpath(DATA_ROOT))


def run_cmd(cmd):
    print(f"\n🚀 执行命令: {cmd}")
    ret = subprocess.run(cmd, shell=True)
    if ret.returncode != 0:
        print(f"❌ 命令执行失败，退出代码: {ret.returncode}")
        return False
    return True


def get_resume_arg(save_dir):
    """检测是否存在上次中断的检查点"""
    # [修复 1] trainer.py 保存的是 latest.pth，不是 last.pth
    ckpt_path = os.path.join(save_dir, 'latest.pth')
    if os.path.exists(ckpt_path):
        print(f"   🔄 检测到中断的训练，准备从 {ckpt_path} 恢复...")
        return f"--resume {ckpt_path}"
    return ""


def is_training_done(save_dir):
    return os.path.exists(os.path.join(save_dir, 'best_loss.pth'))


def is_testing_done(save_dir):
    return os.path.exists(os.path.join(save_dir, 'test_results.txt'))


# ================= Phase 1: 训练阶段 =================
def run_training_phase():
    print(f"\n{'#' * 40} PHASE 1: Training {'#' * 40}\n")

    for scene in SCENES:
        # --- Part 1: Baselines ---
        # 这里的 batch_size 根据显存情况调整
        for bb_name, bb_type, bs in [("R18_baseline", "resnet18", 256), ("R34_baseline", "resnet34", 128)]:
            exp_name = bb_name
            full_save_dir = os.path.join(BASE_SAVE_ROOT, DATASET_NAME, scene, exp_name)

            if is_training_done(full_save_dir): continue

            # [修复 2] 即使是 baseline，最好也显式传递 fusion_type 以防万一
            train_cmd = (
                f"python train.py --data_root {DATA_ROOT} --scene {scene} "
                f"--dataset {DATASET_NAME} "
                f"--backbone {bb_type} --no_multiscale --attention none --head_type mlp "
                f"--rotation_type quaternion --fusion_type fpn "
                f"--save_root {BASE_SAVE_ROOT} --exp_name {exp_name} "
                f"--epochs {EPOCHS} --batch_size {bs} --num_workers {NUM_WORKERS} "
                f"{get_resume_arg(full_save_dir)}"
            )
            run_cmd(train_cmd)

        # --- Part 2: ResNet50 Combinations ---
        combinations = itertools.product(
            ["none", "cbam", "coord"],  # attentions
            ["mlp", "transformer"],  # heads
            [True, False],  # learn_loss_weights
            ["6d", "quaternion"]  # rotations
        )

        for attn, head, learn_loss, rot in combinations:
            lw_str = "learnLW" if learn_loss else "fixedLW"
            exp_name = f"R50_{attn}_{head}_{lw_str}_{rot}"
            full_save_dir = os.path.join(BASE_SAVE_ROOT, DATASET_NAME, scene, exp_name)

            if is_training_done(full_save_dir): continue

            loss_arg = "--learn_loss_weights" if learn_loss else "--pos_weight 1.0 --rot_weight 100.0"

            train_cmd = (
                f"python train.py --data_root {DATA_ROOT} --scene {scene} "
                f"--dataset {DATASET_NAME} "
                f"--backbone resnet50 --no_multiscale "
                f"--attention {attn} --head_type {head} "
                f"--rotation_type {rot} {loss_arg} --fusion_type fpn "
                f"--save_root {BASE_SAVE_ROOT} --exp_name {exp_name} "
                f"--epochs {EPOCHS} --batch_size {BATCH_SIZE_R50} --num_workers {NUM_WORKERS} "
                f"{get_resume_arg(full_save_dir)}"
            )
            run_cmd(train_cmd)


# ================= Phase 2: 测试阶段 =================
def run_testing_phase():
    print(f"\n{'#' * 40} PHASE 2: Testing {'#' * 40}\n")

    for scene in SCENES:
        # --- Part 1: Baselines ---
        for bb_name, bb_type, _ in [("R18_baseline", "resnet18", 256), ("R34_baseline", "resnet34", 128)]:
            exp_name = bb_name
            full_save_dir = os.path.join(BASE_SAVE_ROOT, DATASET_NAME, scene, exp_name)

            if is_testing_done(full_save_dir): continue
            if not is_training_done(full_save_dir): continue

            # [修复 2] 补全 fusion_type 参数
            test_cmd = (
                f"python test.py --data_root {DATA_ROOT} --scene {scene} "
                f"--dataset {DATASET_NAME} "
                f"--save_dir {full_save_dir} --backbone {bb_type} "
                f"--rotation_type quaternion --fusion_type fpn "
                f"--no_multiscale --attention none --head_type mlp"
            )
            run_cmd(test_cmd)

        # --- Part 2: ResNet50 Combinations ---
        combinations = itertools.product(
            ["none", "cbam", "coord"], ["mlp", "transformer"], [True, False], ["6d", "quaternion"]
        )

        for attn, head, learn_loss, rot in combinations:
            lw_str = "learnLW" if learn_loss else "fixedLW"
            exp_name = f"R50_{attn}_{head}_{lw_str}_{rot}"
            full_save_dir = os.path.join(BASE_SAVE_ROOT, DATASET_NAME, scene, exp_name)

            # if is_testing_done(full_save_dir): continue
            if not is_training_done(full_save_dir): continue

            # [修复 2] 补全 fusion_type 参数
            test_cmd = (
                f"python test.py --data_root {DATA_ROOT} --scene {scene} "
                f"--dataset {DATASET_NAME} "
                f"--save_dir {full_save_dir} --backbone resnet50 "
                f"--rotation_type {rot} --fusion_type fpn "
                f"--no_multiscale --attention {attn} --head_type {head}"
            )
            run_cmd(test_cmd)


if __name__ == "__main__":
    # run_training_phase()
    run_testing_phase()