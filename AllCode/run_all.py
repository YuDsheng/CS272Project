import os
import subprocess
import sys

# --- Configuration ---
# 请修改为你的真实路径
PYTHON_EXEC = sys.executable  # Automatically uses the current python environment
DATA_ROOT_7SCENES = r"./datasets/7scenes"
EPOCHS = "100"  # Set epochs for all tasks
backbone = "resnet34"

def run_7scenes():
    """Run training for all 7 scenes in 7-Scenes dataset"""
    scenes = [
        'chess',
        'fire',
        'heads',
        'office',
        'pumpkin',
        'redkitchen',
        'stairs'
    ]

    for scene in scenes:
        print(f"\n>>> Starting 7-Scenes Task: {scene} <<<\n")

        cmd = [
            PYTHON_EXEC, "train_sc.py",
            "--data_root", DATA_ROOT_7SCENES,
            "--scene", scene,
            "--backbone", backbone,
            "--epochs", EPOCHS,
            "--batch_size", "8",
        ]

        try:
            # check=True will raise an error if the command fails
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Error occurred in scene {scene}: {e}")
            # Continue to next scene even if one fails
            continue





if __name__ == '__main__':
    # Uncomment the tasks you want to run

    # 1. Run all 7-Scenes
    run_7scenes()

    print("All scheduled tasks completed.")