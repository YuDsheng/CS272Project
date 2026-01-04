import itertools

# 定义你想要测试的所有维度
backbones = ["resnet18", "resnet34", "resnet50"]
attentions = ["none", "cbam"]
fusions = ["none", "fpn"] # none 代表不带 --use_multiscale

experiments = []
for bb, attn, fs in itertools.product(backbones, attentions, fusions):
    extra = "--use_multiscale --fusion_type fpn" if fs == "fpn" else ""
    experiments.append({
        "name": f"{bb}_{attn}_fs-{fs}",
        "backbone": bb,
        "attn": attn,
        "rot": "6d",
        "extra": extra
    })

# 这会生成 3 * 2 * 2 = 12 组实验，覆盖所有核心组件的排列组合
print(experiments, len(experiments))