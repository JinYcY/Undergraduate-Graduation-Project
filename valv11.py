from ultralytics import YOLO

# 1. 加载训练好的最优权重（训练结果默认存在runs/detect/[训练名]/weights/best.pt）
# 替换为你实际的best.pt路径，比如 runs/detect/train8/weights/best.pt

model = YOLO("/root/ultralytics-8.3.27/runs/detect/train56/weights/best.pt")

# 2. 在测试集上验证性能（核心：split='test' 指定评估测试集）
results = model.val(
    data="/root/ultralytics-8.3.27/smoke.yaml",  # 你的smoke.yaml路径
    split="test",                              # 必须指定！否则默认评估val集
    imgsz=640,                                 # 和训练时一致
    batch=8,                                   # 根据GPU显存调整
    device=0,                                  # Linux下指定GPU
    plots=True                                 # 生成混淆矩阵、PR曲线等可视化图
)

# 3. 打印核心指标（可选，终端也会自动输出）
# print(f"测试集mAP@0.5: {results.box.map50:.4f}")  # 核心指标，越高越好
# print(f"测试集精确率: {results.box.mp:.4f}")     # 精确率
# print(f"测试集召回率: {results.box.mr:.4f}")     # 召回率