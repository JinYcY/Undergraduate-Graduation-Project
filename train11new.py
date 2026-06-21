import sys
import argparse
import os

from ultralytics import YOLO

def main(opt):
    # 关键1：加载已完成的last.pt作为预训练权重（而非断点恢复）
    last_pt_path = "/root/ultralytics-8.3.27/runs/detect/train49/weights/last.pt"
    # 方式1：加载yaml+预训练权重（推荐，和原训练配置一致）
    model = YOLO("/root/ultralytics-8.3.27/ultralytics/cfg/models/11/yolo11-ECA.yaml").load(last_pt_path)
    # 方式2：也可直接加载last.pt（效果一致）
    # model = YOLO(last_pt_path)
    
    model.info()

    # 关键2：训练参数调整（核心是resume=False + epochs=100）
    results = model.train(
        data='/root/ultralytics-8.3.27/smoke.yaml',
        epochs=30,          # 新增
        imgsz=640, 
        workers=8, 
        batch=8,
        patience=8,
        resume=False,       # 必须设为False！避免触发“训练完成”断言错误
        # optimizer='Adam', # 替换auto，手动指定优化器（可选SGD/Adam/AdamW）
        lr0=0.0001,         # 续训时可适当调低学习率（比如原lr0=0.001，续训用0.0001）
        lrf=0.01,
        # momentum=0.937,    # 动量（仅SGD/AdamW生效）
        weight_decay=0.0005,# 权重衰减（防止过拟合）
        cos_lr=True,      # 关闭余弦退火LR（保持线性衰减，如需开启设为True）
        close_mosaic=30,
        # freeze=10,
        # 数据增强参数（和原训练保持一致）
        # degrees=10.0,
        # translate=0.1,
        # copy_paste=0.1, 
        # hsv_h=0.05,
        # hsv_s=0.2,
        # hsv_v=0.2,
        # verbose=True,
    )

def parse_opt(known=False):
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, default='ultralytics/cfg/models/11/yolo11.yaml', help='initial weights path')
    parser.add_argument('--weights', type=str, default='', help='')

    opt = parser.parse_known_args()[0] if known else parser.parse_args()
    return opt

if __name__ == "__main__":
    opt = parse_opt()
    main(opt)