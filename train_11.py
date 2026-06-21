import sys
import argparse
import os

# sys.path.append('/root/ultralyticsPro/') # Path 以Autodl为例

from ultralytics import YOLO

def main(opt):
    yaml = opt.cfg
    # base_weights_path = "/root/ultralytics-8.3.27/runs/detect/train31/weights/last.pt"
    # model = YOLO("/root/ultralytics-8.3.27/ultralytics/cfg/models/11/yolo11-CBAM.yaml").load(base_weights_path)
    
    model = YOLO("/root/ultralytics-8.3.27/ultralytics/cfg/models/11/yolo11-CBAM-MSECA.yaml") # 直接加载yaml文件训练
    
    # model = YOLO("/root/ultralytics-8.3.27/ultralytics/cfg/models/v5/yolov5.yaml") # 直接加载yaml文件训练
    # model = YOLO(weights)  # 直接加载权重文件进行训练
    # model = YOLO(yaml).load(weights) # 加载yaml配置文件的同时，加载权重进行训练

    model.info()

    results = model.train(data='/root/ultralytics-8.3.27/smoke.yaml',  # 训练参数均可以重新设置
                        epochs=70, 
                        imgsz=640, 
                        workers=8, 
                        batch=8,
                        patience=10,
                        # resume=False,
                        # close_mosaic=0,
                        # freeze=10,
                        # 数据增强
                        # degrees=5.0,
                        # translate=0.1,
                        # copy_paste=0.1, 
                        # hsv_h=0.05,          # HSV色调±5%（取消注释启用）
                        # hsv_s=0.02,           # HSV饱和度±20%（取消注释启用）
                        # hsv_v=0.02,           # HSV明度±20%（取消注释启用）
                        # verbose=True,  # 打印详细训练日志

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