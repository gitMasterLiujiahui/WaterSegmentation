#!/usr/bin/env python3
"""
YOLOv11水面分割模型推理脚本
用于单张图像、视频或摄像头实时分割
"""

import os
import cv2
import numpy as np
from ultralytics import YOLO
import argparse
from pathlib import Path

def predict_image(model, image_path, output_dir='predictions', conf=0.25, iou=0.7):
    """预测单张图像"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载图像
    image = cv2.imread(image_path)
    if image is None:
        print(f"无法加载图像: {image_path}")
        return
    
    # 预测
    results = model.predict(image, conf=conf, iou=iou, save=True, save_dir=output_dir)
    
    # 显示结果信息（不显示图像窗口）
    for r in results:
        # 获取预测信息
        boxes = r.boxes
        masks = r.masks
        
        if boxes is not None:
            print(f"检测到 {len(boxes)} 个目标")
        if masks is not None:
            print(f"分割到 {len(masks)} 个区域")
    
    print(f"预测完成，结果保存在: {output_dir}")

def predict_video(model, video_path, output_dir='predictions', conf=0.25, iou=0.7):
    """预测视频"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频: {video_path}")
        return
    
    # 获取视频信息
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 创建输出视频
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    output_path = os.path.join(output_dir, 'output.mp4')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print("开始视频预测...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 预测
        results = model.predict(frame, conf=conf, iou=iou, verbose=False)
        
        # 绘制结果
        for r in results:
            frame_with_boxes = r.plot()
            out.write(frame_with_boxes)
    
    cap.release()
    out.release()
    print(f"视频预测完成，结果保存在: {output_path}")

def predict_webcam(model, conf=0.25, iou=0.7):
    """摄像头实时预测"""
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("无法打开摄像头")
        return
    
    print("开始摄像头实时预测 (按'q'退出)...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 预测
        results = model.predict(frame, conf=conf, iou=iou, verbose=False)
        
        # 绘制结果
        for r in results:
            frame_with_boxes = r.plot()
            cv2.imshow('实时水面分割', frame_with_boxes)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description='YOLOv11水面分割模型推理')
    parser.add_argument('--model', type=str, default=os.path.join(os.path.dirname(__file__), 'runs', 'yolo_waterseg', 'weights', 'best.pt'),
                       help='训练好的模型路径')
    parser.add_argument('--source', type=str, default=r'E:\WaterSegmentation\deeplabv3\data_split\train\images\cc8.jpg',
                       help='输入源: 图像路径、视频路径、摄像头(0)')
    parser.add_argument('--output', type=str, default='predictions',
                       help='输出目录')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='置信度阈值')
    parser.add_argument('--iou', type=float, default=0.7,
                       help='IOU阈值')
    
    args = parser.parse_args()
    
    # 加载模型
    print(f"加载模型: {args.model}")
    try:
        model = YOLO(args.model)
        print("✓ 模型加载成功")
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        return
    
    # 根据输入源类型进行预测
    if args.source == '0':
        # 摄像头预测
        predict_webcam(model, args.conf, args.iou)
    elif args.source.endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        # 图像预测
        predict_image(model, args.source, args.output, args.conf, args.iou)
    elif args.source.endswith(('.mp4', '.avi', '.mov')):
        # 视频预测
        predict_video(model, args.source, args.output, args.conf, args.iou)
    else:
        print("不支持的输入源格式")

if __name__ == "__main__":
    main()