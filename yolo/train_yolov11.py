#!/usr/bin/env python3
"""
YOLOv11水面分割模型训练脚本
使用预训练模型进行迁移学习
"""

import os
import torch
from ultralytics import YOLO
import argparse
import yaml
import time
from datetime import timedelta

def main():
    parser = argparse.ArgumentParser(description='YOLOv11水面分割模型训练')
    parser.add_argument('--model', type=str, default='yolo11m-seg.pt', 
                       help='预训练模型名称: yolo11s-seg.pt, yolo11m-seg.pt, yolo11l-seg.pt, yolo11x-seg.pt')
    parser.add_argument('--epochs', type=int, default=40, help='训练轮数')
    parser.add_argument('--imgsz', type=int, default=640, help='输入图像尺寸')
    parser.add_argument('--batch', type=int, default=16, help='批次大小')
    parser.add_argument('--workers', type=int, default=4, help='数据加载工作进程数')
    parser.add_argument('--lr', type=float, default=0.01, help='学习率')
    parser.add_argument('--device', type=str, default='auto', help='训练设备: auto (自动检测), 0 (GPU), cpu')
    parser.add_argument('--patience', type=int, default=50, help='早停耐心值')
    parser.add_argument('--save-period', type=int, default=10, help='保存周期')
    
    args = parser.parse_args()
    
    # 自动检测设备
    if args.device == 'auto':
        if torch.cuda.is_available():
            args.device = '0'
            print("✓ 检测到CUDA GPU，使用GPU进行训练")
        else:
            args.device = 'cpu'
            print("⚠ 未检测到CUDA GPU，使用CPU进行训练")
    
    print("=== YOLOv11水面分割模型训练 ===")
    print(f"模型: {args.model}")
    print(f"轮数: {args.epochs}")
    print(f"图像尺寸: {args.imgsz}")
    print(f"批次大小: {args.batch}")
    print(f"学习率: {args.lr}")
    print(f"设备: {args.device}")
    
    # 检查数据集配置
    dataset_yaml = r'E:\WaterSegmentation\yolo\dataset.yaml'
    if not os.path.exists(dataset_yaml):
        print(f"错误: 数据集配置文件 {dataset_yaml} 不存在")
        return
    
    # 加载预训练模型
    print(f"加载预训练模型")
    try:
        model = YOLO('E:\WaterSegmentation\yolo\yolo11m-seg.pt')
        print("✓ 模型加载成功")
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        return
    
    # 训练配置（直接使用命令行参数和默认配置）
    train_config = {
        'data': dataset_yaml,
        'epochs': args.epochs,
        'imgsz': args.imgsz,
        'batch': args.batch,
        'workers': args.workers,
        'lr0': args.lr,
        'device': args.device,
        'patience': args.patience,
        'save_period': args.save_period,
        'project': 'runs',
        'name': 'yolo_waterseg',
        'exist_ok': True,
        'verbose': False,  # 关闭详细进度条显示
        'save': True,
        'save_json': True,
        'single_cls': True,  # 单类别训练
        'overlap_mask': True,
        'mask_ratio': 4,
        # 数据增强配置
        'augment': True,
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'degrees': 0.0,
        'translate': 0.1,
        'scale': 0.5,
        'shear': 0.0,
        'perspective': 0.0,
        'flipud': 0.0,
        'fliplr': 0.5,
        'mosaic': 1.0,
        'mixup': 0.0,
        'copy_paste': 0.0,
        # 优化器配置
        'optimizer': 'auto',
        'weight_decay': 0.0005,
        'warmup_epochs': 3.0,
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
    }
    
    print("开始训练...")
    
    # 记录训练开始时间
    start_time = time.time()
    
    try:
        # 开始训练
        results = model.train(**train_config)
        
        print("\n=== 训练完成 ===")
        print(f"最佳模型保存在: {model.save_dir}/weights/best.pt")
        
        # 验证模型
        print("\n开始模型验证...")
        val_results = model.val()
        
        # 计算训练总时间
        end_time = time.time()
        total_time = end_time - start_time
        
        print("\n=== 训练统计 ===")
        print(f"训练总时间: {timedelta(seconds=int(total_time))}")
        print(f"平均每轮时间: {timedelta(seconds=int(total_time/args.epochs))}")
        
        print("\n=== 验证结果 ===")
        print(f"mAP50: {val_results.box.map50:.4f}")
        print(f"mAP50-95: {val_results.box.map:.4f}")
        print(f"分割mAP50: {val_results.seg.map50:.4f}")
        print(f"分割mAP50-95: {val_results.seg.map:.4f}")
        
    except Exception as e:
        # 计算训练中断时间
        end_time = time.time()
        total_time = end_time - start_time
        
        print(f"\n训练过程中出现错误: {e}")
        print(f"训练已进行时间: {timedelta(seconds=int(total_time))}")
        return

if __name__ == "__main__":
    main()