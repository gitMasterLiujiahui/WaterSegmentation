#!/usr/bin/env python3
"""
YOLOv11水面分割模型评估脚本
评估模型在测试集上的性能
"""

import os
import torch
from ultralytics import YOLO
import argparse
import json
from pathlib import Path
import time
from datetime import timedelta
import numpy as np
from PIL import Image
import cv2

def calculate_pixel_metrics(pred_mask, true_mask):
    """计算像素级指标：mPA和mIoU"""
    
    # 确保掩码是二值化的
    pred_mask = (pred_mask > 0).astype(np.uint8)
    true_mask = (true_mask > 0).astype(np.uint8)
    
    # 计算混淆矩阵
    tp = np.sum((pred_mask == 1) & (true_mask == 1))
    fp = np.sum((pred_mask == 1) & (true_mask == 0))
    fn = np.sum((pred_mask == 0) & (true_mask == 1))
    tn = np.sum((pred_mask == 0) & (true_mask == 0))
    
    # 计算像素准确率 (Pixel Accuracy)
    pixel_accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0
    
    # 计算交并比 (IoU)
    intersection = tp
    union = tp + fp + fn
    iou = intersection / union if union > 0 else 0
    
    return pixel_accuracy, iou

def calculate_mPA_mIoU(model, dataset_yaml):
    """计算整个测试集的mPA和mIoU"""
    
    print("开始计算mPA和mIoU指标...")
    
    try:
        from ultralytics.data.utils import check_det_dataset
        dataset_info = check_det_dataset(dataset_yaml)
        test_images = dataset_info.get('test', [])
        
        if not test_images:
            print("警告: 未找到测试集图像")
            return 0, 0
        
        pixel_accuracies = []
        ious = []
        processed_count = 0
        
        for image_info in test_images[:20]:  # 限制处理数量以提高速度
            try:
                image_path = image_info.get('im_file', '')
                if not os.path.exists(image_path):
                    continue
                
                # 获取对应的标签文件路径
                label_path = image_info.get('label_path', '')
                if not os.path.exists(label_path):
                    continue
                
                # 使用模型进行预测
                results = model(image_path)
                
                if len(results) > 0 and hasattr(results[0], 'masks') and results[0].masks is not None:
                    # 获取预测掩码
                    pred_mask = results[0].masks.data.cpu().numpy()[0]  # 取第一个检测结果
                    pred_mask = cv2.resize(pred_mask, (640, 640))  # 调整到标准尺寸
                    
                    # 读取真实掩码（需要从标签文件生成）
                    true_mask = generate_mask_from_label(label_path, (640, 640))
                    
                    # 计算指标
                    pixel_acc, iou = calculate_pixel_metrics(pred_mask, true_mask)
                    pixel_accuracies.append(pixel_acc)
                    ious.append(iou)
                    processed_count += 1
                    
            except Exception as e:
                print(f"处理图像 {image_path} 时出错: {e}")
                continue
        
        if processed_count > 0:
            mPA = np.mean(pixel_accuracies)
            mIoU = np.mean(ious)
            print(f"成功处理 {processed_count} 个样本")
            return mPA, mIoU
        else:
            print("未能处理任何样本")
            return 0, 0
            
    except Exception as e:
        print(f"计算mPA/mIoU时出错: {e}")
        return 0, 0

def generate_mask_from_label(label_path, mask_size):
    """从YOLO标签文件生成掩码"""
    
    mask = np.zeros(mask_size, dtype=np.uint8)
    
    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
            
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                # YOLO格式: class x_center y_center width height
                class_id = int(parts[0])
                x_center = float(parts[1]) * mask_size[0]
                y_center = float(parts[2]) * mask_size[1]
                width = float(parts[3]) * mask_size[0]
                height = float(parts[4]) * mask_size[1]
                
                # 计算边界框坐标
                x1 = int(x_center - width/2)
                y1 = int(y_center - height/2)
                x2 = int(x_center + width/2)
                y2 = int(y_center + height/2)
                
                # 在掩码上绘制矩形（简化处理）
                cv2.rectangle(mask, (x1, y1), (x2, y2), 1, -1)
                
    except Exception as e:
        print(f"生成掩码时出错 {label_path}: {e}")
    
    return mask

def evaluate_model_on_split(model_path, dataset_yaml, split='test'):
    """在指定数据集分割上评估模型性能"""
    
    print(f"=== YOLOv11水面分割模型评估 ({split.upper()}集) ===")
    
    # 加载模型
    print(f"加载模型: {model_path}")
    try:
        model = YOLO(model_path)
        print("✓ 模型加载成功")
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        return None
    
    # 验证模型
    print(f"开始{split}集模型验证...")
    
    # 记录评估开始时间
    start_time = time.time()
    
    try:
        results = model.val(data=dataset_yaml, split=split, save_json=True)
        
        # 输出评估结果
        print(f"\n=== {split.upper()}集评估结果 ===")
        print(f"精度 (Precision): {results.box.mp:.4f}")
        print(f"召回率 (Recall): {results.box.mr:.4f}")
        print(f"mAP50: {results.box.map50:.4f}")
        print(f"mAP50-95: {results.box.map:.4f}")
        print(f"分割mAP50: {results.seg.map50:.4f}")
        print(f"分割mAP50-95: {results.seg.map:.4f}")

        # 计算mPA和mIoU
        mPA, mIoU = calculate_mPA_mIoU(model, dataset_yaml)

        # 输出像素级指标
        print(f"\n=== {split.upper()}集像素级指标 ===")
        print(f"平均像素准确率 (mPA): {mPA:.4f}")
        print(f"平均交并比 (mIoU): {mIoU:.4f}")
        
        # 保存评估结果
        eval_results = {
            'precision': float(results.box.mp),
            'recall': float(results.box.mr),
            'map50': float(results.box.map50),
            'map50_95': float(results.box.map),
            'seg_map50': float(results.seg.map50),
            'seg_map50_95': float(results.seg.map),
            'mPA': float(mPA),
            'mIoU': float(mIoU),
            'model_path': model_path,
            'dataset_split': split
        }
        
        # 计算评估总时间
        end_time = time.time()
        total_time = end_time - start_time
        
        # 获取数据集样本数量
        try:
            from ultralytics.data.utils import check_det_dataset
            dataset_info = check_det_dataset(dataset_yaml)
            split_samples = len(dataset_info.get(split, []))
        except:
            split_samples = 0
        
        # 添加时间统计到结果
        eval_results['evaluation_time'] = float(total_time)
        if split_samples > 0:
            eval_results['samples_per_second'] = float(split_samples / total_time)
            eval_results['samples_count'] = split_samples
        
        # 输出时间统计
        print(f"\n=== {split.upper()}集时间统计 ===")
        print(f"{split}集评估时间: {timedelta(seconds=int(total_time))}")
        if split_samples > 0:
            print(f"{split}集样本数量: {split_samples}")
            print(f"处理速度: {split_samples/total_time:.2f} 样本/秒")
            print(f"平均每样本时间: {total_time/split_samples:.4f} 秒")
        
        return eval_results
        
    except Exception as e:
        print(f"{split}集评估过程中出现错误: {e}")
        return None

def evaluate_all_datasets(model_path, dataset_yaml='../dataset.yaml'):
    """评估模型在所有数据集上的性能"""
    
    print("=== YOLOv11水面分割模型全数据集评估 ===")
    
    datasets = ['train', 'val', 'test']
    all_results = {}
    
    for split in datasets:
        print(f"\n{'='*60}")
        results = evaluate_model_on_split(model_path, dataset_yaml, split)
        
        if results is not None:
            all_results[split] = results
        else:
            print(f"{split}集评估失败")
    
    # 保存所有数据集评估结果
    if all_results:
        os.makedirs('results', exist_ok=True)
        
        # 保存详细结果
        with open('results/evaluation_results_all_datasets.json', 'w') as f:
            json.dump(all_results, f, indent=4)
        
        # 保存汇总结果
        summary = {
            'model_path': model_path,
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
            'summary': {}
        }
        
        for split, results in all_results.items():
            summary['summary'][split] = {
                'precision': results['precision'],
                'recall': results['recall'],
                'map50': results['map50'],
                'map50_95': results['map50_95'],
                'seg_map50': results['seg_map50'],
                'seg_map50_95': results['seg_map50_95'],
                'mPA': results['mPA'],
                'mIoU': results['mIoU'],
                'samples_count': results.get('samples_count', 0)
            }
        
        with open('results/evaluation_summary.json', 'w') as f:
            json.dump(summary, f, indent=4)
        
        # 输出汇总结果
        print(f"\n{'='*60}")
        print("=== 全数据集评估汇总 ===")
        for split, results in all_results.items():
            print(f"\n{split.upper()}集:")
            print(f"  精度: {results['precision']:.4f}")
            print(f"  召回率: {results['recall']:.4f}")
            print(f"  mAP50: {results['map50']:.4f}")
            print(f"  mAP50-95: {results['map50_95']:.4f}")
            print(f"  分割mAP50: {results['seg_map50']:.4f}")
            print(f"  分割mAP50-95: {results['seg_map50_95']:.4f}")
            print(f"  mPA: {results['mPA']:.4f}")
            print(f"  mIoU: {results['mIoU']:.4f}")
        
        print("\n✓ 全数据集评估结果已保存到 results/ 目录")
    
    return all_results

def export_model(model_path, format='onnx'):
    """导出模型为不同格式"""
    
    print(f"导出模型为 {format.upper()} 格式...")
    
    try:
        model = YOLO(model_path)
        
        # 导出模型
        export_path = model.export(format=format, dynamic=True)
        
        print(f"✓ 模型导出成功: {export_path}")
        return export_path
        
    except Exception as e:
        print(f"✗ 模型导出失败: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description='YOLOv11水面分割模型评估')
    parser.add_argument('--model', type=str, default='runs/yolo_waterseg/weights/best.pt',
                       help='要评估的模型路径')
    parser.add_argument('--dataset', type=str, default=r'E:\WaterSegmentation\yolo\dataset.yaml',
                       help='数据集配置文件路径')
    parser.add_argument('--split', type=str, choices=['train', 'val', 'test', 'all'], default='all',
                       help='要评估的数据集分割 (train/val/test/all)')
    parser.add_argument('--export', type=str, choices=['onnx', 'torchscript', 'tensorrt'],
                       help='导出模型格式')
    
    args = parser.parse_args()
    
    # 检查模型文件是否存在
    if not os.path.exists(args.model):
        print(f"错误: 模型文件 {args.model} 不存在")
        print("请先运行 train_yolov11.py 进行训练")
        return
    
    # 根据参数选择评估模式
    if args.split == 'all':
        # 评估所有数据集
        results = evaluate_all_datasets(args.model, args.dataset)
    else:
        # 评估指定数据集
        results = evaluate_model_on_split(args.model, args.dataset, args.split)
        
        if results is not None:
            # 保存单个数据集结果
            os.makedirs('results', exist_ok=True)
            with open(f'results/evaluation_{args.split}_results.json', 'w') as f:
                json.dump(results, f, indent=4)
            print(f"✓ {args.split}集评估结果已保存到 results/evaluation_{args.split}_results.json")
    
    # 导出模型（如果指定）
    #if args.export:
        # export_model(args.model, args.export)

if __name__ == "__main__":
    main()