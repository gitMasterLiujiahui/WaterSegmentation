"""
DeepLabV3 模型评估脚本
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2
from sklearn.metrics import precision_score, recall_score, f1_score, jaccard_score
import seaborn as sns
from train_deeplabv3 import WaterSegmentationDataset, DeepLabV3Trainer
import albumentations as A
from albumentations.pytorch import ToTensorV2
import json
import time
from datetime import timedelta

# 配置matplotlib支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 设置中文字体
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

class DeepLabV3Evaluator:
    """DeepLabV3模型评估器"""
    
    def __init__(self, model_path, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 加载模型
        self.model = self._load_model(model_path)
        
        # 创建测试数据加载器（用于可视化等方法）
        self.test_loader = self._create_data_loader('test')
    
    def _load_model(self, model_path):
        """加载训练好的模型"""
        
        # 创建模型结构
        model = smp.DeepLabV3Plus(
            encoder_name="resnet18",
            encoder_weights=None,  # 不加载预训练权重
            in_channels=3,
            classes=1,
            activation=None
        )
        
        # 加载训练权重
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()
        
        print(f"模型加载完成: {model_path}")
        return model
    
    def _create_data_loader(self, split='test'):
        """创建数据加载器"""
        
        transform = A.Compose([
            A.Resize(512, 512),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
        
        dataset = WaterSegmentationDataset(
            data_root=self.config['data_root'],
            split=split,
            transform=transform
        )
        
        data_loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=1,  # 逐样本评估
            shuffle=False,
            num_workers=0
        )
        
        return data_loader
    
    def calculate_metrics(self, pred, target):
        """计算评估指标"""
        
        # 将预测结果转换为二值
        pred_binary = (pred > 0.5).astype(np.uint8)
        target_binary = target.astype(np.uint8)
        
        # 展平数组
        pred_flat = pred_binary.flatten()
        target_flat = target_binary.flatten()
        
        # 计算指标
        precision = precision_score(target_flat, pred_flat, zero_division=0)
        recall = recall_score(target_flat, pred_flat, zero_division=0)
        f1 = f1_score(target_flat, pred_flat, zero_division=0)
        iou = jaccard_score(target_flat, pred_flat, zero_division=0)
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'iou': iou
        }
    
    def evaluate_dataset(self, split='test'):
        """评估指定数据集"""
        
        print(f"\n开始评估 {split} 数据集...")
        
        # 创建对应数据集的数据加载器
        data_loader = self._create_data_loader(split)
        
        all_metrics = []
        
        with torch.no_grad():
            for i, (images, masks) in enumerate(data_loader):
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                # 预测
                outputs = self.model(images)
                pred_masks = torch.sigmoid(outputs)
                
                # 转换为numpy
                pred_np = pred_masks.cpu().numpy()[0, 0]  # (H, W)
                target_np = masks.cpu().numpy()[0, 0]     # (H, W)
                
                # 计算指标
                metrics = self.calculate_metrics(pred_np, target_np)
                all_metrics.append(metrics)
                
                # 减少输出频率，每50个样本输出一次
                if i % 50 == 0 and i > 0:
                    print(f"处理{split}样本 {i+1}/{len(data_loader)}")
        
        # 计算平均指标
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = np.mean([m[key] for m in all_metrics])
        
        print(f"{split}数据集评估完成，样本数量: {len(data_loader)}")
        return avg_metrics, all_metrics
    
    def evaluate_all_datasets(self):
        """评估所有数据集（train, val, test）"""
        
        datasets = ['train', 'val', 'test']
        results = {}
        
        for split in datasets:
            avg_metrics, all_metrics = self.evaluate_dataset(split)
            results[split] = {
                'average_metrics': avg_metrics,
                'sample_count': len(all_metrics)
            }
            
            # 打印当前数据集结果
            print(f"\n=== {split.upper()} 数据集评估结果 ===")
            for metric_name, value in avg_metrics.items():
                print(f"{metric_name}: {value:.4f}")
        
        return results
    
    def visualize_results(self, num_samples=5):
        """可视化预测结果"""
        
        os.makedirs('./results', exist_ok=True)
        
        with torch.no_grad():
            for i, (images, masks) in enumerate(self.test_loader):
                if i >= num_samples:
                    break
                
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                # 预测
                outputs = self.model(images)
                pred_masks = torch.sigmoid(outputs)
                
                # 转换为numpy
                image_np = images.cpu().numpy()[0].transpose(1, 2, 0)
                image_np = image_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                image_np = np.clip(image_np * 255, 0, 255).astype(np.uint8)
                
                pred_np = (pred_masks.cpu().numpy()[0, 0] > 0.5).astype(np.uint8) * 255
                target_np = (masks.cpu().numpy()[0, 0] > 0.5).astype(np.uint8) * 255
                
                # 创建可视化图像
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                
                axes[0].imshow(image_np)
                axes[0].set_title('原图')
                axes[0].axis('off')
                
                axes[1].imshow(target_np, cmap='gray')
                axes[1].set_title('真实掩码')
                axes[1].axis('off')
                
                axes[2].imshow(pred_np, cmap='gray')
                axes[2].set_title('预测掩码')
                axes[2].axis('off')
                
                plt.tight_layout()
                plt.savefig(f'./results/sample_{i+1}.png', dpi=300, bbox_inches='tight')
                plt.close()
    
    def plot_metrics_distribution(self, all_metrics):
        """绘制指标分布图"""
        
        metrics_names = ['precision', 'recall', 'f1_score', 'iou']
        metrics_data = {name: [m[name] for m in all_metrics] for name in metrics_names}
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        for i, metric_name in enumerate(metrics_names):
            sns.histplot(metrics_data[metric_name], ax=axes[i], kde=True)
            axes[i].set_title(f'{metric_name} 分布')
            axes[i].set_xlabel(metric_name)
            axes[i].set_ylabel('频数')
        
        plt.tight_layout()
        plt.savefig('./results/metrics_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()

def main():
    """主评估函数"""
    
    # 配置参数
    config = {
        'model_path': r"E:\WaterSegmentation\deeplabv3\runs\best_model.pth",
        'data_root': r"E:\WaterSegmentation\deeplabv3\data_split",
        'output_dir': r"E:\WaterSegmentation\deeplabv3\results"
    }
    
    if not os.path.exists(config['model_path']):
        print("未找到训练好的模型，请先运行训练脚本")
        return
    
    # 创建评估器
    evaluator = DeepLabV3Evaluator(config['model_path'], config)
    
    # 评估所有数据集
    print("开始评估模型在所有数据集上的性能...")
    all_results = evaluator.evaluate_all_datasets()
    
    # 保存结果
    results = {
        'all_datasets_results': all_results,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'model_path': config['model_path']
    }
    
    os.makedirs(config['output_dir'], exist_ok=True)
    results_file = os.path.join(config['output_dir'], 'evaluation_results_all_datasets.json')
    
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    
    print(f"\n所有数据集评估结果已保存至: {results_file}")
    
    # 可视化测试集的部分结果
    print("\n可视化测试集的部分预测结果...")
    evaluator.visualize_results(num_samples=5)
    
    # 绘制测试集指标分布
    print("\n绘制测试集指标分布...")
    _, test_metrics = evaluator.evaluate_dataset('test')
    evaluator.plot_metrics_distribution(test_metrics)
    
    print("\n评估完成！")

if __name__ == "__main__":
    import segmentation_models_pytorch as smp
    from datetime import datetime
    
    main()