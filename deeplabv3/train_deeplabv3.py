"""
DeepLabV3+ 水域分割训练脚本 - 使用ResNet18编码器
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from datetime import datetime
import json
import cv2
from tqdm import tqdm
import warnings
import time
from datetime import timedelta
warnings.filterwarnings("ignore")




class WaterSegmentationDataset:
    """水域分割数据集类"""
    
    def __init__(self, data_root, split='train', transform=None):
        self.data_root = data_root
        self.split = split
        self.transform = transform
        
        # 获取图像和掩码文件路径
        self.images_dir = os.path.join(data_root, split, 'images')
        self.masks_dir = os.path.join(data_root, split, 'masks')
        
        # 基础存在性检查
        if not os.path.isdir(self.images_dir) or not os.path.isdir(self.masks_dir):
            raise FileNotFoundError(
                f"数据子目录不存在: images={self.images_dir}, masks={self.masks_dir}。请确认 data_root 是否正确。"
            )
        
        # 收集文件并按基名配对，避免顺序不一致导致错配
        image_files_all = [f for f in os.listdir(self.images_dir) if f.lower().endswith('.jpg') or f.lower().endswith('.jpeg')]
        mask_files_all = [f for f in os.listdir(self.masks_dir) if f.lower().endswith('.png')]
        image_basenames = {os.path.splitext(f)[0] for f in image_files_all}
        mask_basenames = {os.path.splitext(f)[0] for f in mask_files_all}
        common_basenames = sorted(image_basenames.intersection(mask_basenames))
        
        if len(common_basenames) == 0:
            raise ValueError(
                f"{split} 集为空：在 {self.images_dir} 与 {self.masks_dir} 未找到成对的图像和掩码。"
            )
        
        # 构建严格配对的文件列表
        self.image_files = [f"{name}.jpg" if f"{name}.jpg" in image_files_all else f"{name}.jpeg" for name in common_basenames]
        self.mask_files = [f"{name}.png" for name in common_basenames]
        
        # 报告可能缺失的文件数
        missing_images = len(mask_basenames - image_basenames)
        missing_masks = len(image_basenames - mask_basenames)
        if missing_images > 0 or missing_masks > 0:
            print(f"[警告] {split} 集不完全配对：缺少图像 {missing_images}，缺少掩码 {missing_masks}")
        
        print(f"{split}集: {len(self.image_files)} 个样本")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # 加载图像
        image_path = os.path.join(self.images_dir, self.image_files[idx])
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 加载掩码
        mask_path = os.path.join(self.masks_dir, self.mask_files[idx])
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if image is None:
            raise FileNotFoundError(f"无法读取图像: {image_path}")
        if mask is None:
            raise FileNotFoundError(f"无法读取掩码: {mask_path}")
        
        # 应用数据增强
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
        
        # 将掩码转换为二值格式
        mask = (mask > 0).float()
        
        return image, mask.unsqueeze(0)  # 添加通道维度

class DiceBCELoss(nn.Module):
    """Dice + BCE 组合损失函数"""
    
    def __init__(self, weight_dice=0.5, weight_bce=0.5):
        super().__init__()
        self.weight_dice = weight_dice
        self.weight_bce = weight_bce
        self.bce_loss = nn.BCEWithLogitsLoss()
    
    def forward(self, pred, target):
        # BCE损失
        bce_loss = self.bce_loss(pred, target)
        
        # Dice损失
        pred_sigmoid = torch.sigmoid(pred)
        intersection = (pred_sigmoid * target).sum()
        union = pred_sigmoid.sum() + target.sum()
        dice_loss = 1 - (2. * intersection + 1) / (union + 1)
        
        return self.weight_bce * bce_loss + self.weight_dice * dice_loss

class DeepLabV3Trainer:
    """DeepLabV3训练器"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")
        
        # 创建模型
        self.model = self._create_model()
        
        # 创建优化器和损失函数
        self.optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        self.criterion = DiceBCELoss()
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, 
            T_max=config['epochs']
        )
        
        # 创建数据加载器
        self.train_loader, self.val_loader = self._create_dataloaders()
        
        # 训练记录
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        
        # 创建输出目录
        os.makedirs(config['output_dir'], exist_ok=True)
    
    def _create_model(self):
        """创建DeepLabV3+模型"""
        
        model = smp.DeepLabV3Plus(
            encoder_name="resnet18",              # ResNet18编码器（更容易下载）
            encoder_weights=None,                 # 不使用预训练权重
            in_channels=3,                        # RGB输入
            classes=1,                            # 二分类
            activation=None                       # 使用sigmoid激活
        )
        
        model = model.to(self.device)
        print(f"创建DeepLabV3+模型，编码器: resnet18")
        print(f"模型参数数量: {sum(p.numel() for p in model.parameters())}")
        
        return model
    
    def _create_dataloaders(self):
        """创建数据加载器"""
        
        # 数据增强配置
        train_transform = A.Compose([
            A.Resize(512, 512),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(
                scale=(0.9, 1.1),
                translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)},
                rotate=(-30, 30),
                p=0.5
            ),
            A.RandomBrightnessContrast(p=0.2),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
        
        val_transform = A.Compose([
            A.Resize(512, 512),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
        
        # 创建数据集
        train_dataset = WaterSegmentationDataset(
            data_root=self.config['data_root'],
            split='train',
            transform=train_transform
        )
        
        val_dataset = WaterSegmentationDataset(
            data_root=self.config['data_root'],
            split='val',
            transform=val_transform
        )
        
        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=0,
            pin_memory=False
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=0,
            pin_memory=False
        )
        
        return train_loader, val_loader
    
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        
        # 创建batch级别的进度条，不使用自定义格式，让tqdm自动处理
        train_pbar = tqdm(self.train_loader, desc='训练', ncols=100)
        
        for batch_idx, (images, masks) in enumerate(train_pbar):
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(images)
            
            # 计算损失
            loss = self.criterion(outputs, masks)
            
            # 反向传播
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
            
            # 计算平均像素准确率 (Mean Pixel Accuracy)
            with torch.no_grad():
                # 对于二分类问题，使用sigmoid并设置阈值为0.5
                pred_sigmoid = torch.sigmoid(outputs)
                predicted = (pred_sigmoid > 0.5).float()
                
                # 确保预测和掩码形状匹配
                if predicted.shape != masks.shape:
                    # 移除不必要的维度
                    if len(predicted.shape) > len(masks.shape):
                        predicted = predicted.squeeze(1)
                    elif len(predicted.shape) < len(masks.shape):
                        predicted = predicted.unsqueeze(1)
                
                # 计算准确率
                correct = (predicted == masks).float().sum()
                total = masks.numel()
                mpa = correct / total
                
                # 确保准确率在有效范围内
                mpa = min(1.0, max(0.0, mpa))
            
            # 更新进度条，使用新的标签
            train_pbar.set_postfix(loss=loss.item(), mPA=mpa.item())
        
        train_pbar.close()
        epoch_loss = running_loss / len(self.train_loader)
        self.train_losses.append(epoch_loss)
        
        return epoch_loss
    
    def validate(self):
        """验证模型"""
        self.model.eval()
        val_loss = 0.0
        
        # 创建验证进度条，不使用自定义格式，让tqdm自动处理
        val_pbar = tqdm(self.val_loader, desc='验证', ncols=100)
        
        with torch.no_grad():
            for images, masks in val_pbar:
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                val_loss += loss.item()
                
                # 计算平均像素准确率 (Mean Pixel Accuracy)
                # 对于二分类问题，使用sigmoid并设置阈值为0.5
                pred_sigmoid = torch.sigmoid(outputs)
                predicted = (pred_sigmoid > 0.5).float()
                
                # 确保预测和掩码形状匹配
                if predicted.shape != masks.shape:
                    # 移除不必要的维度
                    if len(predicted.shape) > len(masks.shape):
                        predicted = predicted.squeeze(1)
                    elif len(predicted.shape) < len(masks.shape):
                        predicted = predicted.unsqueeze(1)
                
                # 计算准确率
                correct = (predicted == masks).float().sum()
                total = masks.numel()
                mpa = correct / total
                
                # 确保准确率在有效范围内
                mpa = min(1.0, max(0.0, mpa))
                
                # 更新进度条，使用新的标签
                val_pbar.set_postfix(loss=loss.item(), mPA=mpa.item())
        
        val_pbar.close()
        
        val_loss /= len(self.val_loader)
        self.val_losses.append(val_loss)
        
        return val_loss
    
    def save_checkpoint(self, epoch, is_best=False):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }
        
        # 保存最新检查点
        torch.save(checkpoint, os.path.join(self.config['output_dir'], 'latest_checkpoint.pth'))
        
        # 如果是最佳模型，保存最佳检查点
        if is_best:
            torch.save(checkpoint, os.path.join(self.config['output_dir'], 'best_model.pth'))
    
    def plot_training_history(self):
        """绘制训练历史"""
        plt.figure(figsize=(10, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(self.train_losses, label='训练损失')
        plt.plot(self.val_losses, label='验证损失')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.title('训练和验证损失')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.config['output_dir'], 'training_history.png'))
        plt.close()
    
    def train(self):
        """训练模型"""
        print("开始训练...")
        
        # 移除总进度条，让每个epoch有独立的进度显示
        for epoch in range(self.config['epochs']):
            # 每个epoch开始时显示
            print(f'Epoch {epoch+1}/{self.config["epochs"]}')
            
            # 训练
            train_loss = self.train_epoch()
            
            # 验证
            val_loss = self.validate()
            
            # 更新学习率
            self.scheduler.step()
            
            # 显示epoch统计信息
            print(f'Epoch {epoch+1}/{self.config["epochs"]} 统计信息:')
            print(f'  训练损失: {train_loss:.4f}')
            print(f'  验证损失: {val_loss:.4f}')
            print(f'  最佳验证损失: {self.best_val_loss:.4f}')
            
            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, is_best=True)
                print("  保存最佳模型!")
    
            
            # 每5个epoch保存一次检查点
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(epoch)
                print(f"  保存检查点 (Epoch {epoch+1})")
        
        print()
        
        # 绘制训练历史
        self.plot_training_history()
        
        # 保存训练配置
        with open(os.path.join(self.config['output_dir'], 'training_config.json'), 'w') as f:
            json.dump(self.config, f, indent=2)
        
        print("训练完成!")

def main():
    """主函数"""
    
    
    # 创建输出目录
    output_dir = './runs'
    os.makedirs(output_dir, exist_ok=True)
    
    # 训练配置
    config = {
        'data_root': r'e:\WaterSegmentation\deeplabv3\data_split',           # 数据集路径（绝对路径）
        'output_dir': output_dir,              # 输出目录
        'epochs': 50,                          # 训练轮数
        'batch_size': 8,                       # 批次大小
        'learning_rate': 1e-4,                 # 学习率
        'weight_decay': 1e-4,                  # 权重衰减
    }
    
    # 记录训练开始时间
    start_time = time.time()
    
    # 创建训练器
    trainer = DeepLabV3Trainer(config)
    
    # 开始训练
    trainer.train()
    
    # 计算训练总时间
    end_time = time.time()
    total_time = end_time - start_time
    
    print(f"\n=== 训练统计 ===")
    print(f"训练总时间: {timedelta(seconds=int(total_time))}")
    print(f"平均每轮时间: {timedelta(seconds=int(total_time/config['epochs']))}")

if __name__ == "__main__":
    main()