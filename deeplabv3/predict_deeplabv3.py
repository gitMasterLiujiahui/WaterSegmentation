"""
DeepLabV3 单张图像预测脚本
"""

import os
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import cv2
from PIL import Image
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2


# 配置matplotlib支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 设置中文字体
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

class DeepLabV3Predictor:
    """DeepLabV3预测器"""
    
    def __init__(self, model_path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")
        
        # 加载模型
        self.model = self._load_model(model_path)
        
        # 图像预处理
        self.transform = A.Compose([
            A.Resize(512, 512),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    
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
    
    def preprocess_image(self, image_path):
        """预处理图像"""
        
        # 读取图像
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 保存原始尺寸用于后处理
        original_size = image.shape[:2]  # (H, W)
        
        # 应用预处理
        transformed = self.transform(image=image)
        image_tensor = transformed['image']
        
        # 添加批次维度
        image_tensor = image_tensor.unsqueeze(0).to(self.device)
        
        return image_tensor, original_size, image
    
    def predict(self, image_path, threshold=0.5):
        """预测单张图像"""
        
        # 预处理
        image_tensor, original_size, original_image = self.preprocess_image(image_path)
        
        # 预测
        with torch.no_grad():
            output = self.model(image_tensor)
            pred_mask = torch.sigmoid(output)
        
        # 后处理
        pred_mask_np = pred_mask.cpu().numpy()[0, 0]  # (H, W)
        
        # 调整到原始尺寸
        pred_mask_resized = cv2.resize(pred_mask_np, (original_size[1], original_size[0]))
        
        # 应用阈值
        binary_mask = (pred_mask_resized > threshold).astype(np.uint8)
        
        return binary_mask, original_image, pred_mask_resized
    
    def visualize_prediction(self, image_path, output_path=None, threshold=0.5):
        """可视化预测结果"""
        
        # 预测
        binary_mask, original_image, prob_mask = self.predict(image_path, threshold)
        
        # 创建可视化
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 原图
        axes[0, 0].imshow(original_image)
        axes[0, 0].set_title('原图')
        axes[0, 0].axis('off')
        
        # 概率图
        im1 = axes[0, 1].imshow(prob_mask, cmap='viridis')
        axes[0, 1].set_title('预测概率图')
        axes[0, 1].axis('off')
        plt.colorbar(im1, ax=axes[0, 1])
        
        # 二值掩码
        axes[1, 0].imshow(binary_mask, cmap='gray')
        axes[1, 0].set_title(f'二值掩码 (阈值={threshold})')
        axes[1, 0].axis('off')
        
        # 叠加显示
        overlay = original_image.copy()
        overlay[binary_mask == 1] = [255, 0, 0]  # 红色标记水域
        axes[1, 1].imshow(overlay)
        axes[1, 1].set_title('叠加显示（红色为水域）')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        # 只保存图像，不显示
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"结果保存至: {output_path}")
        else:
            # 如果没有指定输出路径，保存到默认位置
            default_path = "./prediction_result.png"
            plt.savefig(default_path, dpi=300, bbox_inches='tight')
            print(f"结果保存至: {default_path}")
        
        plt.close()
        
        return binary_mask, prob_mask
    
    def batch_predict(self, image_dir, output_dir, threshold=0.5):
        """批量预测"""
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 获取所有图像文件
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        for ext in image_extensions:
            image_files.extend([f for f in os.listdir(image_dir) if f.lower().endswith(ext)])
        
        print(f"找到 {len(image_files)} 个图像文件")
        
        for i, image_file in enumerate(image_files):
            image_path = os.path.join(image_dir, image_file)
            
            try:
                # 预测
                binary_mask, original_image, prob_mask = self.predict(image_path, threshold)
                
                # 保存结果
                base_name = os.path.splitext(image_file)[0]
                
                # 保存二值掩码
                mask_path = os.path.join(output_dir, f"{base_name}_mask.png")
                cv2.imwrite(mask_path, binary_mask * 255)
                
                # 保存概率图
                prob_path = os.path.join(output_dir, f"{base_name}_prob.png")
                prob_uint8 = (prob_mask * 255).astype(np.uint8)
                cv2.imwrite(prob_path, prob_uint8)
                
                # 保存可视化结果
                vis_path = os.path.join(output_dir, f"{base_name}_visualization.png")
                self.visualize_prediction(image_path, vis_path, threshold)
                
                if (i + 1) % 10 == 0:
                    print(f"已处理 {i+1}/{len(image_files)} 个图像")
                    
            except Exception as e:
                print(f"处理图像 {image_file} 时出错: {e}")
        
        print(f"批量预测完成！结果保存在: {output_dir}")

def main():
    """主预测函数"""
    
    # 模型路径
    model_path = r'E:\WaterSegmentation\deeplabv3\runs\best_model.pth'
    
    if not os.path.exists(model_path):
        print("未找到训练好的模型，请先运行训练脚本")
        return
    
    # 创建预测器
    predictor = DeepLabV3Predictor(model_path)
    
    # 示例：预测单张图像
    image_path = r"E:\WaterSegmentation\deeplabv3\data_split\train\images\cc14.jpg"  # 使用测试集中的图像
    
    # 检查图像文件是否存在
    if not os.path.exists(image_path):
        print(f"图像文件不存在: {image_path}")
        # 尝试从测试集目录中获取第一个图像文件
        test_dir = r"E:\WaterSegmentation\deeplabv3\data_split\test\images"
        if os.path.exists(test_dir):
            image_files = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            if image_files:
                image_path = os.path.join(test_dir, image_files[0])
                print(f"使用测试集图像: {image_path}")
            else:
                print("测试集目录中没有找到图像文件")
                return
        else:
            print("请提供有效的图像路径")
            return
    
    if os.path.exists(image_path):
        print(f"预测图像: {image_path}")
        predictor.visualize_prediction(
            image_path, 
            output_path="./prediction_result.png",
            threshold=0.5
        )
    else:
        print(f"图像文件不存在: {image_path}")
        print("请提供有效的图像路径")

if __name__ == "__main__":
    import segmentation_models_pytorch as smp
    
    main()