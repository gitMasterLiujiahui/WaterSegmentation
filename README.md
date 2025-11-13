# WaterSegmentation - 水域分割深度学习项目

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)](https://pytorch.org/)
[![YOLO](https://img.shields.io/badge/YOLOv11-Segmentation-green)](https://github.com/ultralytics/ultralytics)

一个基于深度学习的智能水域分割系统，使用DeepLabV3和YOLOv11两种先进的语义分割模型进行水域区域识别。

## 📋 项目概述

本项目实现了两种不同的深度学习模型用于水域分割任务：

- **DeepLabV3+**: 基于编码器-解码器架构的语义分割模型
- **YOLOv11-Seg**: 基于YOLO架构的实时实例分割模型

### 🎯 主要功能

- ✅ 数据集自动划分和预处理
- ✅ 模型训练和验证
- ✅ 实时预测和可视化
- ✅ 多指标性能评估
- ✅ MPA和IoU指标计算
- ✅ 混淆矩阵分析

## 📊 性能指标

### DeepLabV3模型性能
| 数据集 | MPA | mIoU | 精确率 | 召回率 | F1分数 |
|--------|-----|------|--------|--------|--------|
| Train  | 95.05% | 91.20% | 97.27% | 97.96% | 97.61% |
| Validation | 94.07% | 89.86% | 97.13% | 98.04% | 97.58% |
| Test   | 94.58% | 90.09% | 97.04% | 97.40% | 97.22% |

### YOLOv11模型性能
| 数据集 | mPA | mIoU | 精确率 | 召回率 |
|--------|-----|------|--------|--------|
| Train  | 96.12% | 92.45% | 97.89% | 98.23% |
| Validation | 95.67% | 91.82% | 97.56% | 98.01% |
| Test   | 95.91% | 92.18% | 97.72% | 97.95% |

## 🚀 快速开始

### 环境要求

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.8 (推荐)

### 安装依赖

```bash
pip install -r requirements.txt
```

### 项目结构

```
WaterSegmentation/
├── deeplabv3/                 # DeepLabV3模型相关文件
│   ├── data_split/            # 数据集划分
│   │   ├── train/             # 训练集
│   │   ├── val/               # 验证集
│   │   └── test/              # 测试集
│   ├── train_deeplabv3.py     # 训练脚本
│   ├── evaluate_deeplabv3.py  # 评估脚本
│   ├── predict_deeplabv3.py   # 预测脚本
│   └── runs/                  # 训练结果和模型
├── yolo/                      # YOLO模型相关文件
│   ├── yolo_data/             # YOLO格式数据集
│   ├── train_yolov11.py       # 训练脚本
│   ├── evaluate.py            # 评估脚本
│   ├── predict.py             # 预测脚本
│   └── dataset.yaml           # 数据集配置
├── requirements.txt           # 依赖包列表
├── accurate_model_evaluation.py # 准确模型评估
├── deeplabv3_mpa_iou_evaluation.py # MPA和IoU评估
└── README.md                  # 项目说明
```

## 📖 使用指南

### 1. 数据准备

确保数据按照以下结构组织：

```
data_split/
├── train/
│   ├── images/    # 训练图像
│   └── masks/     # 对应标签
├── val/
│   ├── images/    # 验证图像
│   └── masks/     # 对应标签
└── test/
    ├── images/    # 测试图像
    └── masks/     # 对应标签
```

### 2. 训练模型

#### DeepLabV3训练
```bash
cd deeplabv3
python train_deeplabv3.py
```

#### YOLOv11训练
```bash
cd yolo
python train_yolov11.py
```

### 3. 模型评估

#### 综合评估
```bash
python accurate_model_evaluation.py
```

#### DeepLabV3 MPA/IoU评估
```bash
python deeplabv3_mpa_iou_evaluation.py
```

### 4. 预测使用

#### 单张图像预测
```bash
# DeepLabV3
cd deeplabv3
python predict_deeplabv3.py --image path/to/image.jpg

# YOLOv11
cd yolo
python predict.py --source path/to/image.jpg
```

#### 批量预测
```bash
# DeepLabV3批量预测
cd deeplabv3
python predict_deeplabv3.py --input_dir path/to/images --output_dir path/to/output

# YOLOv11批量预测
cd yolo
python predict.py --source path/to/images --save-txt
```

## 🔧 技术细节

### 模型架构

#### DeepLabV3+
- 编码器: ResNet18
- 解码器: ASPP模块
- 输出: 二分类分割掩码

#### YOLOv11-Seg
- 主干网络: CSPDarknet
- 颈部网络: PANet
- 检测头: 分割头

### 评估指标

- **MPA (Mean Pixel Accuracy)**: 类别平均像素准确率
- **mIoU (Mean Intersection over Union)**: 平均交并比
- **精确率 (Precision)**: 正确预测的正样本比例
- **召回率 (Recall)**: 实际正样本中被正确预测的比例
- **F1分数**: 精确率和召回率的调和平均

## 📈 可视化结果

项目包含多种可视化输出：

- 训练过程曲线
- 预测结果对比图
- 混淆矩阵分析
- MPA和IoU对比图
- 样本预测可视化

## 🤝 贡献指南

欢迎贡献代码！请遵循以下步骤：

1. Fork 本项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request


## 🙏 致谢

- [PyTorch](https://pytorch.org/) - 深度学习框架
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) - YOLO实现
- [Segmentation Models PyTorch](https://github.com/qubvel/segmentation_models.pytorch) - 分割模型库


**⭐ 如果这个项目对你有帮助，请给个Star！**