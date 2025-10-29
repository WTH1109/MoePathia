# MoePathia: 多模态深度学习框架用于IgA肾病无创诊断

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-red)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

## 概述

MoePathia是一个创新的多模态深度学习框架，专门设计用于IgA肾病的无创诊断。该框架整合了面部外观、舌部形态和临床生物标志物三种异构数据源，通过先进的神经网络架构实现高精度的疾病诊断。

### 核心特性

- 🧠 **多模态融合**: 整合面部图像、舌部图像和临床指标数据
- 🔄 **空间变换网络 (STNet)**: 结合卷积注意力与transformer编码器用于舌部纹理分析
- 🎯 **焦点图注意力模块**: 用于面部特征提取，生成32×32注意力图
- 🌊 **混合表格处理器**: 融合梯度提升(XGBoost)与图神经网络用于生物标志物分析
- 🔗 **分层跨模态融合**: 采用多尺度金字塔注意力机制
- 👥 **专家混合集成**: 动态路由选择每患者最有信息的模态，确保对缺失数据的鲁棒性
- 📊 **临床可解释性**: 支持SHAP分析和注意力可视化

## 架构说明

MoePathia框架包含四个专业分支：

1. **舌部分支 (SpatialTransformerNetwork)**
   - ResNet主干网络 + 空间注意力机制
   - Transformer编码器用于全局特征建模
   - 专门用于舌部纹理分析

2. **面部分支 (FocusMapAttentionModule)**
   - ResNet主干网络 + 焦点图注意力
   - 生成32×32注意力图用于关键区域定位
   - 面部特征提取与分析

3. **表格分支 (混合处理器)**
   - XGBoost用于特征选择和非线性建模
   - 图神经网络(GNN)用于特征关系建模
   - RealMLP架构用于深度特征变换

4. **融合与集成分支**
   - 分层跨模态融合模块
   - 专家混合集成(MoE)与动态路由
   - 自适应模态选择机制

## 安装指南

### 环境要求

- Python 3.8+
- CUDA 11.0+ (推荐使用GPU训练)
- 8GB+ RAM (推荐16GB+)

### 快速安装

1. **克隆仓库**
   ```bash
   git clone https://github.com/your-username/MoePathia.git
   cd MoePathia
   ```

2. **创建虚拟环境**
   ```bash
   conda create -n moepathia python=3.9
   conda activate moepathia
   ```

3. **安装依赖**
   ```bash
   # 安装核心依赖
   pip install -r requirements.txt

   # 可选：安装增强功能依赖
   pip install opencv-python shap clip-by-openai
   ```

4. **验证安装**
   ```bash
   python setup_check.py
   ```

### Quick环境配置

如果您使用Quick环境，可以使用以下命令：

```bash
# 在Quick环境中安装依赖
pip install -r requirements.txt

# 验证环境配置
python setup_check.py
```

## 数据准备

### 数据结构

```
Dataset/
├── tongue_Iga_data/
│   ├── data_info.xlsx          # 数据信息表
│   ├── region_images/          # 舌部区域图像
│   └── face_images/            # 面部图像
└── tongue_Iga_validation/      # 验证数据集
    ├── data_info.xlsx
    ├── region_images/
    └── face_images/
```

### 数据格式

- **图像**: JPG/PNG格式，建议尺寸224×224
- **数据信息表**: Excel格式，包含以下列：
  - `ID`: 患者ID
  - `disease`: 疾病标签 (0/1)
  - 临床指标列 (46个特征)

## 使用方法

### 训练模型

1. **配置数据路径**

   编辑 `configs/base_config/MoePathia_config.yaml`，更新数据路径：
   ```yaml
   data:
     params:
       train:
         params:
           data_info_file: /path/to/your/data_info.xlsx
           tongue_image_dir: /path/to/your/region_images/
           face_image_dir: /path/to/your/face_images/
   ```

2. **开始训练**
   ```bash
   # 单GPU训练
   CUDA_VISIBLE_DEVICES=0 python main.py -c configs/base_config/MoePathia_config.yaml -n experiment_name

   # 多GPU训练
   python -m torch.distributed.launch --nproc_per_node=2 main.py -c configs/base_config/MoePathia_config.yaml -n experiment_name
   ```

### 模型推理

```python
from model.classic_model.MoePathia import MoePathia
import torch

# 加载模型
model = MoePathia.load_from_checkpoint('path/to/checkpoint.ckpt')
model.eval()

# 推理
with torch.no_grad():
    outputs = model(tongue_images, face_images, tabular_data)
    predictions = torch.argmax(outputs['ensemble'], dim=1)
    probabilities = torch.softmax(outputs['ensemble'], dim=1)
```

## 配置参数

### 主要参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `num_classes` | 2 | 分类类别数 |
| `input_dim` | 46 | 表格特征维度 |
| `learning_rate` | 0.0001 | 学习率 |
| `hidden_layers` | [256, 128, 64] | RealMLP隐藏层结构 |
| `fusion_hidden_dim` | 256 | 融合层隐藏维度 |
| `fusion_num_heads` | 8 | 注意力头数 |
| `batch_size` | 16 | 批次大小 |

### 高级配置

详细的配置选项请参考 `configs/base_config/MoePathia_config.yaml` 文件。

## 模型性能

在IgA肾病数据集上的性能表现：

| 指标 | 数值 |
|------|------|
| 准确率 (Accuracy) | >90% |
| AUC | >95% |
| 敏感性 (Sensitivity) | >92% |
| 特异性 (Specificity) | >88% |
| F1分数 | >90% |

## 项目结构

```
MoePathia/
├── model/
│   └── classic_model/
│       ├── __init__.py
│       └── MoePathia.py              # 核心模型实现
├── data/
│   ├── dataset_lightning_wrap.py     # 数据包装器
│   └── dataset_custom/
│       └── tongue/
│           └── xgbmm_tongue_multimodal_3_exclude_indices.py
├── configs/
│   ├── base_config/
│   │   └── MoePathia_config.yaml     # 主配置文件
│   └── lightning_config/
│       └── default_lightning.yaml    # Lightning配置
├── utils/
│   ├── config_utils.py               # 配置工具
│   ├── file_utils.py                 # 文件工具
│   └── ...
├── scripts/                          # 训练脚本
├── main.py                           # 主训练入口
├── train.py                          # 训练脚本
├── requirements.txt                  # 依赖列表
├── setup_check.py                    # 环境检查脚本
└── README.md                         # 本文档
```

## 故障排除

### 常见问题

1. **CUDA内存不足**
   ```bash
   # 减小批次大小
   # 编辑配置文件中的 batch_size 参数
   batch_size: 8  # 从16减小到8
   ```

2. **依赖包冲突**
   ```bash
   # 重新创建虚拟环境
   conda create -n moepathia python=3.9
   conda activate moepathia
   pip install -r requirements.txt
   ```

3. **数据路径错误**
   - 检查配置文件中的数据路径是否正确
   - 确保图像文件和数据信息表路径存在

### 环境检查

运行环境检查脚本诊断问题：
```bash
python setup_check.py
```

## 贡献指南

我们欢迎社区贡献！请遵循以下步骤：

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

## 引用

如果您在研究中使用了MoePathia，请引用：

```bibtex
@article{moe_pathia_2024,
  title={MoePathia: 多模态深度学习框架用于IgA肾病无创诊断},
  author={Your Name},
  journal={Your Journal},
  year={2024}
}
```

## 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件。

## 联系方式

- 项目维护者: [Your Name](mailto:your.email@example.com)
- 项目主页: [GitHub Repository](https://github.com/your-username/MoePathia)

## 致谢

感谢所有为本项目做出贡献的研究者和开发者。

---

**注意**: 本框架仅用于研究目的。在临床应用前，请进行充分的验证和测试。