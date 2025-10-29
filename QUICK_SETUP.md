# Quick环境快速配置指南

本文档专门为Quick环境用户提供MoePathia框架的快速配置指南。

## Quick环境特性

Quick环境通常预装了以下深度学习框架：
- PyTorch
- CUDA支持
- 常用科学计算库

## 安装步骤

### 1. 环境检查

首先检查当前环境状态：
```bash
python setup_check.py
```

### 2. 安装缺失依赖

根据检查结果，安装缺失的核心依赖：
```bash
pip install pytorch-lightning torchmetrics torch-geometric xgboost seaborn tqdm
```

### 3. 可选依赖安装

如果需要完整功能，可以安装可选依赖：
```bash
# 图像处理支持
pip install opencv-python

# 模型可解释性分析
pip install shap

# CLIP图像编码器（替代ResNet）
pip install clip-by-openai
```

### 4. 验证安装

```bash
python -c "from model.classic_model.MoePathia import MoePathia; print('✅ MoePathia 安装成功！')"
```

## 数据路径配置

在Quick环境中，建议将数据集放在以下位置：
```
/home/your-user/datasets/MoePathia/
├── tongue_Iga_data/
└── tongue_Iga_validation/
```

然后修改配置文件 `configs/base_config/MoePathia_config.yaml`：
```yaml
data:
  params:
    train:
      params:
        data_info_file: /home/your-user/datasets/MoePathia/tongue_Iga_data/data_info.xlsx
        tongue_image_dir: /home/your-user/datasets/MoePathia/tongue_Iga_data/region_images/
        face_image_dir: /home/your-user/datasets/MoePathia/tongue_Iga_data/face_images/
```

## 训练启动

在Quick环境中启动训练：

```bash
# 单GPU训练
CUDA_VISIBLE_DEVICES=0 python main.py -c configs/base_config/MoePathia_config.yaml -n quick_experiment

# 检查GPU可用性
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}')"
```

## 常见问题

### 1. 内存不足
```bash
# 减小批次大小
# 编辑 MoePathia_config.yaml
batch_size: 8  # 减小到8或更小
```

### 2. CUDA版本兼容性
```bash
# 检查CUDA版本
nvcc --version

# 检查PyTorch CUDA版本
python -c "import torch; print(torch.version.cuda)"
```

### 3. 权限问题
```bash
# 确保脚本有执行权限
chmod +x main.py
chmod +x setup_check.py
```

## 性能优化建议

### 1. 数据加载优化
```yaml
data:
  params:
    batch_size: 16  # 根据GPU内存调整
    num_workers: 4  # 数据加载进程数
```

### 2. 模型精度
```yaml
# 使用混合精度训练节省内存
lightning:
  trainer:
    precision: 16  # 混合精度
```

## 监控与调试

### 1. 查看训练日志
```bash
tail -f logs/training.log
```

### 2. 监控GPU使用
```bash
nvidia-smi
```

### 3. TensorBoard可视化
```bash
tensorboard --logdir=lightning_logs/
```

## 联系支持

如果在Quick环境中遇到问题，请：
1. 运行 `python setup_check.py` 获取环境详情
2. 检查 `logs/` 目录中的错误日志
3. 提交issue时包含环境信息

---

祝您使用愉快！🚀