import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import torch.optim as optim
import torchmetrics
from torchmetrics import ConfusionMatrix, Accuracy
import numpy as np
import sys
import os
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torchvision.models as models
from collections import defaultdict
from datetime import datetime
import traceback

# Optional dependencies
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("警告: SHAP未安装，将跳过SHAP相关功能")
import torch_geometric
import torch_geometric.nn as geom_nn
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import pickle

# 添加项目根目录到系统路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

# 导入CLIP
try:
    import clip
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False
    print("警告: CLIP未安装，将使用ResNet作为图像编码器")

# 直接导入RealMLP组件
try:
    from model.git.realmlp_td_s_standalone.mlp import ScalingLayer, NTPLinear, Mish
except ImportError:
    print("警告: 无法导入RealMLP组件，使用本地实现")
    
    class ScalingLayer(nn.Module):
        def __init__(self, n_features: int):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(n_features))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.scale[None, :]
    
    class NTPLinear(nn.Module):
        def __init__(self, in_features: int, out_features: int, zero_init: bool = False):
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            
            if zero_init:
                self.weight = nn.Parameter(0.01 * torch.randn(in_features, out_features))
                self.bias = nn.Parameter(torch.zeros(1, out_features))
            else:
                self.weight = nn.Parameter(torch.randn(in_features, out_features))
                nn.init.xavier_uniform_(self.weight)
                self.bias = nn.Parameter(torch.zeros(1, out_features))


        def forward(self, x: torch.Tensor) -> torch.Tensor:
            scale = 1.0 / np.sqrt(self.in_features)
            return scale * (x @ self.weight) + self.bias

    class Mish(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.mul(torch.tanh(torch.nn.functional.softplus(x)))

class GradualWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, multiplier, total_epoch, after_scheduler=None):
        self.multiplier = multiplier
        self.total_epoch = total_epoch
        self.after_scheduler = after_scheduler
        self.finished = False
        super().__init__(optimizer)

    def get_lr(self):
        if self.last_epoch > self.total_epoch:
            if self.after_scheduler and not self.finished:
                self.after_scheduler.base_lrs = [base_lr * self.multiplier for base_lr in self.base_lrs]
                self.finished = True
            if self.after_scheduler:
                return self.after_scheduler.get_last_lr()
            return [base_lr * self.multiplier for base_lr in self.base_lrs]
        return [base_lr * ((self.multiplier - 1.) * self.last_epoch / self.total_epoch + 1.) for base_lr in self.base_lrs]

    def step(self, epoch=None):
        if self.finished and self.after_scheduler:
            if epoch is None:
                self.after_scheduler.step(None)
            else:
                self.after_scheduler.step(epoch - self.total_epoch)
        else:
            return super().step(epoch)


class RobustAUROC(torchmetrics.AUROC):
    def reset(self):
        try:
            super().reset()
        except IndexError:
            if hasattr(self, '_states') and isinstance(self._states, list):
                self._states = []
            if hasattr(self, 'preds'):
                self.preds = []
            if hasattr(self, 'targets'):
                self.targets = []
            self._update_called = False

    
class CLIPImageEncoder(nn.Module):
    """CLIP图像编码器"""
    def __init__(self, model_name="ViT-B/32", device="cuda"):
        super().__init__()
        self.device = device
        
        if CLIP_AVAILABLE and model_name != "ResNet50":
            try:
                self.model, self.preprocess = clip.load(model_name, device=device)
                print('已经加载CLIP模型')
                # 冻结CLIP参数
                for param in self.model.parameters():
                    param.requires_grad = True
                self.feature_dim = self.model.visual.output_dim
            except Exception as e:
                # 使用ResNet作为备选
                print('使用ResNet作为备选')
                import torchvision.models as models
                self.model = models.resnet50(pretrained=True)
                self.model.fc = nn.Identity()  # 移除最后的分类层
                self.feature_dim = 2048
            
            # 冻结部分层
            for param in self.model.parameters():
                param.requires_grad = False
        else:
            # 使用ResNet作为备选
            import torchvision.models as models
            self.model = models.resnet50(pretrained=True)
            self.model.fc = nn.Identity()  # 移除最后的分类层
            self.feature_dim = 2048
            
            # 冻结部分层
            for param in self.model.parameters():
                param.requires_grad = False
    
    def forward(self, x):
        """
        Args:
            x: 图像张量 (batch_size, 3, H, W)
        Returns:
            特征向量 (batch_size, feature_dim)
        """
        if CLIP_AVAILABLE:
            try:
                return self.model.encode_image(x)
            except:
                return self.model(x)
        else:
            return self.model(x)


class SpatialAttentionModule(nn.Module):
    """空间注意力机制"""
    def __init__(self, kernel_size=7):
        super(SpatialAttentionModule, self).__init__()
        
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        attention = self.conv1(concat)
        return self.sigmoid(attention)


class TransformerModule(nn.Module):
    """Transformer编码器块"""
    def __init__(self, d_model, nhead, num_layers=1, dim_feedforward=2048, dropout=0.1):
        super(TransformerModule, self).__init__()
        
        encoder_layers = TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = TransformerEncoder(encoder_layers, num_layers=num_layers)
        
    def forward(self, x):
        return self.transformer_encoder(x)
    

class SpatialTransformerNetwork(nn.Module):
    """
    空间变换网络(Spatial-Transformer Network, STNet)
    结合卷积注意力与transformer编码器用于舌部纹理分析
    """
    def __init__(self, base_model, num_classes, drop_out=0.6, 
                 use_transformer=True, transformer_layers=2, nhead=8):
        super(SpatialTransformerNetwork, self).__init__()
        
        self.base_model = base_model
        self.use_transformer = use_transformer
        
        # 移除最后的全连接层
        if hasattr(self.base_model, 'fc'):
            num_features = self.base_model.fc.in_features
        else:
            num_features = self.base_model.classifier[1].in_features
        
        # 添加空间注意力
        self._add_spatial_attention()
        
        # 添加Transformer
        if use_transformer:
            self.transformer_dim = num_features
            self.nhead = nhead
            self.transformer_layers = transformer_layers
            
            # 位置编码
            self.pos_encoder = nn.Parameter(torch.randn(1, 1, self.transformer_dim))
            
            # Transformer编码器
            self.transformer = TransformerModule(
                d_model=self.transformer_dim,
                nhead=self.nhead,
                num_layers=self.transformer_layers,
                dim_feedforward=self.transformer_dim * 4,
                dropout=drop_out
            )
            
            # 分类器
            self.classifier = self._make_classifier(self.transformer_dim, num_classes, drop_out)
        else:
            # 原始分类器
            if hasattr(self.base_model, 'fc'):
                self.base_model.fc = self._make_classifier(num_features, num_classes, drop_out)
            else:
                self.base_model.classifier = self._make_classifier(num_features, num_classes, drop_out)
    
    def _add_spatial_attention(self):
        """在ResNet的每个残差块后添加空间注意力"""
        for name, module in self.base_model.named_children():
            if name.startswith('layer'):  # layer1, layer2, layer3, layer4
                for block_name, block in module.named_children():
                    block.spatial_attention = SpatialAttentionModule()
    
    def _make_classifier(self, in_features, num_classes, dropout_rate):
        return nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(32, num_classes)
        )
    
    def forward(self, x):
        # ResNet特征提取
        x = self.base_model.conv1(x)
        x = self.base_model.bn1(x)
        x = self.base_model.relu(x)
        x = self.base_model.maxpool(x)
        
        # 带注意力的前向传播
        x = self._forward_with_attention(self.base_model.layer1, x)
        x = self._forward_with_attention(self.base_model.layer2, x)
        x = self._forward_with_attention(self.base_model.layer3, x)
        x = self._forward_with_attention(self.base_model.layer4, x)
        
        x = self.base_model.avgpool(x)
        x = torch.flatten(x, 1)  # [batch_size, features]
        
        # 应用Transformer
        if self.use_transformer:
            # 添加序列维度: [batch_size, 1, features]
            x = x.unsqueeze(1)
            # 添加位置编码
            x = x + self.pos_encoder
            # Transformer处理
            x = self.transformer(x)  # [batch_size, 1, features]
            # 取第一个token的输出
            x = x[:, 0, :]  # [batch_size, features]
            # 分类
            x = self.classifier(x)
        else:
            # 原始分类
            x = self.base_model.fc(x)
            
        return x
    
    def _forward_with_attention(self, layer, x):
        for block in layer:
            identity = x
            out = block.conv1(x)
            out = block.bn1(out)
            out = block.relu(out)
            
            out = block.conv2(out)
            out = block.bn2(out)
            
            if hasattr(block, 'downsample') and block.downsample is not None:
                identity = block.downsample(x)
            
            out += identity
            out = block.relu(out)
            
            if hasattr(block, 'spatial_attention'):
                attention_map = block.spatial_attention(out)
                out = out * attention_map
            
            x = out
        return x


class FocusMapGenerator(nn.Module):
    """生成32×32注意力图的神经网络模块"""
    def __init__(self, input_channels, hidden_dim=64):
        super(FocusMapGenerator, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, hidden_dim, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(hidden_dim // 2)
        self.conv3 = nn.Conv2d(hidden_dim // 2, 1, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.conv3(x)
        
        # 调整到32×32
        x = F.interpolate(x, size=(32, 32), mode='bilinear', align_corners=False)
        
        # softmax归一化到(0,1)
        b, c, h, w = x.shape
        x = x.view(b, -1)
        x = F.softmax(x, dim=1)
        x = x.view(b, c, h, w)
        
        return x
    

class FocusMapAttentionModule(nn.Module):
    """
    焦点图注意力模块(Focus-Map Attention)
    用于面部特征提取，生成32×32注意力图
    """
    def __init__(self):
        super(FocusMapAttentionModule, self).__init__()
        
        # 创建基础ResNet模型
        self.backbone = models.resnet18(pretrained=False)
                # 添加分类器（为了兼容权重加载）
        self.backbone.fc = nn.Identity()  # 移除分类器
        self.classifier = nn.Sequential(
            nn.Dropout(0.6),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.6),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.6),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Dropout(0.6),
            nn.Linear(32, 10)  # 假设预训练是10分类
        )
        
        # 注意力图生成器
        self.attention_generator = FocusMapGenerator(input_channels=512)
    
    def forward(self, x):
        """
        前向传播
        Returns:
            features: 512维特征向量
            attention_map: 32×32注意力图
        """
        # 提取特征
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        features = self.backbone.layer4(x)  # [B, 512, H, W]
        
        # 生成注意力图 [B, 1, 32, 32]
        attention_map = self.attention_generator(features)
        
        # 将注意力图放大到与特征图相同尺寸
        attention_map_resized = F.interpolate(attention_map, size=features.shape[2:], 
                                            mode='bilinear', align_corners=False)
        
        # 与特征相乘（注意力加权）
        weighted_features = features * attention_map_resized
        
        # 全局平均池化
        x = F.adaptive_avg_pool2d(weighted_features, (1, 1))
        x = torch.flatten(x, 1)  # [B, 512]

        x = self.classifier(x)
        
        return x
    

class HierarchicalCrossModalFusion(nn.Module):
    def __init__(self, tabular_dim, image_dim, hidden_dim=256, num_heads=8, dropout=0.3):
        super().__init__()
        self.tabular_dim = tabular_dim
        self.image_dim = image_dim
        self.hidden_dim = hidden_dim
        
        # 多尺度投影层
        self.tabular_proj_coarse = nn.Linear(tabular_dim, hidden_dim//4)
        self.tabular_proj_mid = nn.Linear(tabular_dim, hidden_dim//2)
        self.tabular_proj_fine = nn.Linear(tabular_dim, hidden_dim)
        
        self.image_proj_coarse = nn.Linear(image_dim, hidden_dim//4)
        self.image_proj_mid = nn.Linear(image_dim, hidden_dim//2)
        self.image_proj_fine = nn.Linear(image_dim, hidden_dim)
        
        # 添加上采样层
        self.coarse_upsample = nn.Linear(hidden_dim//4, hidden_dim)
        self.mid_upsample = nn.Linear(hidden_dim//2, hidden_dim)
        
        # 金字塔融合层
        pyramid_input_dim = hidden_dim * 3
        self.pyramid_fusion = nn.Sequential(
            nn.Linear(pyramid_input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )
        
        # 多头注意力层
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # 层归一化
        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        
        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # 初始化
        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() > 1:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.)

    def forward(self, tabular_features, image_features):
        device = tabular_features.device
        
        # 多尺度投影
        tab_coarse = self.tabular_proj_coarse(tabular_features)
        tab_mid = self.tabular_proj_mid(tabular_features)
        tab_fine = self.tabular_proj_fine(tabular_features)
        
        img_coarse = self.image_proj_coarse(image_features)
        img_mid = self.image_proj_mid(image_features)
        img_fine = self.image_proj_fine(image_features)
        
        # 逐尺度融合
        fused_coarse = tab_coarse * img_coarse
        fused_mid = tab_mid * img_mid
        fused_fine = tab_fine * img_fine
        
        # 上采样
        fused_coarse_up = self.coarse_upsample(fused_coarse)
        fused_mid_up = self.mid_upsample(fused_mid)
        
        # 拼接特征
        pyramid_concat = torch.cat([fused_coarse_up, fused_mid_up, fused_fine], dim=1)
        pyramid_fused = self.pyramid_fusion(pyramid_concat)
        
        # 原始注意力机制
        tab_fine = tab_fine.unsqueeze(1)
        img_fine = img_fine.unsqueeze(1)
        features = torch.cat([tab_fine, img_fine], dim=1)
        
        attn_output, attn_weights = self.multihead_attn(features, features, features)
        self.last_attn_weights = attn_weights.detach()
        
        # 残差连接和归一化
        features = self.layer_norm1(features + self.dropout(attn_output))
        ffn_output = self.ffn(features)
        features = self.layer_norm2(features + self.dropout(ffn_output))
        
        # 平均序列维度并融合金字塔特征
        attn_fused = features.mean(dim=1)
        final_fused = attn_fused + pyramid_fused
        
        return final_fused


class MixtureOfExpertsEnsemble(nn.Module):
    """
    专家混合集成(Mixture-of-Experts Ensemble)与动态路由
    自适应选择每患者最有信息的模态，确保对缺失数据的鲁棒性
    """
    def __init__(self, input_dim, num_experts, expert_dim, num_selected=2):
        super().__init__()
        self.input_dim = input_dim
        self.num_experts = num_experts
        self.expert_dim = expert_dim
        self.num_selected = num_selected
        
        # 立即初始化门控网络和专家网络
        self.gate = nn.Linear(input_dim, num_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, expert_dim),
                nn.ReLU()
            ) for _ in range(num_experts)
        ])
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        """初始化权重"""
        nn.init.xavier_uniform_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        for expert in self.experts:
            nn.init.xavier_uniform_(expert[0].weight)
            nn.init.zeros_(expert[0].bias)
        
    def forward(self, x):
        # 检查输入维度
        if x.size(1) != self.input_dim:
            raise ValueError(
                f"输入特征维度{x.size(1)}与路由模块期望的维度{self.input_dim}不匹配"
            )
        
        # 计算门控权重
        gate_scores = self.gate(x)  # (B, num_experts)
        topk_values, topk_indices = torch.topk(
            gate_scores, self.num_selected, dim=1
        )
        topk_values = F.softmax(topk_values, dim=1)
        
        # 计算专家输出
        expert_outputs = torch.stack([
            expert(x) for expert in self.experts
        ], dim=1)  # (B, num_experts, expert_dim)
        
        # 选择topk专家输出
        batch_indices = torch.arange(
            x.size(0), device=x.device
        )[:, None].expand(-1, self.num_selected)
        
        selected_outputs = expert_outputs[batch_indices, topk_indices]  # (B, num_selected, expert_dim)
        
        # 加权求和
        output = (selected_outputs * topk_values[:, :, None]).sum(dim=1)
        
        return output, gate_scores


class MoePathia(pl.LightningModule):
    """
    MoePathia: 多模态深度学习框架用于IgA肾病无创诊断
    整合面部外观、舌部形态和临床生物标志物

    架构包含四个专业分支:
    - 空间变换网络(Spatial-Transformer Network, STNet): 结合卷积注意力与transformer编码器用于舌部纹理分析
    - 焦点图注意力模块(Focus-Map Attention): 用于面部特征提取
    - 混合表格处理器: 融合梯度提升与图神经网络用于生物标志物分析
    - 分层跨模态融合分支: 采用多尺度金字塔注意力
    - 专家混合集成(Mixture-of-Experts Ensemble): 动态路由选择每患者最有信息的模态
    """
    
    def __init__(self,
                 num_classes=2,
                 input_dim=None,
                 learning_rate=0.04,
                 hidden_layers=[64, 32],
                 xgb_feature_type='leaf',
                 xgb_model_path=None,
                 xgb_params=None,
                 clip_model_name="ViT-B/32",
                 fusion_hidden_dim=256,
                 fusion_num_heads=8,
                 fusion_dropout=0.1,
                 device_name='cuda',
                 feature_importance_file=None,
                 feature_columns=None,
                 expert_dim = 256,
                 gnn_type='gcn',  # 可选: 'gcn', 'gat', 'graphsage'
                 gnn_hidden_dim=128,
                 gnn_num_layers=2,
                 gnn_dropout=0.1):
        
        """
        Args:
            num_classes: 分类类别数
            input_dim: 表格特征输入维度
            learning_rate: 学习率
            hidden_layers: RealMLP隐藏层结构
            xgb_feature_type: XGBoost特征提取类型
            xgb_model_path: XGBoost模型保存路径
            xgb_params: XGBoost参数
            clip_model_name: CLIP模型名称
            fusion_hidden_dim: 融合层隐藏维度
            fusion_num_heads: 注意力头数
            fusion_dropout: dropout率
            device_name: 设备名称
        """
        super().__init__()
        self.save_hyperparameters()
        
        self.num_classes = num_classes
        self.input_dim = input_dim
        self.learning_rate = learning_rate
        self.hidden_layers = hidden_layers
        self.xgb_feature_type = xgb_feature_type
        self.xgb_model_path = xgb_model_path or "models/xgb_multimodal_model.json"
        self.device_name = device_name
        self.fusion_hidden_dim = fusion_hidden_dim
        self.tabular_attn_weights = None  
        self.gnn_type = gnn_type
        self.gnn_hidden_dim = gnn_hidden_dim
        self.gnn_num_layers = gnn_num_layers
        self.gnn_dropout = gnn_dropout
        # 图神经网络层
        self.gnn = self._build_gnn_layers()
        
        # XGBoost参数
        if xgb_params is None:
            self.xgb_params = {
                'objective': 'binary:logistic',
                'eval_metric': ['auc', 'logloss', 'error'],
                'max_depth': 3,
                'learning_rate': 0.1,
                'n_estimators': 100,
                'subsample': 0.7,
                'colsample_bytree': 0.7,
                'random_state': 42,
                'verbosity': 1
            }
        else:
            self.xgb_params = xgb_params
        
        # XGBoost模型
        self.xgb_model = None
        self.xgb_feature_dim = None
        
        # 尝试加载已有的XGBoost模型
        self._load_existing_xgb_model()
        
        # 如果没有加载到模型，估算特征维度
        if self.xgb_model is None:
            self._estimate_feature_dim()
        else:
            # 如果加载了模型，确定特征维度
            self._determine_feature_dim()

        # 初始化特征权重
        self.feature_importance_weights = None
        if feature_importance_file is not None:
            self._load_feature_wise_attention_weights(feature_importance_file)
        
        # 初始化注意力参数
        self.attention_scale = nn.Parameter(torch.tensor(1.0))  # 可学习缩放因子
        self.attention_bias = nn.Parameter(torch.tensor(0.0))   # 可学习偏置


        # =================== TABULAR分支构建======================
        self.hidden_dim = 128

        self.x_layer = nn.Sequential(
            NTPLinear(input_dim, self.hidden_dim // 2),
            nn.SiLU(),
            NTPLinear(self.hidden_dim // 2, self.hidden_dim // 2),
            nn.SiLU(),
        )

        self.xgb_layer = nn.Sequential(
            NTPLinear(self.xgb_feature_dim, self.hidden_dim),
            nn.SiLU(),
        )
        
        # 构建RealMLP网络
        tabular_combined_dim = self.hidden_dim + self.hidden_dim // 2 # x_layer + xgb_layer
        layers = []
        layers.append(ScalingLayer(tabular_combined_dim))
        
        prev_dim = tabular_combined_dim
        for hidden_dim in hidden_layers:
            layers.append(NTPLinear(prev_dim, hidden_dim))
            layers.append(nn.SELU())
            prev_dim = hidden_dim
        
        self.tabular_mlp = nn.Sequential(*layers)
        self.tabular_classifier = NTPLinear(prev_dim, num_classes, zero_init=False) 


        # ================== TONGUE分支构建 =================
        tongue_base_model = models.resnet18(weights="IMAGENET1K_V1")

        self.tongue_encoder = SpatialTransformerNetwork(
            base_model=tongue_base_model,
            num_classes=num_classes,  
            drop_out=0.6,
            use_transformer=True,
            transformer_layers=1,
            nhead=4
        )

        # 移除tongue_encoder自带的分类器
        if hasattr(self.tongue_encoder, 'classifier'):
            self.tongue_encoder.classifier = nn.Identity()  #

        # 分支1：给 fusion 用
        self.tongue_mlp = nn.Sequential(
            nn.Dropout(0.5),
            NTPLinear(512, 512),
            nn.SiLU(),
            nn.Dropout(0.3),
            NTPLinear(512, 256),
            nn.SiLU(),
            nn.Dropout(0.3)
        )

        # 分支2：直接送入分类器
        self.tongue_direct_classifier = nn.Sequential(
            nn.Dropout(0.6),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.6),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.6),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Dropout(0.6),
            nn.Linear(32, num_classes)
        )

        self._load_resnet_classifier_weights_to_tongue_branch("pretrained_regoin_branch/20250824_183851_epoch38_acc72.02_auc79.00.pth")
        # 冻结
        for p in self.tongue_encoder.parameters():
            p.requires_grad = False
        for p in self.tongue_direct_classifier.parameters():
            p.requires_grad = False


        # ================== FACE分支构建  ========================
        self.face_encoder = FocusMapAttentionModule( )

        if hasattr(self.face_encoder, 'classifier'):
            self.face_encoder.classifier = nn.Identity()  # 替换为恒等映射

        self.face_mlp = nn.Sequential(
            nn.Dropout(0.5),
            NTPLinear(512, 512),
            nn.SiLU(),
            nn.Dropout(0.3),
            NTPLinear(512, 256),
            nn.SiLU(),
            nn.Dropout(0.3)
        )

        # 分支2：直接送入分类器
        self.face_direct_classifier = nn.Sequential(
            nn.Dropout(0.6),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.6),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.6),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Dropout(0.6),
            nn.Linear(32, num_classes)
        )
        self._load_resnet_classifier_weights_to_face_branch("pretrained_face_branch/20250824_123035_epoch32_acc71.43_auc76.42.pth")
        
        # 可选冻结
        for p in self.face_encoder.parameters():
            p.requires_grad = False
        for p in self.face_direct_classifier.parameters():
            p.requires_grad = False

        # 在训练前执行：
        self.save_tongue_params_snapshot()
        

        #==================== FUSION分支构建=========================
        # 舌质图像和表格特征融合
        self.tongue_tabular_fusion = HierarchicalCrossModalFusion(
            tabular_dim=prev_dim,
            image_dim=256,
            hidden_dim=fusion_hidden_dim,
            num_heads=fusion_num_heads,
            dropout=fusion_dropout
        )
        
        # 舌苔图像和表格特征融合  
        self.face_tabular_fusion = HierarchicalCrossModalFusion(
            tabular_dim=prev_dim,
            image_dim=256,
            hidden_dim=fusion_hidden_dim,
            num_heads=fusion_num_heads,
            dropout=fusion_dropout
        )
        
        # 最终融合
        self.final_fusion = nn.Sequential(
            NTPLinear(fusion_hidden_dim * 2, fusion_hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.3),
            NTPLinear(fusion_hidden_dim, fusion_hidden_dim // 2),
            nn.SiLU(),
        )
        
        # 分类器 
        self.fusion_classifier = NTPLinear(fusion_hidden_dim // 2, num_classes) 
        
        #Fusion初始化
        for name, param in self.named_parameters():
            if 'pyramid' in name or 'proj_coarse' in name or 'proj_mid' in name:
                if param.dim() >= 2:  # 权重矩阵
                    nn.init.xavier_uniform_(param)
                elif 'bias' in name:  # 偏置项
                    nn.init.constant_(param, 0.1)

        print("\n=== 参数初始化验证 ===")
        for name, param in self.named_parameters():
            if 'pyramid' in name or 'proj_coarse' in name or 'proj_mid' in name:
                print(f"{name:40} | 形状: {tuple(param.shape)} | 均值: {param.data.mean().item():.4f}")
        print("="*50)
        
        print("✅ 网络初始化完成")


        #================= ENSEMBLE分支构建 ======================
        # 只添加特征适配层
        self.dim_adapter = nn.ModuleDict({
            'tabular': nn.Linear(64, 128),   # 64->128
            'tongue': nn.Identity(),         # 256保持
            'face': nn.Identity(),           # 256保持
            'fusion': nn.Linear(128, 128)    # 128保持但显式声明
        })
        
        # 计算实际输入维度 (128 + 256 + 256 + 128 = 768)
        self.moe_input_dim = 768
        
        # 初始化MoE路由
        self.moe_router = MixtureOfExpertsEnsemble(
            input_dim=self.moe_input_dim,
            num_experts=4,
            expert_dim=256,
            num_selected=2
        )
        
        self.ensemble_mlp = nn.Sequential(
            NTPLinear(expert_dim, 64),  # 使用expert_dim作为输入维度
            nn.SiLU(),
            nn.Dropout(0.3),
            NTPLinear(64, 32),
            nn.SiLU(),
            nn.Dropout(0.3),
            NTPLinear(32, num_classes)
        )


        
        # 损失函数
        self.criterion = nn.CrossEntropyLoss()
        # 指定学习率
        self.learning_rate = float(learning_rate)
        # 初始化准确度度量
        
        self.train_acc = Accuracy(task="binary")
        self.val_acc = Accuracy(task="binary")
        self.val_conf_mat = ConfusionMatrix(task="binary")
        self.val_sensitivity = torchmetrics.Recall(task="binary")
        self.val_specificity = torchmetrics.Specificity(task="binary")
        self.val_f1 = torchmetrics.F1Score(task="binary")
        self.val_auc = torchmetrics.AUROC(task="binary", validate_args=True)

        # 四个分支的独立指标 - 二分类
        self.tabular_val_acc = Accuracy(task="binary")
        self.tongue_val_acc = Accuracy(task="binary")
        self.face_val_acc = Accuracy(task="binary")
        self.fusion_val_acc = Accuracy(task="binary")

        self.tabular_train_acc = Accuracy(task="binary")
        self.tongue_train_acc = Accuracy(task="binary")
        self.face_train_acc = Accuracy(task="binary")
        self.fusion_train_acc = Accuracy(task="binary")

        self.tabular_val_auc = torchmetrics.AUROC(task="binary",validate_args=True)
        self.tongue_val_auc = torchmetrics.AUROC(task="binary", validate_args=True)
        self.face_val_auc = torchmetrics.AUROC(task="binary",  validate_args=True)
        self.fusion_val_auc = torchmetrics.AUROC(task="binary",  validate_args=True)
        
        self.best_acc = 0
        self.best_auc = 0
        self.best_epoch = 0
        self.best_info = ''

        
        # 用于收集验证数据
        self.validation_data_collected = False
        self.val_features = []
        self.val_labels = []
        
        # 用于跟踪XGBoost的指标
        self.xgb_val_acc_sum = 0.0
        self.xgb_val_auc_sum = 0.0
        self.xgb_val_count = 0
        
        #用于收集权重系数
        self.tabular_all_attn_weights = []
        self.fusion_weights_history = {
            "tongue": [],
            "face": []
        }
        # AUC数据收集
        self.val_predictions = {
            'tabular': {'probs': [], 'preds': [], 'labels': []},
            'tongue': {'probs': [], 'preds': [], 'labels': []},
            'face': {'probs': [], 'preds': [], 'labels': []},
            'fusion': {'probs': [], 'preds': [], 'labels': []},
            'ensemble': {'probs': [], 'preds': [], 'labels': []}
        }
        # 用于保存最佳epoch预测结果的目录
        self.model_name = "Ours"
        self.comparison_dir = "comparison_probs"
        os.makedirs(self.comparison_dir, exist_ok=True)

        # 添加用于统计舌图分支决策的metrics
        self.val_tongue_confidence = torchmetrics.MeanMetric()
        self.val_used_tongue_confidence = torchmetrics.MeanMetric()
        self.val_use_tongue_count = torchmetrics.SumMetric()
        self.val_total_samples = torchmetrics.SumMetric()
        self.val_high_conf_count = torchmetrics.SumMetric().to(self.device)


    def _load_feature_wise_attention_weights(self, feature_importance_file):
        """加载特征重要性权重"""
        try:
            print(f"\n=== 正在加载特征权重 ===")
            print(f"权重文件路径: {feature_importance_file}")
            
            # 检查文件是否存在
            if not os.path.exists(feature_importance_file):
                print(f"❌ 权重文件不存在: {feature_importance_file}")
                return
                
            # 读取CSV文件
            importance_df = pd.read_csv(feature_importance_file)
            if importance_df.empty:
                print("❌ 权重文件为空")
                return
                
            # 检查必要列是否存在
            if 'Feature' not in importance_df.columns or 'Importance' not in importance_df.columns:
                print("❌ 权重文件缺少'Feature'或'Importance'列")
                return
                
            # 过滤掉_NA结尾的特征
            importance_df = importance_df[~importance_df['Feature'].str.endswith('_NA')]
            print(f"\n成功加载 {len(importance_df)} 个特征权重")
            
            # 构建权重字典
            importance_dict = {row['Feature']: float(row['Importance']) 
                            for _, row in importance_df.iterrows()}
            
            # 获取有效特征列
            if not hasattr(self, 'feature_columns') or not self.feature_columns:
                print("\n⚠️ 警告: feature_columns 未定义，将使用权重文件中的特征顺序")
                valid_columns = importance_df['Feature'].tolist()
            else:
                valid_columns = [col for col in self.feature_columns 
                            if not col.endswith('_NA')]
                print(f"\n有效特征列数: {len(valid_columns)} (已过滤_NA列)")
            
            # 准备权重
            weights = []
            missing_cols = []
            for col in valid_columns:
                if col in importance_dict:
                    weights.append(importance_dict[col])
                else:
                    weights.append(1.0)  # 默认权重
                    missing_cols.append(col)
            
            # 转换为tensor
            self.feature_wise_attention_weights = nn.Parameter(
                torch.tensor(weights, dtype=torch.float32),
                requires_grad=True
            )
            
            # 打印调试信息
            print("\n===== 权重加载结果 =====")
            print(f"总特征数: {len(valid_columns)}")
            print(f"匹配到的权重数: {len(valid_columns) - len(missing_cols)}")
            print(f"使用默认权重的特征数: {len(missing_cols)}")
            
            if missing_cols:
                print(f"未匹配到的特征: {missing_cols[:5]}... (显示前5个)")
            
            print("\n权重加载完成!")
            
        except Exception as e:
            print(f"\n!!! 权重加载错误 !!!")
            print(f"错误类型: {type(e).__name__}")
            print(f"错误详情: {str(e)}")
            print(traceback.format_exc())
            self.feature_wise_attention_weights = None

    def _add_tongue_spatial_attention(self):
        """在ResNet的每个残差块后添加空间注意力"""
        for name, module in self.tongue_encoder.named_children():
            if name.startswith('layer'):  # layer1, layer2, layer3, layer4
                for block_name, block in module.named_children():
                    # 在每个残差块后添加空间注意力
                    block.spatial_attention = SpatialAttention()

    def _tongue_forward_with_attention(self, x):
        """带空间注意力的tongue分支前向传播"""
        # ResNet标准前向传播
        x = self.tongue_encoder.conv1(x)
        x = self.tongue_encoder.bn1(x)
        x = self.tongue_encoder.relu(x)
        x = self.tongue_encoder.maxpool(x)
        
        # 对每个layer应用带注意力的前向传播
        x = self._forward_tongue_with_attention(self.tongue_encoder.layer1, x)
        x = self._forward_tongue_with_attention(self.tongue_encoder.layer2, x)
        x = self._forward_tongue_with_attention(self.tongue_encoderlayer3, x)
        x = self._forward_tongue_with_attention(self.tongue_rencoder.layer4, x)
        
        return x

    def _forward_tongue_with_attention(self, layer, x):
        """对单个layer应用带注意力的前向传播"""
        for block in layer:
            identity = x
            
            # 标准残差块前向传播
            out = block.conv1(x)
            out = block.bn1(out)
            out = block.relu(out)
            
            out = block.conv2(out)
            out = block.bn2(out)
            
            # 下采样如果需要
            if hasattr(block, 'downsample') and block.downsample is not None:
                identity = block.downsample(x)
            
            # 残差连接
            out += identity
            out = block.relu(out)
            
            # 应用空间注意力
            if hasattr(block, 'spatial_attention'):
                attention_map = block.spatial_attention(out)
                out = out * attention_map
            
            x = out
        return x
    
    def _load_resnet_classifier_weights_to_tongue_branch(self, pretrained_path: str):
        """加载完整的预训练权重，包括完全匹配的分类器权重"""
        if not os.path.exists(pretrained_path):
            print(f"❌ 预训练权重文件不存在: {pretrained_path}")
            return
        
        state_dict = torch.load(pretrained_path, map_location='cpu')   
            # 按组件分类打印参数
        components = {}
        for key in state_dict.keys():
            # 提取组件名称（第一个点之前的部分）
            if '.' in key:
                comp = key.split('.')[0]
            else:
                comp = key
            
            if comp not in components:
                components[comp] = []
            components[comp].append(key)
        
        tongue_state = {}

        for k, v in state_dict.items():
            if k.startswith('model.classifier.'):
                new_key = k.replace('model.classifier.', 'tongue_direct_classifier.')
                tongue_state[new_key] = v
            elif k.startswith('model.base_model.'):
                new_key = k.replace('model.base_model.', 'tongue_encoder.base_model.')  # 只替换model.base_model为tongue_encoder.base_tongue_encoder
                tongue_state[new_key] = v            
            elif k.startswith('model.'):
                new_key = k.replace('model.', 'tongue_encoder.')  # 仅替换'model.'
                tongue_state[new_key] = v    

        # 加载状态字典
        missing_keys, unexpected_keys = self.load_state_dict(tongue_state, strict=False)
        print(f"📊 成功加载 {len(tongue_state)} 个参数")     
                
        if missing_keys:
            print(f"⚠️  缺失的键: {len(missing_keys)}个")
            for key in missing_keys[:10]:
                print(f"   - {key}")
                
        if unexpected_keys:
            print(f"⚠️  意外的键: {len(unexpected_keys)}个")
            for key in unexpected_keys[:10]:
                print(f"   - {key}")

        print(f"✅ 成功加载并映射权重：{pretrained_path}")

    def _load_resnet_classifier_weights_to_face_branch(self, pretrained_path: str):
        """加载完整的预训练权重，包括完全匹配的分类器权重"""
        if not os.path.exists(pretrained_path):
            print(f"❌ 预训练权重文件不存在: {pretrained_path}")
            return
        
        state_dict = torch.load(pretrained_path, map_location='cpu')   
        face_state = {}

        for k, v in state_dict.items():
            if k.startswith('classifier.'):
                new_key = k.replace('classifier.', 'face_direct_classifier.')
                face_state[new_key] = v
            elif k.startswith('backbone.'):
                new_key = k.replace('backbone.', 'face_encoder.backbone.')  
                face_state[new_key] = v            
            elif k.startswith('attention_map_generator.'):
                new_key = k.replace('attention_map_generator.', 'face_encoder.attention_generator.') 
                face_state[new_key] = v             

        # 加载状态字典
        missing_keys, unexpected_keys = self.load_state_dict(face_state, strict=False)
        print(f"📊 成功加载 {len(face_state)} 个参数")
                
                
        if missing_keys:
            print(f"⚠️  缺失的键: {len(missing_keys)}个")
            for key in missing_keys[:10]:
                print(f"   - {key}")
                
        if unexpected_keys:
            print(f"⚠️  意外的键: {len(unexpected_keys)}个")
            for key in unexpected_keys[:10]:
                print(f"   - {key}")

        print(f"✅ 成功加载并映射权重：{pretrained_path}")

    def save_tongue_params_snapshot(self):
        """保存tongue_resnet和tongue_direct_classifier的参数快照"""
        self._tongue_params_before = {
            name: param.detach().clone().cpu()
            for name, param in self.named_parameters()
            if name.startswith('tongue_resnet') or name.startswith('tongue_direct_classifier')
        }
        print("✅ 已保存tongue分支训练前的参数快照")

    def apply_feature_wise_attention_weights(self, x):
        """
        应用特征注意力机制
        Args:
            x: 输入特征 (batch_size, input_dim)
        Returns:
            加权后的特征 (batch_size, input_dim)
        """
        if self.feature_importance_weights is None:
            return x  # 如果没有初始化权重，直接返回原始特征
        
        # 确保权重在正确设备上
        weights = self.feature_importance_weights.to(x.device)
        scale = self.attention_scale.to(x.device)
        bias = self.attention_bias.to(x.device)
        
        # 计算动态注意力权重 (使用softmax确保权重和为1)
        attention_weights = F.softmax(scale * weights + bias, dim=0)
        
        # 应用注意力
        weighted_x = x * attention_weights.unsqueeze(0)  # 广播到batch维度
        
        return weighted_x

    def _build_gnn_layers(self):
        """构建图神经网络层"""
        gnn_layers = []
        
        if self.gnn_type == 'gcn':
            # GCN卷积层
            gnn_layers.append((
                geom_nn.GCNConv(self.input_dim, self.gnn_hidden_dim),
                'x, edge_index -> x'
            ))
        elif self.gnn_type == 'gat':
            # GAT卷积层
            gnn_layers.append((
                geom_nn.GATConv(self.input_dim, self.gnn_hidden_dim),
                'x, edge_index -> x'
            ))
        elif self.gnn_type == 'graphsage':
            # GraphSAGE层
            gnn_layers.append((
                geom_nn.SAGEConv(self.input_dim, self.gnn_hidden_dim),
                'x, edge_index -> x'
            ))
        
        gnn_layers.append(nn.ReLU())
        gnn_layers.append(nn.Dropout(self.gnn_dropout))
        
        # 隐藏层
        for _ in range(self.gnn_num_layers - 1):
            if self.gnn_type == 'gcn':
                gnn_layers.append((
                    geom_nn.GCNConv(self.gnn_hidden_dim, self.gnn_hidden_dim),
                    'x, edge_index -> x'
                ))
            elif self.gnn_type == 'gat':
                gnn_layers.append((
                    geom_nn.GATConv(self.gnn_hidden_dim, self.gnn_hidden_dim),
                    'x, edge_index -> x'
                ))
            elif self.gnn_type == 'graphsage':
                gnn_layers.append((
                    geom_nn.SAGEConv(self.gnn_hidden_dim, self.gnn_hidden_dim),
                    'x, edge_index -> x'
                ))
            
            gnn_layers.append(nn.ReLU())
            gnn_layers.append(nn.Dropout(self.gnn_dropout))
        
        return geom_nn.Sequential('x, edge_index', gnn_layers)
    
    def _load_existing_xgb_model(self):
        """加载已有的XGBoost模型（如果存在）"""
        if self.xgb_model_path and os.path.exists(self.xgb_model_path):
            try:
                print(f"🔄 发现已有XGBoost模型，正在加载: {self.xgb_model_path}")
                
                # 创建XGBoost分类器实例
                self.xgb_model = xgb.XGBClassifier(**self.xgb_params)
                
                # 加载已训练的模型
                self.xgb_model.load_model(self.xgb_model_path)
                
                print(f"✅ XGBoost模型加载成功！")
                
                # 获取模型信息
                if hasattr(self.xgb_model, 'n_estimators'):
                    print(f"📊 模型信息 - n_estimators: {self.xgb_model.n_estimators}")
                else:
                    print("📊 模型已加载，但无法获取详细信息")
                
                return True
                
            except Exception as e:
                print(f"❌ 加载XGBoost模型失败: {e}")
                print(f"   将重新训练模型...")
                self.xgb_model = None
                return False
        else:
            if self.xgb_model_path:
                print(f"📝 XGBoost模型文件不存在: {self.xgb_model_path}")
                print(f"   将在训练时创建新模型...")
            else:
                print(f"📝 未指定XGBoost模型路径，将使用默认路径创建新模型")
            return False
    
    def _estimate_feature_dim(self):
        """估算XGBoost特征维度"""
        estimated_n_estimators = self.xgb_params.get('n_estimators', 100)
        
        if self.xgb_feature_type == 'leaf':
            self.xgb_feature_dim = estimated_n_estimators
        elif self.xgb_feature_type == 'pred':
            self.xgb_feature_dim = estimated_n_estimators + 1
        elif self.xgb_feature_type == 'both':
            self.xgb_feature_dim = 2 * estimated_n_estimators + 1
        else:
            raise ValueError(f"不支持的特征类型: {self.xgb_feature_type}")
        
        print(f"估算XGBoost特征维度: {self.xgb_feature_dim} (类型: {self.xgb_feature_type})")
    
    def prepare_model(self, train_loader, val_loader=None):
        """预训练XGBoost模型"""
        if self.xgb_model is not None:
            print("✅ XGBoost模型已存在，跳过预训练")
            print(f"   模型路径: {self.xgb_model_path}")
            print(f"   特征维度: {self.xgb_feature_dim}")
            return self
        
        print("开始预训练XGBoost模型...")
        
        # 从数据加载器中提取所有数据
        train_features = []
        train_labels = []
        
        print("正在提取训练数据...")
        for batch_idx, batch in enumerate(train_loader):
            X_batch = batch['tabular'].cpu().numpy()
            y_batch = batch['label'].cpu().numpy()
            
            # 如果输入维度是47，只使用前46个特征
            if X_batch.shape[1] != self.input_dim:
                X_batch = X_batch[:, :self.input_dim]
            
            train_features.append(X_batch)
            train_labels.append(y_batch)
            
            if batch_idx % 50 == 0:
                total_samples = sum(len(f) for f in train_features)
                print(f"  已提取 {batch_idx + 1} 个批次, {total_samples} 个训练样本")
        
        # 合并所有训练数据
        X_train = np.vstack(train_features)
        y_train = np.concatenate(train_labels)
        
        print(f"训练数据提取完成: {X_train.shape[0]} 个样本, {X_train.shape[1]} 个特征")
        
        # 提取验证数据（如果提供）
        X_val, y_val = None, None
        if val_loader is not None:
            print("正在提取验证数据...")
            val_features = []
            val_labels = []
            
            for batch in val_loader:
                X_batch = batch['tabular'].cpu().numpy()
                y_batch = batch['label'].cpu().numpy()
                
                if X_batch.shape[1] != self.input_dim:
                    X_batch = X_batch[:, :self.input_dim]
                
                val_features.append(X_batch)
                val_labels.append(y_batch)
            
            X_val = np.vstack(val_features)
            y_val = np.concatenate(val_labels)
            print(f"验证数据提取完成: {X_val.shape[0]} 个样本")
        
        # 训练XGBoost模型
        self.train_xgboost_model(X_train, y_train, X_val, y_val)
        
        print("✅ XGBoost模型预训练完成！")
        return self
    
    def train_xgboost_model(self, X_train, y_train, X_val=None, y_val=None):
        """训练XGBoost模型"""
        print("开始训练XGBoost模型...")
        
        # 创建XGBoost分类器
        self.xgb_model = xgb.XGBClassifier(**self.xgb_params)
        
        # 准备验证集
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
        
        # 训练模型
        self.xgb_model.fit(X_train, y_train, 
                          eval_set=eval_set,
                          verbose=True)
        
        # 更新特征维度
        self._determine_feature_dim()
        
        # 计算并输出训练指标
        self._evaluate_xgb_model(X_train, y_train, X_val, y_val)
        
        # 保存模型
        os.makedirs(os.path.dirname(self.xgb_model_path), exist_ok=True)
        self.xgb_model.save_model(self.xgb_model_path)
        print(f"XGBoost模型已保存到: {self.xgb_model_path}")
        
        return self.xgb_model
    
    def _determine_feature_dim(self):
        """根据XGBoost模型确定特征维度"""
        if self.xgb_model is None:
            return
        
        try:
            n_estimators = self.xgb_model.n_estimators
            print(f"从XGBoost模型获取的n_estimators: {n_estimators}")
            
            if self.xgb_feature_type == 'leaf':
                self.xgb_feature_dim = n_estimators
            elif self.xgb_feature_type == 'pred':
                self.xgb_feature_dim = n_estimators + 1
            elif self.xgb_feature_type == 'both':
                self.xgb_feature_dim = 2 * n_estimators + 1
            
            print(f"XGBoost特征维度: {self.xgb_feature_dim} (类型: {self.xgb_feature_type})")
            
        except Exception as e:
            print(f"确定XGBoost特征维度时出错: {e}")
    
    def _evaluate_xgb_model(self, X_train, y_train, X_val=None, y_val=None):
        """评估XGBoost模型性能"""
        if self.xgb_model is None:
            print("警告: XGBoost模型为None，跳过评估")
            return
            
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
        from sklearn.metrics import roc_auc_score, f1_score, recall_score, precision_score
        
        print("\n" + "="*80)
        print("XGBoost 分类结果")
        print("="*80)
        
        # 训练集评估
        y_train_pred = self.xgb_model.predict(X_train)
        y_train_proba = self.xgb_model.predict_proba(X_train)[:, 1]
        
        train_accuracy = accuracy_score(y_train, y_train_pred) * 100
        train_f1 = f1_score(y_train, y_train_pred, average='macro') * 100
        train_auc = roc_auc_score(y_train, y_train_proba) * 100
        
        print(f"训练集结果:")
        print(f"  准确率 (Accuracy): {train_accuracy:.2f}%")
        print(f"  F1分数 (F1-Score): {train_f1:.2f}%")
        print(f"  AUC: {train_auc:.2f}%")
        
        # 验证集评估（如果提供）
        if X_val is not None and y_val is not None:
            y_val_pred = self.xgb_model.predict(X_val)
            y_val_proba = self.xgb_model.predict_proba(X_val)[:, 1]
            
            val_accuracy = accuracy_score(y_val, y_val_pred) * 100
            val_f1 = f1_score(y_val, y_val_pred, average='macro') * 100
            val_auc = roc_auc_score(y_val, y_val_proba) * 100
            
            print(f"\n测试集结果:")
            print(f"  准确率 (Accuracy): {val_accuracy:.2f}%")
            print(f"  F1分数 (F1-Score): {val_f1:.2f}%")
            print(f"  AUC: {val_auc:.2f}%")
        
        print("="*80)
    
    def extract_xgb_features(self, x):
        """使用XGBoost模型提取特征"""
        if self.xgb_model is None:
            print("Warning: XGBoost模型未初始化，使用占位符特征")
            X_np = x.cpu().numpy() if isinstance(x, torch.Tensor) else x
            batch_size = X_np.shape[0]
            
            # 确保xgb_feature_dim不为None
            if self.xgb_feature_dim is None:
                self._estimate_feature_dim()
            
            placeholder_features = np.zeros((batch_size, self.xgb_feature_dim), dtype=np.float32)
            return torch.FloatTensor(placeholder_features)
        
        X_np = x.cpu().numpy() if isinstance(x, torch.Tensor) else x
        
        features = []
        
        if self.xgb_feature_type in ['leaf', 'both']:
            leaf_indices = self.xgb_model.apply(X_np)
            features.append(leaf_indices.astype(np.float32))
        
        if self.xgb_feature_type in ['pred', 'both']:
            pred_proba = self.xgb_model.predict_proba(X_np)[:, 1].reshape(-1, 1)
            pred_class = self.xgb_model.predict(X_np).reshape(-1, 1)
            features.extend([pred_proba.astype(np.float32), pred_class.astype(np.float32)])
        
        combined_features = np.concatenate(features, axis=1)
        return torch.FloatTensor(combined_features)

    def forward(self, tongue_images, face_images, tabular_data, edge_index=None, batch=None):
        """
        前向传播
        Args:
            batch: 包含 'tongue', 'face', 'tabular' 的字典
        Returns:
            dict: 包含四个分支的预测结果
        """
        
        tongue_feat_512 = self.tongue_encoder(tongue_images) 
        tongue_processed = self.tongue_mlp(tongue_feat_512)
        face_feat_512 = self.face_encoder(face_images)
        face_processed = self.face_mlp(face_feat_512)
       
       #================ 用GNN处理表格数据 ==================
        if edge_index is not None and batch is not None:
            # 使用GNN处理表格特征
            gnn_features = self.gnn(tabular_data, edge_index)
            
            # 全局平均池化
            gnn_global = geom_nn.global_mean_pool(gnn_features, batch)
            
            # 将GNN处理后的特征作为新的表格特征
            processed_tabular = gnn_global
        else:
            # 如果没有图结构，使用原始表格数据
            processed_tabular = tabular_data
        # XGBoost特征提取
        xgb_features = self.extract_xgb_features(processed_tabular)
        if xgb_features.device != self.device:
            xgb_features = xgb_features.to(self.device)

        #==============表格特征处理 应用特征注意力机制============
        attended_tabular = self.apply_feature_wise_attention_weights(processed_tabular)
        x_processed = self.x_layer(attended_tabular)
        xgb_processed = self.xgb_layer(xgb_features)
        
        # 合并表格特征
        tabular_combined = torch.cat((x_processed, xgb_processed), dim=1)
        tabular_features = self.tabular_mlp(tabular_combined)
        
        # 交叉注意力融合
        tongue_tabular_fused = self.tongue_tabular_fusion(tabular_features, tongue_processed)
        face_tabular_fused = self.face_tabular_fusion(tabular_features, face_processed)
        
        # 最终融合
        final_fused = torch.cat([tongue_tabular_fused, face_tabular_fused], dim=1)
        final_features = self.final_fusion(final_fused)
        
        # 四个分支的预测（二分类，输出单个logit）
        tabular_logits = self.tabular_classifier(tabular_features)  # (batch_size, 1)
        tongue_logits = self.tongue_direct_classifier(tongue_feat_512)      
        face_logits = self.face_direct_classifier(face_feat_512) 
        fusion_logits = self.fusion_classifier(final_features)    

        #============== 对ensemble使用MoE#=====================
        fused_feat = self.final_fusion(final_fused)  # (B, 256) 

        adapted_feats = [
                self.dim_adapter['tabular'](tabular_features),
                self.dim_adapter['tongue'](tongue_processed),
                self.dim_adapter['face'](face_processed),
                self.dim_adapter['fusion'](fused_feat)
            ]
            
        # 拼接特征
        router_input = torch.cat(adapted_feats, dim=1)
        # 应用MoE路由
        routed_output, gate_scores = self.moe_router(router_input)
        # 最终分类
        ensemble_logits = self.ensemble_mlp(routed_output)
        
        return {
            'tabular': tabular_logits,
            'tongue': tongue_logits,
            'face': face_logits,
            'fusion': fusion_logits,
            'ensemble': ensemble_logits  # 新增集成预测
        }
    
    def training_step(self, batch, batch_idx):
        """训练步骤"""
        # 提取输入
        tongue_images = batch['tongue'].to(self.device)  # (batch_size, 3, H, W)
        face_images = batch['face'] .to(self.device)    # (batch_size, 3, H, W)
        tabular_data = batch['tabular'].to(self.device)  # (batch_size, input_dim)
        labels = batch['label'].to(self.device)
        
        # 提取图结构信息
        edge_index = batch.get('edge_index', None)
        batch_idx = batch.get('batch', None)
        
        if edge_index is not None:
            edge_index = edge_index.to(self.device)
        if batch_idx is not None:
            batch_idx = batch_idx.to(self.device)
        
        # 前向传播
        outputs = self(tongue_images, face_images, tabular_data, edge_index, batch_idx)
       
        # 分支损失计算
        tabular_loss = self.criterion(outputs['tabular'], labels)
        tongue_loss = self.criterion(outputs['tongue'], labels)
        face_loss = self.criterion(outputs['face'], labels)
        fusion_loss = self.criterion(outputs['fusion'], labels)
        ensemble_loss = self.criterion(outputs['ensemble'], labels)
        
        # 总损失计算
        total_loss = tabular_loss +  tongue_loss + face_loss + fusion_loss + 3.0 * ensemble_loss
        
        # 分支准确率计算
        ensemble_probs = torch.softmax(outputs['ensemble'], dim=1) 
        ensemble_probs = ensemble_probs[:, 1]  # 取第二个类别的概率作为正类概率
        ensemble_preds = (ensemble_probs > 0.5).long() # 使用binary指标
        self.train_acc(ensemble_preds, labels)

        tongue_probs = torch.softmax(outputs['tongue'], dim=1) 
        tongue_probs = tongue_probs[:, 1]  
        tongue_preds = (tongue_probs > 0.5).long()
        self.tongue_train_acc(tongue_preds, labels)

        face_probs = torch.softmax(outputs['face'], dim=1) 
        face_probs = face_probs[:, 1] 
        face_preds = (face_probs > 0.5).long() 
        self.face_train_acc(face_preds, labels)

        tabular_probs = torch.softmax(outputs['tabular'], dim=1)  
        tabular_probs = tabular_probs[:, 1]  
        tabular_preds = (tabular_probs > 0.5).long() 
        self.tabular_train_acc(tabular_preds, labels)

        fusion_probs = torch.softmax(outputs['fusion'], dim=1)  
        fusion_probs = fusion_probs[:, 1]  
        fusion_preds = (fusion_probs > 0.5).long() 
        self.fusion_train_acc(fusion_preds, labels)

        # 记录损失
        self.log('train_loss', total_loss, prog_bar=False)
        self.log('train_tabular_loss', tabular_loss)
        self.log('train_tongue_loss', tongue_loss)
        self.log('train_face_loss', face_loss)
        self.log('train_fusion_loss', fusion_loss)
        self.log('train_ensemble_loss', ensemble_loss)
        self.log('train_acc', self.train_acc, prog_bar=False)
        self.log('tongue_train_acc', self.tongue_train_acc, prog_bar=False)
        self.log('face_train_acc', self.face_train_acc, prog_bar=False)
        self.log('tabular_train_acc', self.tabular_train_acc, prog_bar=False)
        self.log('fusion_train_acc', self.fusion_train_acc, prog_bar=False)
        
        return total_loss

    def on_train_epoch_start(self):
        """训练 epoch 开始时打印每组学习率"""
        optimizer = self.optimizers()

        print("\n 当前 epoch 分组学习率状态:")
        for i, group in enumerate(optimizer.param_groups):
            group_name = group.get('name', f"group_{i}")
            lr = group['lr']
            print(f"  🔹 [{group_name}] lr = {lr:.6f}")
        print("-" * 60)

    def validation_step(self, batch, batch_idx):
        """验证步骤"""
        tongue_images = batch['tongue'].to(self.device)  # (batch_size, 3, H, W)
        face_images = batch['face'] .to(self.device)    # (batch_size, 3, H, W)
        tabular_data = batch['tabular'].to(self.device)  # (batch_size, input_dim)
        labels = batch['label'].to(self.device)
        
        # 收集验证数据用于XGBoost评估
        if not self.validation_data_collected:
            struct_np = tabular_data.cpu().numpy()
            labels_np = labels.cpu().numpy()
            
            if struct_np.shape[1] != self.input_dim:
                struct_np = struct_np[:, :self.input_dim]
            
            self.val_features.append(struct_np)
            self.val_labels.append(labels_np)
        
        # XGBoost单独性能评估
        if self.xgb_model is not None:
            struct_np = tabular_data.cpu().numpy()
            labels_np = labels.cpu().numpy()
            
            if struct_np.shape[1] == 47 and self.input_dim == 46:
                struct_np = struct_np[:, :-1]
            
            xgb_probs = self.xgb_model.predict_proba(struct_np)[:, 1]
            xgb_preds = self.xgb_model.predict(struct_np)
            
            xgb_correct = (xgb_preds == labels_np).sum()
            xgb_total = len(labels_np)
            xgb_acc = xgb_correct / xgb_total
            
            self.xgb_val_acc_sum += xgb_acc * xgb_total
            self.xgb_val_count += xgb_total
            
            self.log("xgb_val_acc", xgb_acc, prog_bar=False, sync_dist=True)
            
            # 计算XGBoost的AUC（二分类）
            try:
                xgb_auc = roc_auc_score(labels_np, xgb_probs)
                self.xgb_val_auc_sum += xgb_auc * xgb_total
                self.log("xgb_val_auc", float(xgb_auc), prog_bar=False, sync_dist=True)
            except ValueError:
                pass
        
        # 前向传播
        outputs = self(tongue_images, face_images, tabular_data)

        #============tongue分支置信度大于0.9单独决策======================
        # 计算舌图分支的置信度
        tongue_probs = torch.softmax(outputs['tongue'], dim=1)
        tongue_confidences, _ = torch.max(tongue_probs, dim=1)

        # 创建mask标记高置信度样本（>0.9）
        high_confidence_mask = tongue_confidences > 0.9

        # 高置信度样本：使用整体ensemble预测
        ensemble_preds = torch.argmax(outputs['ensemble'], dim=1)

        # 低置信度样本：使用其他分支的集成预测（排除tongue分支）
        other_branch_logits = torch.stack([
            outputs['tabular'],
            outputs['face'],
            outputs['fusion']
        ], dim=1)  # shape: (batch_size, 3, num_classes)

        # 统计信息收集
        batch_high_conf_count = torch.sum(high_confidence_mask).item()
        batch_total_samples = len(labels)
        batch_avg_tongue_confidence = torch.mean(tongue_confidences).item()

        self.val_tongue_confidence.update(tongue_confidences)
        self.val_high_conf_count.update(torch.tensor([batch_high_conf_count]).to(self.device))
        self.val_total_samples.update(torch.tensor([batch_total_samples]).to(self.device))

        # 计算损失
        tabular_loss = self.criterion(outputs['tabular'], labels)
        tongue_loss = self.criterion(outputs['tongue'], labels)
        face_loss = self.criterion(outputs['face'], labels)
        fusion_loss = self.criterion(outputs['fusion'], labels)
        ensemble_loss = self.criterion(outputs['ensemble'], labels)
        total_loss = tabular_loss + tongue_loss + face_loss + fusion_loss + 3.0 * ensemble_loss

        # 分支准确率计算
        ensemble_probs = torch.softmax(outputs['ensemble'], dim=1) 
        ensemble_probs = ensemble_probs[:, 1]  # 取第二个类别的概率作为正类概率
        ensemble_preds = (ensemble_probs > 0.5).long() # 使用binary指标

        tongue_probs = torch.softmax(outputs['tongue'], dim=1) 
        tongue_probs = tongue_probs[:, 1]  
        tongue_preds = (tongue_probs > 0.5).long() 

        face_probs = torch.softmax(outputs['face'], dim=1) 
        face_probs = face_probs[:, 1]  
        face_preds = (face_probs > 0.5).long() 

        tabular_probs = torch.softmax(outputs['tabular'], dim=1) 
        tabular_probs = tabular_probs[:, 1]  
        tabular_preds = (tabular_probs > 0.5).long() 

        fusion_probs = torch.softmax(outputs['fusion'], dim=1) 
        fusion_probs = fusion_probs[:, 1]  
        fusion_preds = (fusion_probs > 0.5).long() 

        # 更新四个分支的独立指标
        self.tabular_val_acc(tabular_preds, labels)
        self.tongue_val_acc(tongue_preds, labels)
        self.face_val_acc(face_preds, labels)
        self.fusion_val_acc(fusion_preds, labels)
        self.tongue_val_auc(tongue_probs, labels)
        self.face_val_auc(face_probs, labels)
        self.tabular_val_auc(tabular_probs, labels)
        self.fusion_val_auc(fusion_probs, labels)
        # 使用集成分支计算总体指标
        self.val_acc(ensemble_preds, labels)
        self.val_conf_mat(ensemble_preds, labels)
        self.val_sensitivity(ensemble_preds, labels)
        self.val_specificity(ensemble_preds, labels)
        self.val_f1(ensemble_preds, labels)
        self.val_auc(ensemble_probs, labels)

        # 记录损失和指标
        self.log("val_loss", total_loss, prog_bar=False)
        self.log("val_tabular_loss", tabular_loss)
        self.log("val_tongue_loss", tongue_loss)
        self.log("val_face_loss", face_loss)
        self.log("val_fusion_loss", fusion_loss)
        self.log("val_ensemble_loss", ensemble_loss)
        self.log("val_acc", self.val_acc, prog_bar=False)
        self.log("val_sensitivity", self.val_sensitivity, prog_bar=False)
        self.log("val_specificity", self.val_specificity, prog_bar=False)
        self.log("val_f1", self.val_f1, prog_bar=False)
        self.log("val_auc", self.val_auc, prog_bar=False)
        
        # 记录四个分支的独立准确率
        self.log("val_tabular_acc", self.tabular_val_acc, prog_bar=False)
        self.log("val_tongue_acc", self.tongue_val_acc, prog_bar=False)
        self.log("val_face_acc", self.face_val_acc, prog_bar=False)
        self.log("val_fusion_acc", self.fusion_val_acc, prog_bar=False)
        self.log("val_tabular_auc", self.tabular_val_auc, prog_bar=False)
        self.log("val_tongue_auc", self.tongue_val_auc, prog_bar=False)
        self.log("val_face_auc", self.face_val_auc, prog_bar=False)
        self.log("val_fusion_auc", self.fusion_val_auc, prog_bar=False)

        return {
            'val_loss': total_loss,
            'val_acc': self.val_acc,
            'val_sensitivity': self.val_sensitivity,
            'val_specificity': self.val_specificity,
            'val_f1': self.val_f1,
            'val_auc': self.val_auc,
            'batch_total_samples': batch_total_samples,
            'batch_avg_tongue_confidence': batch_avg_tongue_confidence
        }

    def on_validation_epoch_start(self):
        """在每个验证epoch开始时初始化统计指标"""
        # 初始化用于统计舌图分支决策的metrics
        self.val_tongue_confidence = torchmetrics.MeanMetric().to(self.device)
        self.val_used_tongue_confidence = torchmetrics.MeanMetric().to(self.device)
        self.val_use_tongue_count = torchmetrics.SumMetric().to(self.device)
        self.val_total_samples = torchmetrics.SumMetric().to(self.device)

    def on_validation_epoch_end(self):
        """验证轮次结束时的回调"""
        # 跳过第0轮的验证结果（通常第0轮是初始状态）
        if self.current_epoch == 0:
            print("跳过第0轮的验证结果记录")
            return
    
        # 如果是第一次验证完成，标记验证数据收集完成
        if not self.validation_data_collected and len(self.val_features) > 0:
            self.validation_data_collected = True
            print(f"\n收集了 {len(self.val_features)} 个验证批次的数据")
        
        # 获取混淆矩阵和指标
        val_conf_mat = self.val_conf_mat.compute().cpu().numpy()
        train_acc_epoch = self.train_acc.compute() * 100
        val_acc_epoch = self.val_acc.compute() * 100
        val_sensitivity_epoch = self.val_sensitivity.compute().item() * 100
        val_specificity_epoch = self.val_specificity.compute().item() * 100
        val_f1_epoch = self.val_f1.compute().item() * 100
        val_auc_epoch = self.val_auc.compute().item() * 100
        
        # 获取四个分支的独立准确率
        tabular_val_acc_epoch = self.tabular_val_acc.compute() * 100
        tongue_val_acc_epoch = self.tongue_val_acc.compute() * 100
        face_val_acc_epoch = self.face_val_acc.compute() * 100
        fusion_val_acc_epoch = self.fusion_val_acc.compute() * 100
        tabular_train_acc_epoch = self.tabular_train_acc.compute() * 100
        tongue_train_acc_epoch = self.tongue_train_acc.compute() * 100
        face_train_acc_epoch = self.face_train_acc.compute() * 100
        fusion_train_acc_epoch = self.fusion_train_acc.compute() * 100
        tabular_auc_epoch = self.tabular_val_auc.compute() * 100
        tongue_auc_epoch = self.tongue_val_auc.compute() * 100
        face_auc_epoch = self.face_val_auc.compute() * 100
        fusion_auc_epoch = self.fusion_val_auc.compute() * 100

        # 计算XGBoost单独的epoch级别指标
        xgb_val_acc = 0.0
        xgb_val_auc = 0.0
        if self.xgb_model is not None and self.xgb_val_count > 0:
            xgb_val_acc = (self.xgb_val_acc_sum / self.xgb_val_count) * 100
            xgb_val_auc = (self.xgb_val_auc_sum / self.xgb_val_count) * 100

        print('\n')
        print('********************************************************************************')
        print(f"Epoch {self.current_epoch}:")
        print(f"MoePathia epoch {self.current_epoch} '\n'整体： Train Acc={train_acc_epoch:.2f} Val Acc={val_acc_epoch:.2f} Sen={val_sensitivity_epoch:.2f} Spec={val_specificity_epoch:.2f} F1={val_f1_epoch:.2f} AUC={val_auc_epoch:.2f}")
        print('\n')
        #打印四个分支的独立准确率
        print(f"Tongue分支 :Train Acc={tongue_train_acc_epoch:.2f} Val Acc={tongue_val_acc_epoch:.2f} AUC={tongue_auc_epoch:.2f}" )
        print('\n')
        print(f"Face分支 :Train Acc={face_train_acc_epoch:.2f} Val Acc={face_val_acc_epoch:.2f} AUC={face_auc_epoch:.2f}" )
        print('\n')
        print(f"Tabular分支 :Train Acc={tabular_train_acc_epoch:.2f} Val Acc={tabular_val_acc_epoch:.2f} AUC={tabular_auc_epoch:.2f}" )
        print('\n')
        print(f"Fusion分支 :Train Acc={fusion_train_acc_epoch:.2f} Val Acc={fusion_val_acc_epoch:.2f} AUC={fusion_auc_epoch:.2f}" )
        print('\n')
        # 打印XGBoost单独的性能
        if self.xgb_model is not None:
            print(f"XGBoost单独性能 - Val Acc={xgb_val_acc:.2f} Val AUC={xgb_val_auc:.2f}")
        
        print(val_conf_mat)
        
        print('********************************************************************************')
        # 更新最佳结果
        if val_acc_epoch > self.best_acc and val_auc_epoch > self.best_auc:
            self.best_acc = val_acc_epoch
            self.best_auc = val_auc_epoch
            self.best_epoch = self.current_epoch
            self.best_info = f'Best epoch:{self.best_epoch}  Train Acc={train_acc_epoch:.2f}; Val Acc={val_acc_epoch:.2f} Sen={val_sensitivity_epoch:.2f} Spec={val_specificity_epoch:.2f} F1={val_f1_epoch:.2f} AUC={val_auc_epoch:.2f}'
            self.best_info += f' | Branch: Tab ACC={tabular_val_acc_epoch:.2f}% , AUC={tabular_auc_epoch:.2f}% ;Tongue ACC={tongue_val_acc_epoch:.2f}%,  AUC={tongue_auc_epoch:.2f}% ;Face ACC={face_val_acc_epoch:.2f}%, AUC={face_auc_epoch:.2f}%'
            if self.xgb_model is not None:
                self.best_info += f' | XGB Acc={xgb_val_acc:.2f} AUC={xgb_val_auc:.2f}'

       # 仅当满足条件时保存 ckpt 格式
        if val_acc_epoch > 89.9 and val_auc_epoch > 95.2:
            save_dir = "best_xgbmm_ckpt"
            os.makedirs(save_dir, exist_ok=True)
            # 获取当前时间字符串
            now = datetime.now().strftime("%Y%m%d_%H%M%S")

            # 添加时间戳到文件名
            save_path = os.path.join(
                save_dir,
                f"{now}_epoch{self.current_epoch}_acc{val_acc_epoch:.2f}_auc{val_auc_epoch:.2f}.pth"
            )
            self.trainer.save_checkpoint(save_path)
            print(f"📦 已保存满足条件的ckpt模型到: {save_path}")

        print(self.best_info)

        print('********************************************************************************')
        print('')

        # 重置指标
        self.val_conf_mat.reset()
        self.train_acc.reset()
        self.val_acc.reset()
        self.val_sensitivity.reset()
        self.val_specificity.reset()
        self.val_f1.reset()
        
        # 重置四个分支的指标
        self.tabular_train_acc.reset()
        self.tongue_train_acc.reset()
        self.face_train_acc.reset()
        self.fusion_train_acc.reset()

        self.tabular_val_acc.reset()
        self.tongue_val_acc.reset()
        self.face_val_acc.reset()
        self.fusion_val_acc.reset()
        
        # 重置XGBoost累积指标
        self.xgb_val_acc_sum = 0.0
        self.xgb_val_auc_sum = 0.0
        self.xgb_val_count = 0

    def configure_optimizers(self):
        """按模块+参数类型进行优化器分组"""
        base_lr = self.learning_rate
        grouped_params = defaultdict(lambda: defaultdict(list))
        grouped_param_names = defaultdict(lambda: defaultdict(list))  

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if 'fusion' in name:
                module = 'fusion'
            elif 'tongue' in name:
                module = 'tongue'
            elif 'face' in name:
                module = 'face'
            elif 'tabular' in name or 'x_layer' in name or 'xgb_layer' in name:
                module = 'tabular'
            elif 'ensemble' in name:
                module = 'ensemble'
            else:
                module = 'other'

            if 'scale' in name:
                ptype = 'scale'
            elif 'weight' in name:
                ptype = 'weight'
            elif 'bias' in name:
                ptype = 'bias'
            else:
                ptype = 'other'

            grouped_params[module][ptype].append(param)
            grouped_param_names[module][ptype].append(name)  

        # 构建参数组
        param_groups = []
        # 首先定义各模块的基础学习率
        module_base_lr = {
            'tongue': base_lr * 1.0,    
            'face': base_lr * 1.0,     
            'fusion': base_lr * 0.1,    
            'tabular': base_lr * 100,   
            'ensemble': base_lr * 1.0,  
            'other': base_lr * 1.0      
        }

        for module, type_dict in grouped_params.items():
            print(f"\n=== {module.upper()}模块参数 ===")
            module_lr = module_base_lr.get(module, base_lr)
            for ptype, params in type_dict.items():
                if ptype == 'scale':
                    lr = module_lr
                elif ptype == 'bias':
                    lr = module_lr
                elif ptype == 'weight':
                    lr =  module_lr 
                else:
                    lr = module_lr

                param_groups.append({
                    'params': params,
                    'lr': lr,
                    'name': f'{module}_{ptype}'
                })

                # 打印详细信息
                print(f"  {ptype}类型:")
                print(f"    module_lr= {module_lr:.1e}")
                print(f"    lr={lr:.1e}")
                print(f"    参数数量: {len(params)}")
                for name in sorted(grouped_param_names[module][ptype]):
                    print(f"    - {name}")

        #优化器
        optimizer = optim.Adam(param_groups)
        #调度器
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)

        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler,"interval": "epoch"}}
    
    def test_step(self, batch, batch_idx):
        """测试步骤 - 与验证步骤相同"""
        return self.validation_step(batch, batch_idx)
    
    def on_test_epoch_end(self):
        """测试轮次结束时的回调"""
        return self.on_validation_epoch_end()

# 便捷函数
def create_xgb_multimodal_realmlp_model(input_dim=None, 
                                       learning_rate=0.001,
                                       hidden_layers=[64, 32],
                                       xgb_feature_type='leaf',
                                       xgb_model_path=None,
                                       xgb_params=None,
                                       clip_model_name="ViT-B/32",
                                       train_loader=None,
                                       val_loader=None):
    """创建多模态XGBoost混合RealMLP模型的便捷函数（二分类）"""
    model = MoePathia(
        num_classes=2,  # 强制使用二分类
        input_dim=input_dim,
        learning_rate=learning_rate,
        hidden_layers=hidden_layers,
        xgb_feature_type=xgb_feature_type,
        xgb_model_path=xgb_model_path,
        xgb_params=xgb_params,
        clip_model_name=clip_model_name
    )
    
    # 如果提供了训练数据，自动预训练XGBoost
    if train_loader is not None:
        model.prepare_model(train_loader, val_loader)
    
    return model 