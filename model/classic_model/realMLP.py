import torch
import torch.nn as nn
import pytorch_lightning as pl
import torch.optim as optim
import torchmetrics
from torchmetrics import ConfusionMatrix, Accuracy
import numpy as np
import sys
import os
import lightgbm as lgb
import pickle
from sklearn.model_selection import train_test_split

# 添加项目根目录到系统路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

# 直接导入RealMLP组件
try:
    from model.git.realmlp_td_s_standalone.mlp import ScalingLayer, NTPLinear, Mish
except ImportError:
    # 如果导入失败，定义本地版本的组件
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
            
            # 修复权重初始化
            if zero_init:
                # 对于最后一层，使用很小的随机初始化而不是完全零初始化
                self.weight = nn.Parameter(0.01 * torch.randn(in_features, out_features))
                self.bias = nn.Parameter(torch.zeros(1, out_features))
            else:
                # 使用Xavier初始化
                self.weight = nn.Parameter(torch.randn(in_features, out_features))
                nn.init.xavier_uniform_(self.weight)
                self.bias = nn.Parameter(torch.zeros(1, out_features))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # 确保权重初始化不会导致梯度消失
            scale = 1.0 / np.sqrt(self.in_features)
            return scale * (x @ self.weight) + self.bias

    class Mish(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.mul(torch.tanh(torch.nn.functional.softplus(x)))


class NODELayer(nn.Module):
    def __init__(self, input_dim, tree_depth=4):
        super().__init__()
        self.tree_depth = tree_depth
        self.n_leaves = 2**tree_depth
        self.split_weights = nn.Linear(input_dim, self.n_leaves - 1)
        self.leaf_values = nn.Parameter(torch.randn(self.n_leaves) * 0.1)
        
    def forward(self, x):
        batch_size = x.shape[0]
        decisions = torch.sigmoid(self.split_weights(x))  # (batch_size, n_splits)
        
        # 实现正确的二进制决策树路径计算
        leaf_probs = torch.ones(batch_size, self.n_leaves, device=x.device)
        
        # 对于每个叶子节点，计算其路径概率
        for leaf_idx in range(self.n_leaves):
            # 将叶子索引转换为二进制路径
            path = []
            temp_idx = leaf_idx
            for depth in range(self.tree_depth):
                path.append(temp_idx % 2)
                temp_idx //= 2
            path = path[::-1]  # 反转以获得从根到叶的路径
            
            # 计算沿此路径的概率
            for depth, direction in enumerate(path):
                if depth < len(path) and depth < decisions.shape[1]:
                    if direction == 1:
                        leaf_probs[:, leaf_idx] *= decisions[:, depth]
                    else:
                        leaf_probs[:, leaf_idx] *= (1 - decisions[:, depth])
        
        # 归一化叶子概率
        leaf_probs = leaf_probs / (leaf_probs.sum(dim=1, keepdim=True) + 1e-8)
        
        # 使用叶子概率和叶子值计算最终输出
        outputs = torch.matmul(leaf_probs, self.leaf_values)  # (batch_size,)
        return outputs

class GatedFeatureInteraction(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        # 门控权重生成器
        self.gate = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Sigmoid()  # 输出0-1的权重
        )
        # 特征变换层
        self.feature_net = nn.Linear(input_dim, hidden_dim)
        
    def forward(self, x):
        gates = self.gate(x)  # (batch_size, hidden_dim)
        features = self.feature_net(x)  # (batch_size, hidden_dim)
        return torch.sum(gates * features, dim=1, keepdim=True)  # 加权求和


class RobustAUROC(torchmetrics.AUROC):
    def reset(self):
        try:
            super().reset()
        except IndexError:
            # 处理新版本（>=0.11）的状态
            if hasattr(self, '_states') and isinstance(self._states, list):
                self._states = []
            # 处理旧版本的状态
            if hasattr(self, 'preds'):
                self.preds = []
            if hasattr(self, 'targets'):
                self.targets = []
            self._update_called = False



class RealMLPModel(pl.LightningModule):
    def __init__(self,
                 num_classes=2,
                 input_dim=None,  # 如果为None，将使用占位符参数
                 learning_rate=0.04,
                 hidden_layers=[64, 32, 32],  # 可配置的隐藏层结构
                 device_name='cuda'):
        """
        RealMLP模型的PyTorch Lightning实现
        
        Args:
            num_classes: 分类类别数
            input_dim: 输入特征维度（如果为None，将使用占位符直到确定实际维度）
            learning_rate: 学习率
            hidden_layers: 隐藏层结构列表
            device_name: 设备名称
        """
        super().__init__()
        self.save_hyperparameters()
        
        self.num_classes = num_classes
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.is_classification = True
        self.device_name = device_name
        self.model_initialized = False
        
        
        self._initialize_model(input_dim)
        
        # 初始化指标
        self.train_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.val_conf_mat = ConfusionMatrix(task="multiclass", num_classes=num_classes)
        self.val_sensitivity = torchmetrics.Recall(task='multiclass', average='macro', num_classes=num_classes)
        self.val_specificity = torchmetrics.Specificity(task='multiclass', average='macro', num_classes=num_classes)
        self.val_f1 = torchmetrics.F1Score(task='multiclass', average='macro', num_classes=num_classes)
        self.val_auc = RobustAUROC(task='multiclass', num_classes=num_classes, average='macro', validate_args=True)

        self.best_acc = 0
        self.best_epoch = 0
        self.best_info = ''

        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    def _initialize_model(self, input_dim):
        """初始化模型结构"""
        if self.model_initialized:
            return
            
        self.input_dim = input_dim
        
        # 构建RealMLP网络结构
        act = nn.SELU  # 分类任务使用SELU激活函数
        
        # 动态构建网络层
        layers = []
        layers.append(ScalingLayer(input_dim))
        
        prev_dim = input_dim
        for hidden_dim in self.hidden_layers:
            layers.append(NTPLinear(prev_dim, hidden_dim))
            layers.append(act())
            prev_dim = hidden_dim
        
        # 添加输出层 - 使用小幅初始化而不是零初始化
        layers.append(NTPLinear(prev_dim, self.num_classes, zero_init=False))
        
        self.model = nn.Sequential(*layers)
        
        # 将模型移动到正确的设备
        if hasattr(self, 'device') and self.device is not None:
            self.model = self.model.to(self.device)
        
        # 如果之前有占位符参数，删除它
        if hasattr(self, 'placeholder_param'):
            delattr(self, 'placeholder_param')
        
        self.model_initialized = True
        print(f"RealMLP模型已初始化，输入维度: {input_dim}, 隐藏层: {self.hidden_layers}, 输出维度: {self.num_classes}")

    def forward(self, img, struct):
        """前向传播"""
        # 只使用表格数据，忽略图像数据
        x = struct
        
        # 如果模型还未初始化，先初始化
        if not self.model_initialized:
            self._initialize_model(x.shape[1])
        
        # 确保输入维度匹配
        if x.shape[1] != self.input_dim:
            raise ValueError(f"输入维度不匹配: 期望 {self.input_dim}, 实际 {x.shape[1]}")
        
        # 确保输入数据在正确的设备上
        if x.device != self.device:
            x = x.to(self.device)
        
        return self.model(x)

    def configure_optimizers(self):
        """配置优化器"""
        
        # RealMLP特有的参数分组逻辑
        scale_params = []
        weight_params = []
        bias_params = []
        
        for name, param in self.model.named_parameters():
            if 'scale' in name:  # ScalingLayer的参数
                scale_params.append(param)
                print(f"Scale parameter: {name}, shape: {param.shape}")
            elif 'weight' in name:  # 权重参数
                weight_params.append(param)
                print(f"Weight parameter: {name}, shape: {param.shape}")
            elif 'bias' in name:  # 偏置参数
                bias_params.append(param)
                print(f"Bias parameter: {name}, shape: {param.shape}")
        
        # 创建参数组
        param_groups = []
        if scale_params:
            param_groups.append({'params': scale_params, 'lr': 6 * self.hparams.learning_rate})
        if weight_params:
            param_groups.append({'params': weight_params, 'lr': self.hparams.learning_rate})
        if bias_params:
            param_groups.append({'params': bias_params, 'lr': 0.1 * self.hparams.learning_rate})
        
        # 如果没有找到预期的参数，回退到统一学习率
        if not param_groups:
            print("Warning: 未找到预期的参数分组，使用统一学习率")
            optimizer = optim.Adam(self.model.parameters(), 
                                  lr=self.hparams.learning_rate,
                                  betas=(0.9, 0.95))
        else:
            optimizer = optim.Adam(param_groups, betas=(0.9, 0.95))
        
        # 使用余弦退火学习率调度器
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=50,  # 256个epoch一个周期
            eta_min=1e-6
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch"
            }
        }

    def training_step(self, batch, batch_idx):
        """训练步骤"""
        # 如果模型还未初始化，在第一个训练步骤中初始化
        
        images = batch['face'] 
        struct = batch['tabular']
        labels = batch['label']
        
        # 确保数据在正确的设备上
        struct = struct.to(self.device)
        labels = labels.to(self.device)
        
        # 调试信息：检查输入数据
        if batch_idx == 0:  # 只在第一个batch打印
            print(f"Input shape: {struct.shape}")
            print(f"Labels shape: {labels.shape}")
            print(f"Input data range: [{struct.min():.4f}, {struct.max():.4f}]")
            print(f"Labels: {labels[:10].tolist()}")  # 打印前10个标签
        
        outputs = self(images, struct)
        loss = self.criterion(outputs, labels)
        

        # 计算预测类别
        pre_class = torch.argmax(outputs, dim=1)
        self.train_acc(pre_class, labels)
        
        self.log("train_loss", loss, prog_bar=False)
        self.log("train_acc", self.train_acc, prog_bar=False)

        return loss

    def on_train_epoch_start(self):
        """训练轮次开始时的回调"""
        if self.model_initialized:
            optimizer = self.optimizers()
            if hasattr(optimizer, 'param_groups'):
                for i, param_group in enumerate(optimizer.param_groups):
                    lr = param_group['lr']
                    print(f"Epoch {self.current_epoch}: Optimizer group {i}, lr = {lr}")

    def validation_step(self, batch, batch_idx):
        """验证步骤"""
        images = batch['face'] 
        struct = batch['tabular']
        labels = batch['label']
        
        # 确保数据在正确的设备上
        struct = struct.to(self.device)
        labels = labels.to(self.device)
        
        outputs = self(images, struct)
        loss = self.criterion(outputs, labels)

        # 计算概率和预测类别
        probs = torch.softmax(outputs, dim=1)
        pre_class = torch.argmax(probs, dim=1)
        
        # 更新基本指标
        self.val_acc(pre_class, labels)
        self.val_conf_mat(pre_class, labels)
        self.val_sensitivity(pre_class, labels)
        self.val_specificity(pre_class, labels)
        self.val_f1(pre_class, labels)

        self.val_auc(outputs, labels)
        

        self.log("val_loss", loss, prog_bar=False)
        self.log("val_acc", self.val_acc, prog_bar=False)
        self.log("val_sensitivity", self.val_sensitivity, prog_bar=False)
        self.log("val_specificity", self.val_specificity, prog_bar=False)
        self.log("val_f1", self.val_f1, prog_bar=False)
        self.log("val_auc", self.val_auc, prog_bar=False)

        return {
            'val_loss': loss,
            'val_acc': self.val_acc,
            'val_sensitivity': self.val_sensitivity,
            'val_specificity': self.val_specificity,
            'val_f1': self.val_f1,
            'val_auc': self.val_auc
        }

    def on_validation_epoch_end(self):
        """验证轮次结束时的回调"""
        # 获取并打印混淆矩阵
        val_conf_mat = self.val_conf_mat.compute().cpu().numpy()
        
        # 获取当前epoch的指标
        train_acc_epoch = self.train_acc.compute() * 100
        val_acc_epoch = self.val_acc.compute() * 100
        val_sensitivity_epoch = self.val_sensitivity.compute().item() * 100
        val_specificity_epoch = self.val_specificity.compute().item() * 100
        val_f1_epoch = self.val_f1.compute().item() * 100
        val_auc_epoch = self.val_auc.compute().item() * 100
        

        print('\n')
        print('********************************************************************************')
        print(f"Epoch {self.current_epoch}:")
        print(f"RealMLP epoch {self.current_epoch} Train Acc={train_acc_epoch:.2f} Val Acc={val_acc_epoch:.2f} Sen={val_sensitivity_epoch:.2f} Spec={val_specificity_epoch:.2f} F1={val_f1_epoch:.2f} AUC={val_auc_epoch:.2f}")
        print(val_conf_mat)
        print('********************************************************************************')

        # 更新最佳结果
        if val_acc_epoch > self.best_acc:
            self.best_acc = val_acc_epoch
            self.best_epoch = self.current_epoch
            self.best_info = f'Best epoch:{self.best_epoch} Train Acc={train_acc_epoch:.2f}; Val Acc={val_acc_epoch:.2f} Sen={val_sensitivity_epoch:.2f} Spec={val_specificity_epoch:.2f} F1={val_f1_epoch:.2f} AUC={val_auc_epoch:.2f}'
        
        print(self.best_info)
        print('********************************************************************************')
        print('')

        # import pdb; pdb.set_trace()

        # 重置指标
        self.val_conf_mat.reset()
        self.train_acc.reset()
        self.val_acc.reset()
        self.val_sensitivity.reset()
        self.val_specificity.reset()
        self.val_f1.reset()
        # self.val_auc.reset()

    def predict(self, X):
        """预测方法，兼容sklearn接口"""
        self.eval()
        with torch.no_grad():
            if isinstance(X, np.ndarray):
                X = torch.tensor(X, dtype=torch.float32)
            X = X.to(self.device)
            
            # 使用空的图像输入
            dummy_img = None
            outputs = self(dummy_img, X)
            predicted_classes = torch.argmax(outputs, dim=1)
            return predicted_classes.cpu().numpy()

    def predict_proba(self, X):
        """预测概率方法，兼容sklearn接口"""
        self.eval()
        with torch.no_grad():
            if isinstance(X, np.ndarray):
                X = torch.tensor(X, dtype=torch.float32)
            X = X.to(self.device)
            
            # 使用空的图像输入
            dummy_img = None
            outputs = self(dummy_img, X)
            probabilities = torch.softmax(outputs, dim=1)
            return probabilities.cpu().numpy()


class RealMLPTabularModel(RealMLPModel):
    """专门用于表格数据的RealMLP模型"""
    
    def __init__(self, 
                 num_classes=2,
                 input_dim=None,
                 learning_rate=0.04,
                 device_name='cuda'):
        super().__init__(
            num_classes=num_classes,
            input_dim=input_dim,
            learning_rate=learning_rate,
            device_name=device_name
        )
    
    def forward(self, img, struct):
        """只处理表格数据的前向传播"""
        return super().forward(img, struct)


# 为了兼容性，提供一个简化的接口
def create_realmlp_model(num_classes=2, input_dim=None, learning_rate=0.04):
    """创建RealMLP模型的便捷函数"""
    return RealMLPTabularModel(
        num_classes=num_classes,
        input_dim=input_dim,
        learning_rate=learning_rate
    )


class XGBHybridRealMLPModel(RealMLPModel):
    """
    基于XGBoost特征提取的混合RealMLP模型
    架构：输入 -> 预训练XGBoost特征提取 -> RealMLP分类
    """
    
    def __init__(self,
                 num_classes=2,
                 input_dim=None,
                 learning_rate=0.04,
                 hidden_layers=[64, 32],
                 xgb_model_path=None,       # XGBoost模型保存路径
                 xgb_feature_type='leaf',   # 特征提取类型: 'leaf', 'pred', 'both'
                 xgb_params=None,          # XGBoost参数
                 device_name='cuda'):
        """
        初始化XGBoost混合RealMLP模型
        
        Args:
            num_classes: 分类类别数
            input_dim: 输入特征维度
            learning_rate: 学习率
            hidden_layers: RealMLP隐藏层结构
            xgb_model_path: XGBoost模型保存路径
            xgb_feature_type: 特征提取类型 ('leaf': 叶子节点, 'pred': 预测值, 'both': 两者)
            xgb_params: XGBoost训练参数
            device_name: 设备名称
        """
        self.xgb_model_path = xgb_model_path or "models/xgboost_feature_extractor.json"
        self.xgb_feature_type = xgb_feature_type
        self.xgb_model = None
        self.xgb_feature_dim = None  # 将根据XGBoost模型确定
        
        # 参考xgb_classification的默认XGBoost参数
        if xgb_params is None:
            self.xgb_params = {
                'objective': 'binary:logistic',
                'eval_metric': 'logloss',
                'max_depth': 2,
                'learning_rate': 0.1,
                'n_estimators': 100,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42,
                'verbosity': 1
            }
        else:
            self.xgb_params = xgb_params
        
        # 保存原始输入维度和其他参数
        self.original_input_dim = input_dim
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.hidden_layers = hidden_layers
        self.device_name = device_name
        
        # 用于收集验证数据
        self.validation_data_collected = False
        self.val_features = []
        self.val_labels = []
        
        # 用于跟踪XGBoost的指标
        self.xgb_val_acc_sum = 0.0
        self.xgb_val_auc_sum = 0.0
        self.xgb_val_count = 0
        
        # 用于自动训练XGBoost模型
        self.auto_train_data_collected = False
        self.auto_train_features = []
        self.auto_train_labels = []
        self.current_epoch_for_collection = 0  # 跟踪当前epoch用于数据收集
        
        # 设置XGBoost模型（加载或准备训练）
        self._setup_xgb_model()

        layers = []
        layers.append(ScalingLayer(input_dim))

        self.hidden_dim = 64
        
        # 现在初始化父类
        super().__init__(
            num_classes=num_classes,
            input_dim=self.hidden_dim+self.hidden_dim,  # 输入维度为XGBoost特征维度 + 原始输入维度
            learning_rate=learning_rate,
            hidden_layers=hidden_layers,
            device_name=device_name
        )

        self.x_layer = nn.Sequential(
            nn.Linear(input_dim, self.hidden_dim),  # 输入层
            nn.ReLU(),  # 使用SiLU激活函数
        )

        self.xgb_layer = nn.Sequential(
            nn.Linear(self.xgb_feature_dim, self.hidden_dim),  # 输入层
            nn.ReLU(),  # 使用SiLU激活函数
        )

    def prepare_model(self, train_loader, val_loader=None):
        """
        在模型初始化后使用训练数据预训练XGBoost模型
        
        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器（可选）
        
        Returns:
            self: 返回模型实例以支持链式调用
        """
        if self.xgb_model is not None:
            print("XGBoost模型已存在，跳过预训练")
            return self
        
        print("开始预训练XGBoost模型...")
        
        # 从数据加载器中提取所有数据
        train_features = []
        train_labels = []
        
        print("正在提取训练数据...")
        for batch_idx, batch in enumerate(train_loader):
            if isinstance(batch, dict):
                X_batch = batch['tabular'].cpu().numpy()
                y_batch = batch['label'].cpu().numpy()
            else:
                # 假设是 (X, y) 或 (img, X, y) 格式
                if len(batch) == 2:
                    X_batch, y_batch = batch
                else:
                    _, X_batch, y_batch = batch
                X_batch = X_batch.cpu().numpy()
                y_batch = y_batch.cpu().numpy()
            
            # 如果输入维度是47，只使用前46个特征（与xgb_classification.py保持一致）
            if X_batch.shape[1] == 47 and self.original_input_dim == 46:
                X_batch = X_batch[:, :-1]  # 只取前46个特征
                print(f"  调整特征维度从47到46，使用前46个特征")
            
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
            
            for batch_idx, batch in enumerate(val_loader):
                if isinstance(batch, dict):
                    X_batch = batch['tabular'].cpu().numpy()
                    y_batch = batch['label'].cpu().numpy()
                else:
                    if len(batch) == 2:
                        X_batch, y_batch = batch
                    else:
                        _, X_batch, y_batch = batch
                    X_batch = X_batch.cpu().numpy()
                    y_batch = y_batch.cpu().numpy()
                
                # 如果输入维度是47，只使用前46个特征（与xgb_classification.py保持一致）
                if X_batch.shape[1] == 47 and self.original_input_dim == 46:
                    X_batch = X_batch[:, :-1]  # 只取前46个特征
                
                val_features.append(X_batch)
                val_labels.append(y_batch)
            
            X_val = np.vstack(val_features)
            y_val = np.concatenate(val_labels)
            print(f"验证数据提取完成: {X_val.shape[0]} 个样本")
        
        # 训练XGBoost模型
        old_feature_dim = self.xgb_feature_dim
        self.train_xgboost_model(X_train, y_train, X_val, y_val)
        
        # 如果特征维度发生了变化，需要重新构建RealMLP部分
        if old_feature_dim != self.xgb_feature_dim:
            print(f"特征维度从 {old_feature_dim} 变为 {self.xgb_feature_dim}，重新构建RealMLP层...")
            self._rebuild_realmlp_layers()
        
        # 标记数据收集已完成，避免训练时重复收集
        self.auto_train_data_collected = True
        
        print("✅ XGBoost模型预训练完成！")
        return self

    def _setup_xgb_model(self):
        """设置XGBoost模型 - 加载已有模型或准备训练新模型"""
        import os
        
        # 确保模型目录存在
        os.makedirs(os.path.dirname(self.xgb_model_path), exist_ok=True)
        
        if os.path.exists(self.xgb_model_path):
            # 加载已有模型
            print(f"加载预训练XGBoost模型: {self.xgb_model_path}")
            import xgboost as xgb
            self.xgb_model = xgb.XGBClassifier()
            self.xgb_model.load_model(self.xgb_model_path)
            
            # 确定特征维度
            self._determine_feature_dim()
            
            # 在验证数据上评估XGBoost
            self._evaluate_xgb_on_validation_data()
        else:
            print("没有找到预训练XGBoost模型，将在首次前向传播时自动训练")
            # 先估算特征维度
            self._estimate_feature_dim()
    
    def _determine_feature_dim(self):
        """根据XGBoost模型确定特征维度"""
        if self.xgb_model is None:
            print("XGBoost模型为None，使用估算的特征维度")
            self._estimate_feature_dim()
            return
        
        try:
            # 尝试获取n_estimators
            if hasattr(self.xgb_model, 'n_estimators'):
                n_estimators = self.xgb_model.n_estimators
            elif hasattr(self.xgb_model, 'get_params'):
                params = self.xgb_model.get_params()
                n_estimators = params.get('n_estimators', None)
            else:
                # 如果无法获取，尝试从模型内部获取
                n_estimators = getattr(self.xgb_model, '_Booster', None)
                if n_estimators is not None:
                    n_estimators = n_estimators.num_boosted_rounds()
                else:
                    n_estimators = None
            
            if n_estimators is None:
                print("警告: 无法从XGBoost模型获取n_estimators，使用默认估算值")
                self._estimate_feature_dim()
                return
            
            print(f"从XGBoost模型获取的n_estimators: {n_estimators}")
            
            if self.xgb_feature_type == 'leaf':
                # 叶子节点索引特征：每棵树一个叶子节点索引
                self.xgb_feature_dim = n_estimators
            elif self.xgb_feature_type == 'pred':
                # 预测值特征：每棵树一个预测值 + 最终预测值
                self.xgb_feature_dim = n_estimators + 1
            elif self.xgb_feature_type == 'both':
                # 叶子节点 + 预测值
                self.xgb_feature_dim = 2 * n_estimators + 1
            else:
                raise ValueError(f"不支持的特征类型: {self.xgb_feature_type}")
            
            print(f"XGBoost特征维度: {self.xgb_feature_dim} (类型: {self.xgb_feature_type})")
            
        except Exception as e:
            print(f"确定XGBoost特征维度时出错: {e}")
            print("回退到估算的特征维度")
            self._estimate_feature_dim()
    
    def _estimate_feature_dim(self):
        """估算特征维度（当没有预训练模型时）"""
        estimated_n_estimators = self.xgb_params.get('n_estimators', 250)
        
        if self.xgb_feature_type == 'leaf':
            self.xgb_feature_dim = estimated_n_estimators
        elif self.xgb_feature_type == 'pred':
            self.xgb_feature_dim = estimated_n_estimators + 1
        elif self.xgb_feature_type == 'both':
            self.xgb_feature_dim = 2 * estimated_n_estimators + 1
        else:
            raise ValueError(f"不支持的特征类型: {self.xgb_feature_type}")
        
        print(f"估算XGBoost特征维度: {self.xgb_feature_dim} (类型: {self.xgb_feature_type})")
    
    def train_xgboost_model(self, X_train, y_train, X_val=None, y_val=None):
        """训练XGBoost模型"""
        import xgboost as xgb
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
        from sklearn.metrics import roc_auc_score, f1_score, recall_score, precision_score
        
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
        
        # 如果收集了验证数据，在验证数据上评估
        if hasattr(self, 'val_features') and len(self.val_features) > 0:
            self._evaluate_xgb_on_validation_data()
        
        # 保存模型
        self.xgb_model.save_model(self.xgb_model_path)
        print(f"XGBoost模型已保存到: {self.xgb_model_path}")
        
        print("XGBoost模型训练完成")
        return self.xgb_model
    
    def _evaluate_xgb_model(self, X_train, y_train, X_val=None, y_val=None):
        """评估XGBoost模型性能，参考xgb_classification的输出格式"""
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
        train_confusion_matrix = confusion_matrix(y_train, y_train_pred)
        
        print(f"训练集结果:")
        print(f"  准确率 (Accuracy): {train_accuracy:.2f}%")
        print(f"  F1分数 (F1-Score): {train_f1:.2f}%")
        print(f"  AUC: {train_auc:.2f}%")
        print(f"  混淆矩阵:")
        print(f"    {train_confusion_matrix}")
        
        # 验证集评估（如果提供）
        if X_val is not None and y_val is not None:
            y_val_pred = self.xgb_model.predict(X_val)
            y_val_proba = self.xgb_model.predict_proba(X_val)[:, 1]
            
            val_accuracy = accuracy_score(y_val, y_val_pred) * 100
            val_precision = precision_score(y_val, y_val_pred, average='macro') * 100
            val_recall = recall_score(y_val, y_val_pred, average='macro') * 100
            val_f1 = f1_score(y_val, y_val_pred, average='macro') * 100
            val_auc = roc_auc_score(y_val, y_val_proba) * 100
            val_confusion_matrix = confusion_matrix(y_val, y_val_pred)
            val_classification_report = classification_report(y_val, y_val_pred)
            
            print(f"\n测试集结果:")
            print(f"  准确率 (Accuracy): {val_accuracy:.2f}%")
            print(f"  精确率 (Precision): {val_precision:.2f}%")
            print(f"  召回率 (Recall): {val_recall:.2f}%")
            print(f"  F1分数 (F1-Score): {val_f1:.2f}%")
            print(f"  AUC: {val_auc:.2f}%")
            print(f"  混淆矩阵:")
            print(f"    {val_confusion_matrix}")
            
            print(f"\n详细分类报告:")
            print(val_classification_report)
        
        print("="*80)
    
    def _evaluate_xgb_on_validation_data(self):
        """在收集的验证数据上评估XGBoost模型性能"""
        if not hasattr(self, 'val_features') or len(self.val_features) == 0 or self.xgb_model is None:
            return
        
        from sklearn.metrics import accuracy_score, roc_auc_score
        import numpy as np
        
        # 合并所有验证数据
        X_val = np.vstack(self.val_features)
        y_val = np.concatenate(self.val_labels)
        
        # 进行预测
        y_val_pred = self.xgb_model.predict(X_val)
        y_val_proba = self.xgb_model.predict_proba(X_val)[:, 1]
        
        # 计算指标
        val_acc = accuracy_score(y_val, y_val_pred)
        val_auc = roc_auc_score(y_val, y_val_proba)
        
        print("\n" + "="*60)
        print("XGBoost在验证数据上的性能")
        print("="*60)
        print(f"验证数据 - ACC: {val_acc:.4f}, AUC: {val_auc:.4f}")
        print(f"验证集样本数: {len(y_val)}")
        print("="*60)
    
    def validation_step(self, batch, batch_idx):
        """验证步骤 - 收集验证数据用于XGBoost评估"""
        images = batch['image'] if 'image' in batch else None
        struct = batch['tabular']
        labels = batch['label']
        
        # 确保数据在正确的设备上
        struct = struct.to(self.device)
        labels = labels.to(self.device)
        
        # 如果还没有收集验证数据，开始收集（使用原始特征）
        if not self.validation_data_collected:
            # 收集原始验证数据（用于XGBoost评估）
            struct_np = struct.cpu().numpy()
            labels_np = labels.cpu().numpy()
            
            # 如果输入维度是47且期望是46，只使用前46个特征
            if struct_np.shape[1] == 47 and self.original_input_dim == 46:
                struct_np = struct_np[:, :-1]  # 只取前46个特征
            
            self.val_features.append(struct_np)
            self.val_labels.append(labels_np)
        
        # 如果XGBoost模型存在，单独评估其性能（使用原始特征）
        if self.xgb_model is not None:
            # 确保数据在CPU上用于XGBoost预测
            struct_np = struct.cpu().numpy()
            labels_np = labels.cpu().numpy()
            
            # 如果输入维度是47且期望是46，只使用前46个特征
            if struct_np.shape[1] == 47 and self.original_input_dim == 46:
                struct_np = struct_np[:, :-1]  # 只取前46个特征
            
            # 使用XGBoost进行预测
            xgb_probs = self.xgb_model.predict_proba(struct_np)[:, 1]
            xgb_preds = self.xgb_model.predict(struct_np)
            
            # 计算XGBoost的准确率
            xgb_correct = (xgb_preds == labels_np).sum()
            xgb_total = len(labels_np)
            xgb_acc = xgb_correct / xgb_total
            
            # 累积指标
            self.xgb_val_acc_sum += xgb_acc * xgb_total
            self.xgb_val_count += xgb_total
            
            # 记录XGBoost的指标
            self.log("xgb_val_acc", xgb_acc, prog_bar=False, sync_dist=True)
            
            # 如果是二分类，计算AUC
            if self.num_classes == 2:
                from sklearn.metrics import roc_auc_score
                try:
                    xgb_auc = roc_auc_score(labels_np, xgb_probs)
                    self.xgb_val_auc_sum += xgb_auc * xgb_total
                    self.log("xgb_val_auc", xgb_auc, prog_bar=False, sync_dist=True)
                except ValueError:
                    # 如果标签只有一个类别，跳过AUC计算
                    pass
        
        # 进行混合模型的验证（使用XGBoost提取的特征）
        outputs = self(images, struct)
        loss = self.criterion(outputs, labels)

        # 计算概率和预测类别
        probs = torch.softmax(outputs, dim=1)
        pre_class = torch.argmax(probs, dim=1)
        
        # 更新基本指标
        self.val_acc(pre_class, labels)
        self.val_conf_mat(pre_class, labels)
        self.val_sensitivity(pre_class, labels)
        self.val_specificity(pre_class, labels)
        self.val_f1(pre_class, labels)
        self.val_auc(outputs, labels)

        self.log("val_loss", loss, prog_bar=False)
        self.log("val_acc", self.val_acc, prog_bar=False)
        self.log("val_sensitivity", self.val_sensitivity, prog_bar=False)
        self.log("val_specificity", self.val_specificity, prog_bar=False)
        self.log("val_f1", self.val_f1, prog_bar=False)
        #self.log("val_auc", self.val_auc, prog_bar=False)

        return {
            'val_loss': loss,
            'val_acc': self.val_acc,
            'val_sensitivity': self.val_sensitivity,
            'val_specificity': self.val_specificity,
            'val_f1': self.val_f1,
            'val_auc': self.val_auc
        }
    
    def on_validation_epoch_end(self):
        """验证轮次结束时的回调"""
        # 如果是第一次验证完成，标记验证数据收集完成并评估XGBoost
        if not self.validation_data_collected and len(self.val_features) > 0:
            self.validation_data_collected = True
            print(f"\n收集了 {len(self.val_features)} 个验证批次的数据")
            
            # 如果XGBoost模型已经存在，立即评估
            if self.xgb_model is not None:
                self._evaluate_xgb_on_validation_data()
        
        # 获取并打印混淆矩阵
        val_conf_mat = self.val_conf_mat.compute().cpu().numpy()
        
        # 获取当前epoch的指标
        train_acc_epoch = self.train_acc.compute() * 100
        val_acc_epoch = self.val_acc.compute() * 100
        val_sensitivity_epoch = self.val_sensitivity.compute().item() * 100
        val_specificity_epoch = self.val_specificity.compute().item() * 100
        val_f1_epoch = self.val_f1.compute().item() * 100
        val_auc_epoch = self.val_auc.compute().item() * 100

        # 计算XGBoost单独的epoch级别指标
        xgb_val_acc = 0.0
        xgb_val_auc = 0.0
        if self.xgb_model is not None and self.xgb_val_count > 0:
            xgb_val_acc = (self.xgb_val_acc_sum / self.xgb_val_count) * 100
            xgb_val_auc = (self.xgb_val_auc_sum / self.xgb_val_count) * 100

        print('\n')
        print('********************************************************************************')
        print(f"Epoch {self.current_epoch}:")
        print(f"XGBHybridRealMLP epoch {self.current_epoch} Train Acc={train_acc_epoch:.2f} Val Acc={val_acc_epoch:.2f} Sen={val_sensitivity_epoch:.2f} Spec={val_specificity_epoch:.2f} F1={val_f1_epoch:.2f} AUC={val_auc_epoch:.2f}")
        
        # 打印XGBoost单独的性能
        if self.xgb_model is not None:
            print(f"XGBoost单独性能 - Val Acc={xgb_val_acc:.2f} Val AUC={xgb_val_auc:.2f}")
        
        print(val_conf_mat)
        print('********************************************************************************')

        # 更新最佳结果
        if val_acc_epoch > self.best_acc:
            self.best_acc = val_acc_epoch
            self.best_epoch = self.current_epoch
            self.best_info = f'Best epoch:{self.best_epoch} Train Acc={train_acc_epoch:.2f}; Val Acc={val_acc_epoch:.2f} Sen={val_sensitivity_epoch:.2f} Spec={val_specificity_epoch:.2f} F1={val_f1_epoch:.2f} AUC={val_auc_epoch:.2f}'
            if self.xgb_model is not None:
                self.best_info += f' | XGB Acc={xgb_val_acc:.2f} AUC={xgb_val_auc:.2f}'
        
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
        
        # 重置XGBoost累积指标
        self.xgb_val_acc_sum = 0.0
        self.xgb_val_auc_sum = 0.0
        self.xgb_val_count = 0
    
    def _rebuild_realmlp_layers(self):
        """重新构建RealMLP层以适应新的特征维度"""
        # 更新输入维度
        self.input_dim = self.xgb_feature_dim
        
        # 重新构建模型层
        layers = []
        layers.append(ScalingLayer(self.xgb_feature_dim))
        
        prev_dim = self.xgb_feature_dim
        
        # 中间层：NTPLinear + 激活函数
        for i, hidden_dim in enumerate(self.hidden_layers):
            layers.append(NTPLinear(prev_dim, hidden_dim))
            layers.append(nn.SELU())
            prev_dim = hidden_dim
        
        # 输出层
        layers.append(NTPLinear(prev_dim, self.num_classes, zero_init=False))
        
        # 替换模型
        self.model = nn.Sequential(*layers)
        
        # 确保在正确的设备上
        if hasattr(self, 'device') and self.device is not None:
            self.model = self.model.to(self.device)
        
        print(f"RealMLP层重建完成，新的输入维度: {self.xgb_feature_dim}")

    def _auto_train_xgb_if_needed(self):
        """如果需要的话自动训练XGBoost模型"""
        if self.xgb_model is None and len(self.auto_train_features) > 0:
            print("XGBoost模型未初始化，开始自动训练...")
            
            # 合并收集的数据
            X_train = np.vstack(self.auto_train_features)
            y_train = np.concatenate(self.auto_train_labels)
            
            print(f"使用收集的数据训练XGBoost: {X_train.shape[0]} 个样本, {X_train.shape[1]} 个特征")
            
            # 划分一部分数据作为验证集
            from sklearn.model_selection import train_test_split
            X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
            )
            
            # 训练XGBoost模型
            old_feature_dim = self.xgb_feature_dim
            self.train_xgboost_model(X_train_split, y_train_split, X_val_split, y_val_split)
            
            # 如果特征维度发生了变化，需要重新构建RealMLP部分
            if old_feature_dim != self.xgb_feature_dim:
                print(f"特征维度从 {old_feature_dim} 变为 {self.xgb_feature_dim}，重新构建RealMLP层...")
                self._rebuild_realmlp_layers()
                # 标记模型需要重新初始化
                self.model_initialized = True
            
            # 清除收集的数据以节省内存
            self.auto_train_features = []
            self.auto_train_labels = []
            print("XGBoost模型自动训练完成！")

    def extract_xgb_features(self, X):
        """使用XGBoost模型提取特征"""
        if self.xgb_model is None:
            # 只有在数据收集完成后才尝试自动训练
            if self.auto_train_data_collected:
                self._auto_train_xgb_if_needed()
            
            # 如果仍然没有模型，说明还没有收集足够的数据或训练失败
            if self.xgb_model is None:
                # 返回占位符特征，使用估算的XGBoost特征维度
                print("Warning: XGBoost模型未初始化，使用占位符特征")
                X_np = X.cpu().numpy() if isinstance(X, torch.Tensor) else X
                
                # 创建占位符特征，维度匹配XGBoost特征维度
                batch_size = X_np.shape[0]
                placeholder_features = np.zeros((batch_size, self.xgb_feature_dim), dtype=np.float32)
                
                # 使用原始特征的统计信息来填充占位符（避免全零）
                if X_np.shape[1] <= self.xgb_feature_dim:
                    # 如果原始特征维度较小，复制填充
                    repeat_times = self.xgb_feature_dim // X_np.shape[1]
                    remainder = self.xgb_feature_dim % X_np.shape[1]
                    
                    for i in range(repeat_times):
                        start_idx = i * X_np.shape[1]
                        end_idx = (i + 1) * X_np.shape[1]
                        placeholder_features[:, start_idx:end_idx] = X_np
                    
                    if remainder > 0:
                        start_idx = repeat_times * X_np.shape[1]
                        placeholder_features[:, start_idx:start_idx+remainder] = X_np[:, :remainder]
                else:
                    # 如果原始特征维度较大，截取
                    placeholder_features = X_np[:, :self.xgb_feature_dim]
                
                return torch.FloatTensor(placeholder_features)
        
        X_np = X.cpu().numpy() if isinstance(X, torch.Tensor) else X
        
        features = []
        
        if self.xgb_feature_type in ['leaf', 'both']:
            # 提取叶子节点索引
            leaf_indices = self.xgb_model.apply(X_np)  # shape: (n_samples, n_estimators)
            features.append(leaf_indices.astype(np.float32))
        
        if self.xgb_feature_type in ['pred', 'both']:
            # 提取每棵树的预测值 - XGBoost没有直接的方法，我们使用其他方式
            # 获取预测概率
            pred_proba = self.xgb_model.predict_proba(X_np)[:, 1].reshape(-1, 1)  # 二分类概率
            pred_class = self.xgb_model.predict(X_np).reshape(-1, 1)  # 预测类别
            
            # 可以添加更多预测相关特征
            features.extend([pred_proba.astype(np.float32), pred_class.astype(np.float32)])
        
        # 合并所有特征
        combined_features = np.concatenate(features, axis=1)
        
        return torch.FloatTensor(combined_features)

    def forward(self, img, struct):
        """前向传播：先XGBoost特征提取，再RealMLP分类"""
        # 只使用表格数据，忽略图像数据
        x = struct
        
        # 如果输入维度是47且期望是46，只使用前46个特征（与xgb_classification.py保持一致）
        if x.shape[1] == 47 and self.original_input_dim == 46:
            x = x[:, :-1]  # 只取前46个特征
        
        # 检查输入维度是否匹配期望的原始输入维度
        if x.shape[1] != self.original_input_dim:
            raise ValueError(f"输入维度不匹配: 期望 {self.original_input_dim}, 实际 {x.shape[1]}")
        
        # 使用XGBoost模型提取特征
        xgb_features = self.extract_xgb_features(x)

        # import pdb; pdb.set_trace()
        
        # 确保特征在正确的设备上
        if xgb_features.device != self.device:
            xgb_features = xgb_features.to(self.device)

        x = self.x_layer(x)  # 使用NTPLinear层处理XGBoost特征
        xgb_features = self.xgb_layer(xgb_features)  # 使用NTPLinear层处理XGBoost特征

        x_combine = torch.cat((x, xgb_features), dim=1)  # 合并RealMLP和XGBoost特征
        
        # 使用RealMLP进行分类
        return super().forward(img, x_combine)

    def training_step(self, batch, batch_idx):
        """训练步骤"""
        # 处理字典格式的批次数据
        if isinstance(batch, dict):
            # 字典格式：{'tabular': tensor, 'label': int, 'image_name': str}
            struct = batch['tabular']
            labels = batch['label']
            img = None  # 对于表格数据，图像为None
        else:
            # 元组格式：(img, struct, labels)
            img, struct, labels = batch
        
        # 如果XGBoost模型不存在，提示用户使用prepare_xgb_model方法
        if self.xgb_model is None and not self.auto_train_data_collected:
            if batch_idx == 0:  # 只在第一个批次提示一次
                print("⚠️  警告: XGBoost模型未初始化。建议在训练前调用 model.prepare_xgb_model(train_loader, val_loader)")
                print("    当前将使用占位符特征进行训练，性能可能不佳")
        
        # 正常的前向传播和损失计算
        outputs = self(img, struct)
        loss = self.criterion(outputs, labels)

        self.train_acc(outputs, labels)
        self.log("train_loss", loss)
        self.log("train_acc", self.train_acc)

        return loss

    def on_train_epoch_end(self):
        """训练epoch结束时的回调"""
        # 移除自动训练逻辑，现在用户需要显式调用prepare_xgb_model
        pass

    def configure_optimizers(self):
        """为XGBoost混合模型配置优化器"""
        # 对不同类型的层使用不同的学习率
        xgb_params = []
        realmlp_params = []
        scale_params = []
        weight_params = []
        bias_params = []
        
        for name, param in self.model.named_parameters():
            if 'xgb_feature_extractor' in name or 'trees' in name or 'tree_outputs' in name or 'feature_aggregator' in name or 'tree_weights' in name:
                xgb_params.append(param)
                print(f"XGB parameter: {name}, shape: {param.shape}")
            elif 'scale' in name:  # ScalingLayer的参数
                scale_params.append(param)
                print(f"Scale parameter: {name}, shape: {param.shape}")
            elif 'weight' in name: # NTPLinear参数
                weight_params.append(param)
                print(f"Weight parameter: {name}, shape: {param.shape}")
            elif 'bias' in name:
                bias_params.append(param)
                print(f"Bias parameter: {name}, shape: {param.shape}")
            else:
                realmlp_params.append(param)
                print(f"Other parameter: {name}, shape: {param.shape}")
        
        # 创建参数组，为不同类型的层设置不同的学习率
        param_groups = []
        base_lr = self.hparams.learning_rate
        
        if xgb_params:
            param_groups.append({'params': xgb_params, 'lr': base_lr * 1.5})  # XGBoost层使用稍高学习率
        if scale_params:
            param_groups.append({'params': scale_params, 'lr': 6 * base_lr})
        if weight_params:
            param_groups.append({'params': weight_params, 'lr': base_lr})
        if bias_params:
            param_groups.append({'params': bias_params, 'lr': 0.1 * base_lr})
        if realmlp_params:
            param_groups.append({'params': realmlp_params, 'lr': base_lr})
        
        # 如果没有找到预期的参数分组，回退到统一学习率
        if not param_groups:
            print("Warning: 未找到预期的参数分组，使用统一学习率")
            optimizer = optim.Adam(self.model.parameters(), 
                                  lr=base_lr,
                                  betas=(0.9, 0.95))
        else:
            optimizer = optim.Adam(param_groups, betas=(0.9, 0.95))
        
        # 使用余弦退火学习率调度器
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=30,
            eta_min=1e-6
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch"
            }
        }


# 便捷函数
def create_xgb_hybrid_realmlp_model(num_classes=2, 
                                   input_dim=None, 
                                   learning_rate=0.04,
                                   hidden_layers=[64, 32],
                                   xgb_model_path=None,
                                   xgb_feature_type='leaf',
                                   xgb_params=None,
                                   train_loader=None,
                                   val_loader=None):
    """
    创建XGBoost混合RealMLP模型的便捷函数
    
    Args:
        num_classes: 分类类别数
        input_dim: 输入特征维度
        learning_rate: 学习率
        hidden_layers: RealMLP隐藏层结构
        xgb_model_path: XGBoost模型保存路径
        xgb_feature_type: 特征提取类型
        xgb_params: XGBoost参数
        train_loader: 训练数据加载器（如果提供，将自动预训练XGBoost）
        val_loader: 验证数据加载器（可选）
    
    Returns:
        已初始化的模型实例
    """
    model = XGBHybridRealMLPModel(
        num_classes=num_classes,
        input_dim=input_dim,
        learning_rate=learning_rate,
        hidden_layers=hidden_layers,
        xgb_model_path=xgb_model_path,
        xgb_feature_type=xgb_feature_type,
        xgb_params=xgb_params
    )
    
    # 如果提供了训练数据，自动预训练XGBoost
    if train_loader is not None:
        model.prepare_xgb_model(train_loader, val_loader)
    
    return model 


class BaseNNModel(pl.LightningModule):
    def __init__(self, num_classes=2, input_dim=46, hidden_layers=[64, 32, 32], learning_rate=0.01, device_name='cuda'):
        """
        新的神经网络模型（不使用MLP）
        
        Args:
            num_classes: 分类类别数
            input_dim: 输入特征维度
            hidden_layers: 隐藏层结构列表
            learning_rate: 学习率
            device_name: 设备名称
        """
        super().__init__()
        self.save_hyperparameters()
        
        self.num_classes = num_classes
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.device_name = device_name
        self.is_classification = True
        self.model_initialized = False
        
        # 构建网络
        self.model = self._initialize_model(self.input_dim)
        
        self.train_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.val_conf_mat = ConfusionMatrix(task="multiclass", num_classes=num_classes)
        self.val_sensitivity = torchmetrics.Recall(task='multiclass', average='macro', num_classes=num_classes)
        self.val_specificity = torchmetrics.Specificity(task='multiclass', average='macro', num_classes=num_classes)
        self.val_f1 = torchmetrics.F1Score(task='multiclass', average='macro', num_classes=num_classes)
        self.val_auc = RobustAUROC(task='multiclass', num_classes=num_classes, average='macro', validate_args=True)

        self.best_acc = 0
        self.best_epoch = 0
        self.best_info = ''

        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    def _initialize_model(self, input_dim):
        """构建自定义的神经网络"""
        if self.model_initialized:
            return
        
        self.input_dim = input_dim
        prev_dim = input_dim
        layers = []
        layers.append(ScalingLayer(input_dim))

        for hidden_dim in self.hidden_layers:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())  # 激活函数：ReLU
            layers.append(nn.BatchNorm1d(hidden_dim))  # 批归一化
            layers.append(nn.Dropout(0.6))  # Dropout层，防止过拟合
            prev_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(prev_dim, self.num_classes))
        
        self.model = nn.Sequential(*layers)
        
        # 将模型移动到正确的设备
        if hasattr(self, 'device') and self.device is not None:
            self.model = self.model.to(self.device)
        
        # 如果之前有占位符参数，删除它
        if hasattr(self, 'placeholder_param'):
            delattr(self, 'placeholder_param')
        
        self.model_initialized = True
        print(f"RealMLP模型已初始化，输入维度: {input_dim}, 隐藏层: {self.hidden_layers}, 输出维度: {self.num_classes}")

    def forward(self, img, struct):
        """前向传播"""
        # 只使用表格数据，忽略图像数据
        x = struct
        
        # 如果模型还未初始化，先初始化
        if not self.model_initialized:
            self._initialize_model(x.shape[1])
        
        # 确保输入维度匹配
        if x.shape[1] != self.input_dim:
            raise ValueError(f"输入维度不匹配: 期望 {self.input_dim}, 实际 {x.shape[1]}")
        
        # 确保输入数据在正确的设备上
        if x.device != self.device:
            x = x.to(self.device)
        
        return self.model(x)

    def configure_optimizers(self):
        """配置优化器"""
        optimizer = optim.Adam(self.parameters(), lr=self.hparams.learning_rate, betas=(0.9, 0.95))
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-6)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}
    
    def on_train_start(self):
        # 检查模型参数
        has_params = False
        for param in self.parameters():
            if param.requires_grad:
                print(param.shape)  # 打印每个需要训练的参数的形状
                has_params = True
        
        if not has_params:
            raise RuntimeError("模型中没有需要训练的参数！请检查模型初始化")
        else:
            print("模型包含需要训练的参数")

    def training_step(self, batch, batch_idx):
        """训练步骤"""
        images = batch['face']
        struct = batch['tabular']
        labels = batch['label']
        
        struct = struct.to(self.device)
        labels = labels.to(self.device)
        
        outputs = self(images, struct)
        loss = self.criterion(outputs, labels)
        
        # 计算准确率
        pre_class = torch.argmax(outputs, dim=1)
        self.train_acc(pre_class, labels)
        
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_acc", self.train_acc, prog_bar=True)
        
        return loss

    def validation_step(self, batch, batch_idx):
        """验证步骤"""
        images = batch['face'] 
        struct = batch['tabular']
        labels = batch['label']
        
        # 确保数据在正确的设备上
        struct = struct.to(self.device)
        labels = labels.to(self.device)
        
        outputs = self(images, struct)
        loss = self.criterion(outputs, labels)

        # 计算概率和预测类别
        probs = torch.softmax(outputs, dim=1)
        pre_class = torch.argmax(probs, dim=1)
        
        # 更新基本指标
        self.val_acc(pre_class, labels)
        self.val_conf_mat(pre_class, labels)
        self.val_sensitivity(pre_class, labels)
        self.val_specificity(pre_class, labels)
        self.val_f1(pre_class, labels)

        self.val_auc(outputs, labels)
        

        self.log("val_loss", loss, prog_bar=False)
        self.log("val_acc", self.val_acc, prog_bar=False)
        self.log("val_sensitivity", self.val_sensitivity, prog_bar=False)
        self.log("val_specificity", self.val_specificity, prog_bar=False)
        self.log("val_f1", self.val_f1, prog_bar=False)
        self.log("val_auc", self.val_auc, prog_bar=False)


        return {"val_loss": loss}

    def on_validation_epoch_end(self):
        """验证轮次结束时的回调"""
        val_conf_mat = self.val_conf_mat.compute().cpu().numpy()
        
        # 获取当前epoch的指标
        train_acc_epoch = self.train_acc.compute() * 100
        val_acc_epoch = self.val_acc.compute() * 100
        val_sensitivity_epoch = self.val_sensitivity.compute().item() * 100
        val_specificity_epoch = self.val_specificity.compute().item() * 100
        val_f1_epoch = self.val_f1.compute().item() * 100
        val_auc_epoch = self.val_auc.compute().item() * 100
        

        print('\n')
        print('********************************************************************************')
        print(f"Epoch {self.current_epoch}:")
        print(f"RealMLP epoch {self.current_epoch} Train Acc={train_acc_epoch:.2f} Val Acc={val_acc_epoch:.2f} Sen={val_sensitivity_epoch:.2f} Spec={val_specificity_epoch:.2f} F1={val_f1_epoch:.2f} AUC={val_auc_epoch:.2f}")
        print(val_conf_mat)
        print('********************************************************************************')

        # 更新最佳结果
        if val_acc_epoch > self.best_acc:
            self.best_acc = val_acc_epoch
            self.best_epoch = self.current_epoch
            self.best_info = f'Best epoch:{self.best_epoch} Train Acc={train_acc_epoch:.2f}; Val Acc={val_acc_epoch:.2f} Sen={val_sensitivity_epoch:.2f} Spec={val_specificity_epoch:.2f} F1={val_f1_epoch:.2f} AUC={val_auc_epoch:.2f}'
        
        print(self.best_info)
        print('********************************************************************************')
        print('')

        # import pdb; pdb.set_trace()

        # 重置指标
        self.val_conf_mat.reset()
        self.train_acc.reset()
        self.val_acc.reset()
        self.val_sensitivity.reset()
        self.val_specificity.reset()
        self.val_f1.reset()
        # self.val_auc.reset()

    def predict(self, X):
        """预测方法，兼容sklearn接口"""
        self.eval()
        with torch.no_grad():
            X = torch.tensor(X, dtype=torch.float32).to(self.device)
            outputs = self(X)
            predicted_classes = torch.argmax(outputs, dim=1)
            return predicted_classes.cpu().numpy()

    def predict_proba(self, X):
        """预测概率方法，兼容sklearn接口"""
        self.eval()
        with torch.no_grad():
            X = torch.tensor(X, dtype=torch.float32).to(self.device)
            outputs = self(X)
            probabilities = torch.softmax(outputs, dim=1)
            return probabilities.cpu().numpy()