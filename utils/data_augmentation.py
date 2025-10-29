import numpy as np
import torch
import random
from typing import Union, Optional, Dict, Any

class TabularDataAugmentation:
    """
    表格数据增强类，用于添加噪声和随机空值
    """
    
    def __init__(self, 
                 noise_factor: float = 0.1,
                 missing_rate: float = 0.05,
                 noise_type: str = 'gaussian',
                 apply_to_validation: bool = False,
                 random_seed: Optional[int] = None):
        """
        初始化数据增强器
        
        Args:
            noise_factor (float): 噪声强度，相对于数据标准差的比例
            missing_rate (float): 参数被置为空的概率（默认5%）
            noise_type (str): 噪声类型，'gaussian' 或 'uniform'
            apply_to_validation (bool): 是否在验证集上应用增强
            random_seed (int): 随机种子
        """
        self.noise_factor = noise_factor
        self.missing_rate = missing_rate
        self.noise_type = noise_type
        self.apply_to_validation = apply_to_validation
        
        if random_seed is not None:
            np.random.seed(random_seed)
            torch.manual_seed(random_seed)
            random.seed(random_seed)
        
        # 数据统计信息，用于生成合理的噪声
        self.data_stats = None
        self.is_fitted = False
    
    def fit(self, data: Union[np.ndarray, torch.Tensor]) -> 'TabularDataAugmentation':
        """
        拟合数据统计信息，用于生成合理的噪声
        
        Args:
            data: 训练数据，形状为 (n_samples, n_features)
        """
        if isinstance(data, torch.Tensor):
            data = data.numpy()
        
        # 计算每个特征的统计信息
        self.data_stats = {
            'mean': np.mean(data, axis=0),
            'std': np.std(data, axis=0),
            'min': np.min(data, axis=0),
            'max': np.max(data, axis=0)
        }
        
        # 避免除零错误
        self.data_stats['std'] = np.where(self.data_stats['std'] == 0, 1.0, self.data_stats['std'])
        
        self.is_fitted = True
        return self
    
    def add_noise(self, data: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
        """
        为数据添加噪声
        
        Args:
            data: 输入数据
            
        Returns:
            添加噪声后的数据
        """
        if not self.is_fitted:
            raise ValueError("必须先调用 fit() 方法来拟合数据统计信息")
        
        is_torch = isinstance(data, torch.Tensor)
        if is_torch:
            original_device = data.device
            original_dtype = data.dtype
            data_np = data.cpu().numpy()
        else:
            data_np = data.copy()
        
        # 生成噪声
        if self.noise_type == 'gaussian':
            # 高斯噪声，基于每个特征的标准差
            noise = np.random.normal(0, self.noise_factor * self.data_stats['std'], data_np.shape)
        elif self.noise_type == 'uniform':
            # 均匀噪声，基于每个特征的范围
            range_vals = self.data_stats['max'] - self.data_stats['min']
            noise = np.random.uniform(-self.noise_factor * range_vals / 2, 
                                    self.noise_factor * range_vals / 2, 
                                    data_np.shape)
        else:
            raise ValueError(f"不支持的噪声类型: {self.noise_type}")
        
        # 添加噪声
        noisy_data = data_np + noise
        
        # 将结果转换回原始格式
        if is_torch:
            return torch.tensor(noisy_data, dtype=original_dtype, device=original_device)
        else:
            return noisy_data
    
    def add_missing_values(self, data: Union[np.ndarray, torch.Tensor], 
                          missing_value: float = 0.0) -> Union[np.ndarray, torch.Tensor]:
        """
        随机将参数设置为空值
        
        Args:
            data: 输入数据
            missing_value: 用于表示缺失值的数值（默认0.0）
            
        Returns:
            添加缺失值后的数据
        """
        is_torch = isinstance(data, torch.Tensor)
        if is_torch:
            original_device = data.device
            original_dtype = data.dtype
            data_np = data.cpu().numpy()
        else:
            data_np = data.copy()
        
        # 生成随机掩码，每个参数有 missing_rate 的概率被置为空
        mask = np.random.random(data_np.shape) < self.missing_rate
        data_np[mask] = missing_value
        
        # 将结果转换回原始格式
        if is_torch:
            return torch.tensor(data_np, dtype=original_dtype, device=original_device)
        else:
            return data_np
    
    def augment(self, data: Union[np.ndarray, torch.Tensor], 
                is_training: bool = True,
                missing_value: float = 0.0) -> Union[np.ndarray, torch.Tensor]:
        """
        执行完整的数据增强（噪声 + 缺失值）
        
        Args:
            data: 输入数据
            is_training: 是否为训练模式
            missing_value: 用于表示缺失值的数值
            
        Returns:
            增强后的数据
        """
        # 如果不是训练模式且不在验证集上应用增强，直接返回原数据
        if not is_training and not self.apply_to_validation:
            return data
        
        # 添加噪声
        augmented_data = self.add_noise(data)
        
        # 添加缺失值
        augmented_data = self.add_missing_values(augmented_data, missing_value)
        
        return augmented_data
    
    def __call__(self, data: Union[np.ndarray, torch.Tensor], 
                 is_training: bool = True,
                 missing_value: float = 0.0) -> Union[np.ndarray, torch.Tensor]:
        """
        使增强器可调用
        """
        return self.augment(data, is_training, missing_value)


class AdaptiveTabularAugmentation(TabularDataAugmentation):
    """
    自适应表格数据增强类，根据特征类型调整增强策略
    """
    
    def __init__(self, 
                 categorical_indices: Optional[list] = None,
                 continuous_indices: Optional[list] = None,
                 categorical_noise_factor: float = 0.0,
                 continuous_noise_factor: float = 0.1,
                 **kwargs):
        """
        初始化自适应数据增强器
        
        Args:
            categorical_indices: 分类特征的索引列表
            continuous_indices: 连续特征的索引列表
            categorical_noise_factor: 分类特征的噪声强度
            continuous_noise_factor: 连续特征的噪声强度
        """
        super().__init__(**kwargs)
        self.categorical_indices = categorical_indices or []
        self.continuous_indices = continuous_indices or []
        self.categorical_noise_factor = categorical_noise_factor
        self.continuous_noise_factor = continuous_noise_factor
    
    def add_noise(self, data: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
        """
        根据特征类型添加不同强度的噪声
        """
        if not self.is_fitted:
            raise ValueError("必须先调用 fit() 方法来拟合数据统计信息")
        
        is_torch = isinstance(data, torch.Tensor)
        if is_torch:
            original_device = data.device
            original_dtype = data.dtype
            data_np = data.cpu().numpy()
        else:
            data_np = data.copy()
        
        # 为连续特征添加噪声
        if self.continuous_indices:
            continuous_data = data_np[:, self.continuous_indices]
            continuous_std = self.data_stats['std'][self.continuous_indices]
            
            if self.noise_type == 'gaussian':
                noise = np.random.normal(0, self.continuous_noise_factor * continuous_std, 
                                       continuous_data.shape)
            else:  # uniform
                continuous_range = (self.data_stats['max'][self.continuous_indices] - 
                                  self.data_stats['min'][self.continuous_indices])
                noise = np.random.uniform(-self.continuous_noise_factor * continuous_range / 2,
                                        self.continuous_noise_factor * continuous_range / 2,
                                        continuous_data.shape)
            
            data_np[:, self.continuous_indices] += noise
        
        # 为分类特征添加少量噪声（如果需要）
        if self.categorical_indices and self.categorical_noise_factor > 0:
            categorical_data = data_np[:, self.categorical_indices]
            categorical_std = self.data_stats['std'][self.categorical_indices]
            
            noise = np.random.normal(0, self.categorical_noise_factor * categorical_std,
                                   categorical_data.shape)
            data_np[:, self.categorical_indices] += noise
        
        # 将结果转换回原始格式
        if is_torch:
            return torch.tensor(data_np, dtype=original_dtype, device=original_device)
        else:
            return data_np


# 便捷函数
def create_tabular_augmenter(noise_factor: float = 0.1,
                           missing_rate: float = 0.05,
                           noise_type: str = 'gaussian',
                           apply_to_validation: bool = False,
                           categorical_indices: Optional[list] = None,
                           continuous_indices: Optional[list] = None) -> TabularDataAugmentation:
    """
    创建表格数据增强器的便捷函数
    
    Args:
        noise_factor: 噪声强度
        missing_rate: 缺失值比例
        noise_type: 噪声类型
        apply_to_validation: 是否在验证集上应用
        categorical_indices: 分类特征索引
        continuous_indices: 连续特征索引
        
    Returns:
        配置好的数据增强器
    """
    if categorical_indices is not None or continuous_indices is not None:
        return AdaptiveTabularAugmentation(
            noise_factor=noise_factor,
            missing_rate=missing_rate,
            noise_type=noise_type,
            apply_to_validation=apply_to_validation,
            categorical_indices=categorical_indices,
            continuous_indices=continuous_indices
        )
    else:
        return TabularDataAugmentation(
            noise_factor=noise_factor,
            missing_rate=missing_rate,
            noise_type=noise_type,
            apply_to_validation=apply_to_validation
        ) 