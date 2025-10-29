import os
import random
import pandas as pd
import numpy as np
import torch
import json
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageOps
import torchvision.transforms as transforms


class MultiModalTongueDataset(Dataset):
    def __init__(self, data_info_file, tongue_image_dir, face_image_dir, split='train', resize_size=224, 
                 label_column='disease', id_column='ID', test_indices=None, 
                 normalization_file=None, save_normalization=True, 
                 missing_value_strategy='fill_minus_one', return_type='multimodal',
                 exclude_indices=None):
        """
        多模态舌诊数据集，同时包含舌质图像、舌苔图像和表格特征
        
        Args:
            data_info_file (str): Excel文件路径，包含病人指标信息
            tongue_image_dir (str): 舌质图像文件夹路径
            face_image_dir (str): 舌苔图像文件夹路径
            cutting_image_dir(str): 切割图像文件夹路径
            region_image_dir(str): 区域图像文件夹路径
            split (str): 数据集分割 ('train' 或 'test')
            resize_size (int): 图像调整大小
            label_column (str): Excel中标签列的名称
            id_column (str): Excel中ID列的名称
            test_indices (list): 测试集索引列表，如果为None则使用所有数据
            normalization_file (str): 归一化参数JSON文件路径，如果为None则自动生成
            save_normalization (bool): 是否保存归一化参数到文件
            missing_value_strategy (str): 缺失值处理策略
            return_type (str): 返回类型，目前只支持'multimodal'
        """
        self.tongue_image_dir = tongue_image_dir #对应seg—_image数据集
        self.face_image_dir = face_image_dir
        self.split = split
        self.resize_size = resize_size
        self.label_column = label_column
        self.id_column = id_column
        self.missing_value_strategy = missing_value_strategy
        self.return_type = return_type
        
        # 验证缺失值处理策略
        if missing_value_strategy not in ['fill_minus_one', 'fill_mean']:
            raise ValueError(f"不支持的缺失值处理策略: {missing_value_strategy}")
        
        # 读取Excel文件
        self.df = pd.read_excel(data_info_file)
        
        # 确保ID列存在
        if id_column not in self.df.columns:
            raise ValueError(f"ID列 '{id_column}' 不存在于Excel文件中")
        
        # 确保标签列存在
        if label_column not in self.df.columns:
            raise ValueError(f"标签列 '{label_column}' 不存在于Excel文件中")
        
        # 获取数值列（排除ID和标签列）
        self.feature_columns = [col for col in self.df.columns 
                               if col not in [id_column, label_column] 
                               and self.df[col].dtype in ['int64', 'float64']]
        
        # 数据分割
        #total_samples = len(self.df)
        #all_indices = list(range(total_samples))

        ########## 创建索引到patient_id的映射###############
        self.index_to_patient_id = {}
        for idx in range(len(self.df)):
            row = self.df.iloc[idx]
            patient_id = row[self.id_column]
            patient_id = int(patient_id) if pd.notna(patient_id) else patient_id
            self.index_to_patient_id[idx] = patient_id
        
        # 数据分割
        total_samples = len(self.df)
        all_indices = list(range(total_samples))
        
        # 如果有要排除的索引，先从所有索引中移除
        if exclude_indices is not None:
            # 输出要排除的索引对应的patient_id
            excluded_patient_ids = []
            for idx in exclude_indices:
                if idx in self.index_to_patient_id:
                    excluded_patient_ids.append(self.index_to_patient_id[idx])
                else:
                    print(f"警告: 索引 {idx} 不在数据范围内")
            
            print(f"要排除的索引对应的patient_id: {excluded_patient_ids}")
            all_indices = [idx for idx in all_indices if idx not in exclude_indices]
            print(f"已排除 {len(exclude_indices)} 个索引，剩余 {len(all_indices)} 个样本")

        ###################删除废图索引##############################
        # 如果有要排除的索引，先从所有索引中移除
        if exclude_indices is not None:
            all_indices = [idx for idx in all_indices if idx not in exclude_indices]
            print(f"已排除 {len(exclude_indices)} 个索引，剩余 {len(all_indices)} 个样本")
        
        if test_indices is not None:
            # 使用指定的测试集索引，但要确保不包含排除的索引
            valid_test_indices = [idx for idx in test_indices if 0 <= idx < total_samples and idx not in (exclude_indices or [])]
            if len(valid_test_indices) != len(test_indices):
                print(f"警告: 有 {len(test_indices) - len(valid_test_indices)} 个测试集索引被排除或超出数据范围")
            if split == 'test':
                self.indices = valid_test_indices
            else:  # train
                # 训练集也要排除测试集索引和排除索引
                self.indices = [idx for idx in all_indices if idx not in valid_test_indices]
        else:
            self.indices = all_indices

        ###########################################################
        '''
        if test_indices is not None:
            # 使用指定的测试集索引
            valid_test_indices = [idx for idx in test_indices if 0 <= idx < total_samples]
            if len(valid_test_indices) != len(test_indices):
                print(f"警告: 有 {len(test_indices) - len(valid_test_indices)} 个测试集索引超出数据范围")
            
            if split == 'test':
                self.indices = valid_test_indices
            else:  # train
                self.indices = [idx for idx in all_indices if idx not in valid_test_indices]
        else:
            self.indices = all_indices
        '''
        # 创建标签映射
        unique_labels = self.df[label_column].unique()
        unique_labels = sorted(unique_labels)
        self.label_map = {label: idx for idx, label in enumerate(unique_labels)}
        self.num_classes = len(unique_labels)
        
        # 对特征数据进行归一化预处理（与原CustomDataset相同的逻辑）
        self.normalization_params = {}
        self.normalized_features = {}
        
        if self.feature_columns:
            # 确定归一化参数文件名
            if normalization_file is None:
                normalization_file = "normalization_params_multimodal.json"
            
            # 尝试加载已有的归一化参数
            if os.path.exists(normalization_file):
                print(f"加载已有的归一化参数: {normalization_file}")
                try:
                    with open(normalization_file, 'r', encoding='utf-8') as f:
                        self.normalization_params = json.load(f)
                    print("归一化参数加载成功")
                except Exception as e:
                    print(f"警告: 加载归一化参数失败 ({e})，将重新计算参数")
                    self.normalization_params = {}
            
            # 如果没有加载到参数，则重新计算
            if not self.normalization_params:
                print("开始计算归一化参数...")
                
                # 首先统计缺失值情况
                missing_info = {}
                for col in self.feature_columns:
                    missing_count = self.df[col].isna().sum()
                    total_count = len(self.df)
                    missing_info[col] = {
                        'missing_count': int(missing_count),
                        'total_count': int(total_count),
                        'missing_ratio': float(missing_count / total_count)
                    }
                
                # 计算每列的统计信息
                for col in self.feature_columns:
                    valid_values = self.df[col].dropna()
                    
                    if len(valid_values) == 0:
                        print(f"警告: 列 '{col}' 全部为缺失值")
                        col_min = col_max = col_mean = 0.0
                    else:
                        col_min = float(valid_values.min())
                        col_max = float(valid_values.max())
                        col_mean = float(valid_values.mean())
                    
                    # 计算归一化参数
                    center = (col_min + col_max) / 2
                    scale = (col_max - col_min) / 2 if col_max != col_min else 1.0
                    
                    self.normalization_params[col] = {
                        'min': col_min,
                        'max': col_max,
                        'mean': col_mean,
                        'center': center,
                        'scale': scale,
                        'missing_info': missing_info[col]
                    }
                
                # 添加全局配置信息
                self.normalization_params['_config'] = {
                    'missing_value_strategy': self.missing_value_strategy,
                    'feature_columns': self.feature_columns,
                    'total_features': len(self.feature_columns),
                    'output_features': len(self.feature_columns)
                }
                
                # 保存归一化参数到JSON文件
                if save_normalization:
                    with open(normalization_file, 'w', encoding='utf-8') as f:
                        json.dump(self.normalization_params, f, indent=2, ensure_ascii=False)
                    print(f"归一化参数已保存到: {normalization_file}")
            
            # 验证参数完整性和一致性
            missing_cols = [col for col in self.feature_columns if col not in self.normalization_params]
            if missing_cols:
                raise ValueError(f"归一化参数文件中缺少以下列的参数: {missing_cols}")
            
            print(f"使用缺失值处理策略: {self.missing_value_strategy}")
            
            # 预计算所有样本的归一化特征
            print("预计算归一化特征...")
            for idx in range(len(self.df)):
                row = self.df.iloc[idx]
                
                if self.missing_value_strategy == 'fill_minus_one':
                    # 策略1: 将缺失值填充为-1
                    normalized_row = []
                    for col in self.feature_columns:
                        value = row[col]
                        
                        if pd.isna(value):
                            normalized_value = -1.0
                        else:
                            params = self.normalization_params[col]
                            if params['max'] != params['min']:
                                normalized_value = (float(value) - params['min']) / (params['max'] - params['min'])
                            else:
                                normalized_value = 0.0
                        
                        normalized_row.append(normalized_value)
                    
                    self.normalized_features[idx] = torch.tensor(normalized_row, dtype=torch.float32)
                
                elif self.missing_value_strategy == 'fill_mean':
                    # 策略2: 用0.5填充缺失值，并添加缺失标记维度
                    normalized_row = []
                    missing_mask = []
                    
                    for col in self.feature_columns:
                        value = row[col]
                        params = self.normalization_params[col]
                        
                        if pd.isna(value):
                            normalized_value = 0.5
                            missing_flag = 0.0
                        else:
                            if params['max'] != params['min']:
                                normalized_value = (float(value) - params['min']) / (params['max'] - params['min'])
                            else:
                                normalized_value = 0.0
                            missing_flag = 1.0
                        
                        normalized_row.append(normalized_value)
                        missing_mask.append(missing_flag)
                    
                    # 重新组织为 [features, 2] 的形状
                    feature_pairs = []
                    for i in range(len(self.feature_columns)):
                        feature_pairs.append([normalized_row[i], missing_mask[i]])
                    
                    self.normalized_features[idx] = torch.tensor(feature_pairs, dtype=torch.float32)
        
        print(f"标签映射: {self.label_map}")
        print(f"特征列: {self.feature_columns}")
        print(f"原始特征维度: {len(self.feature_columns)}")
        print(f"舌质图像目录: {self.tongue_image_dir}")
        print(f"舌苔图像目录: {self.face_image_dir}")
        print(f"{split}集样本数: {len(self.indices)}")
        
        # 数据变换
        self.transform = self.get_transform()
        
    def get_transform(self):
        """返回适合当前数据集(split)的transform"""
        if self.split == 'train':
            return transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.CenterCrop(224),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=5),
                #transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
                transforms.ToTensor(),
                #transforms.ColorJitter(brightness=0.05, contrast=0.05, saturation=0.02),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                #transforms.ElasticTransform(alpha=50.0, sigma=5.0),  # 弹性变形(模拟组织自然形变)
                #transforms.Lambda(lambda x: transforms.functional.adjust_gamma(x, gamma=random.uniform(0.9, 1.1))), # 伽马校正(模拟不同光照条件)
                #transforms.Lambda(lambda x: x + torch.randn_like(x) * 0.0001) # 添加真实噪声
            ])
        else:
            return transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        # 获取实际的数据索引
        actual_idx = self.indices[idx]
        row = self.df.iloc[actual_idx]
        
        # 获取ID和标签
        patient_id = row[self.id_column]
        patient_id = int(patient_id) if pd.notna(patient_id) else patient_id
        label = row[self.label_column]
        image_label = self.label_map[label]

        # 构建图像路径
        tongue_path = os.path.join(self.tongue_image_dir, f"{patient_id}.png")
        face_path = os.path.join(self.face_image_dir, f"{patient_id}.png")

        '''
        # 创建虚拟图像的函数
        def create_dummy_image():
            """创建虚拟图像"""
            dummy_img = Image.new('RGB', (224, 224), color='gray')  # 灰色图像
            if self.transform:
                dummy_img = self.transform(dummy_img)
            return dummy_img
        
        # 舌部使用虚拟图像
        #tongue_image = create_dummy_image()
        # 面部使用虚拟图像
        face_image = create_dummy_image()
        '''
        # 检查图像是否存在
        if not os.path.exists(tongue_path):
            raise FileNotFoundError(f"舌质图像文件不存在: {tongue_path}")
        if not os.path.exists(face_path):
            raise FileNotFoundError(f"舌苔图像文件不存在: {face_path}")
        
        # 加载图像
        tongue_image = Image.open(tongue_path).convert("RGB")
        face_image = Image.open(face_path).convert("RGB")
        
        # 处理EXIF方向信息
        tongue_image = ImageOps.exif_transpose(tongue_image)
        face_image = ImageOps.exif_transpose(face_image)
        
        # 应用变换
        if self.transform:
            tongue_image = self.transform(tongue_image)
            face_image = self.transform(face_image)
        
        # 获取预计算的归一化特征数据
        if self.feature_columns and actual_idx in self.normalized_features:
            tabular_data = self.normalized_features[actual_idx]
        else:
            tabular_data = torch.tensor([], dtype=torch.float32)
        
        # 设置表格数据为零
        #tabular_data = torch.zeros(46, dtype=torch.float32)
        
        return {
            'tongue': tongue_image,      #batch.keys() # 舌质图像
            'face': face_image,          # 舌苔图像
            'tabular': tabular_data,     # 表格特征
            'label': image_label,        # 标签
            'patient_id': patient_id,     #样本编号
            'image_name': f"{patient_id}.png",  # 图像名称
            'index': actual_idx        #索引
        }


def create_multimodal_dataloaders(data_info_file, tongue_image_dir, face_image_dir, 
                                 batch_size=32, num_workers=4, 
                                 label_column='disease', id_column='ID', test_indices=None, 
                                 normalization_file=None, missing_value_strategy='fill_minus_one',
                                 **kwargs):
    """
    创建多模态训练和测试数据加载器
    
    Args:
        data_info_file (str): Excel文件路径
        tongue_image_dir (str): 舌质图像文件夹路径
        face_image_dir (str): 舌苔图像文件夹路径
        batch_size (int): 批次大小
        num_workers (int): 数据加载器的工作进程数
        label_column (str): 标签列名
        id_column (str): ID列名
        test_indices (list): 测试集索引列表
        normalization_file (str): 归一化参数JSON文件路径
        missing_value_strategy (str): 缺失值处理策略
        **kwargs: 其他参数传递给Dataset
    
    Returns:
        train_loader, test_loader: 训练和测试数据加载器
    """
    
    # 创建训练数据集
    train_dataset = MultiModalTongueDataset(
        data_info_file=data_info_file,
        tongue_image_dir=tongue_image_dir,
        face_image_dir=face_image_dir,
        split='train',
        label_column=label_column,
        id_column=id_column,
        test_indices=test_indices,
        normalization_file=normalization_file,
        save_normalization=True,
        missing_value_strategy=missing_value_strategy,
        **kwargs
    )
    
    # 创建测试数据集
    if normalization_file is None:
        normalization_file = "normalization_params_multimodal.json"
    
    test_dataset = MultiModalTongueDataset(
        data_info_file=data_info_file,
        tongue_image_dir=tongue_image_dir,
        face_image_dir=face_image_dir,
        split='test',
        label_column=label_column,
        id_column=id_column,
        test_indices=test_indices,
        normalization_file=normalization_file,
        save_normalization=False,
        missing_value_strategy=missing_value_strategy,
        **kwargs
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader


if __name__ == '__main__':
    # 测试集索引列表
    test_indices = [246, 705, 649, 673, 252, 312, 197, 663, 731, 446, 820, 670, 718, 307, 499, 468, 425, 297, 831, 148, 477, 69, 798, 329, 214, 782, 163, 598, 168, 47, 294, 710, 817, 86, 226, 213, 317, 165, 474, 547, 701, 57, 638, 206, 643, 407, 349, 173, 223, 529, 123, 0, 240, 276, 790, 29, 30, 268, 570, 4, 591, 269, 321, 328, 369, 243, 88, 595, 514, 200, 664, 79, 167, 258, 228, 242, 389, 74, 385, 113, 799, 131, 234, 302, 149, 785, 35, 811, 754, 295, 340, 548, 84, 712, 31, 157, 562, 681, 3, 260, 187, 823, 150, 666, 285, 13, 147, 116, 826, 618, 633, 498, 639, 585, 691, 112, 365, 178, 2, 135, 612, 827, 750, 707, 748, 534, 266, 697, 604, 110, 38, 392, 45, 494, 621, 582, 502, 61, 660, 751, 114, 734, 704, 430, 626, 318, 54, 375, 51, 399, 426, 20, 493, 224, 421, 464, 142, 432, 470, 429, 757, 590, 83, 672, 447, 774, 554, 144]
    
    # 使用示例
    data_info_file = '/media/ps/data-ssd/home-ssd/wengtaohan/Dataset/tongue_Iga_data/data_info.xlsx'
    tongue_image_dir = '/media/ps/data-ssd/home-ssd/wengtaohan/Dataset/tongue_Iga_data/seg_images/'
    face_image_dir = '/media/ps/data-ssd/home-ssd/wengtaohan/Dataset/tongue_Iga_data/tongue_face_images/'
    
    # 创建数据加载器
    train_loader, test_loader = create_multimodal_dataloaders(
        data_info_file=data_info_file,
        tongue_image_dir=tongue_image_dir,
        face_image_dir=face_image_dir,
        batch_size=4,
        resize_size=224,
        label_column='disease',
        id_column='ID',
        test_indices=test_indices
    )
    
    # 测试数据加载
    print("测试多模态数据加载器...")
    for batch_idx, batch in enumerate(train_loader):
        print(f"Batch {batch_idx}:")
        print(f"Tongue images shape: {batch['tongue'].shape}")
        print(f"Face images shape: {batch['face'].shape}")
        print(f"Tabular data shape: {batch['tabular'].shape}")
        print(f"Labels shape: {batch['label'].shape}")
        print(f"Labels: {batch['label']}")
        
        if batch_idx == 0:  # 只测试第一个batch
            break 