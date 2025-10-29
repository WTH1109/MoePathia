import random
import numpy as np
import torch

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(2025)  # 设置全局种子


from calendar import prcal
import logging
import os
import sys

from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger, CSVLogger
from torch.utils.data import DataLoader

from utils.cli_utils import main_opt_get, main_read_config
from utils.config_utils import instantiate_from_config
from utils.file_utils import MainFileManage
from utils.txt_logger import TextFileLogger

class DualOutput:
    """同时输出到屏幕和文件的代理类（无需修改原有print逻辑）"""
    def __init__(self, filename):
        self.terminal = sys.stdout  # 原始屏幕输出
        self.log = open(filename, "a", buffering=1, encoding='utf-8')  # 文件输出
    def write(self, message):
        # 同时写入屏幕和文件
        self.terminal.write(message)
        self.log.write(message)
    def flush(self):
        # 确保实时刷新
        self.terminal.flush()
        self.log.flush()
    @property
    def encoding(self):
        return self.terminal.encoding  # 返回原stdout的encoding

if __name__ == '__main__':
    # Parse Command Line Arguments.

    # 确保DataLoader的worker也有确定性
    def worker_init_fn(worker_id):
        np.random.seed(2025 + worker_id)
        random.seed(2025 + worker_id)

    opt = main_opt_get()
    base_config = main_read_config(opt)

    # Instantiate dataloader and model.
    if opt.batch_size is not None:
        base_config['data']['params']['batch_size'] = opt.batch_size
    if opt.learning_rate is not None:
        base_config['model']['params']['learning_rate'] = opt.learning_rate
    if opt.data_dir is not None:
        base_config['data']['params']['train']['params']['data_dir'] = opt.data_dir
        base_config['data']['params']['validation']['params']['data_dir'] = opt.data_dir
        base_config['data']['params']['test']['params']['data_dir'] = opt.data_dir

    batch_size = base_config['data']['params']['batch_size']
    learning_rate = ("{:.0e}".format(base_config['model']['params']['learning_rate'])
                     .replace("e-0", "e-").replace("e+0", "e+"))
    save_name = opt.name
    if opt.model is not None:
        base_config['model']['params']['model'] = opt.model
        save_name = save_name + f"_M{opt.model}"
    save_name = save_name + f"_bc{batch_size}_lr{learning_rate}"
    if opt.drop_out is not None:
        base_config['model']['params']['drop_out'] = opt.drop_out
        drop_out = opt.drop_out
        save_name = save_name + f"_drop0{int(drop_out*10)}"

    pl_dataset = instantiate_from_config(base_config['data'])
    model = instantiate_from_config(base_config['model'])
    # Configure training settings.

    log_setting = MainFileManage(opt.config_name, save_name, base_config, resume_model=opt.resume, log_dir='logs/' + opt.log_dir)
    logger = TensorBoardLogger(log_setting.save_tensorboard_log_path, name=opt.name)

    log_path = os.path.join(log_setting.save_logstream_path, 'stream.txt')
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    # 重定向标准输出和错误输出
    sys.stdout = DualOutput(log_path)
    sys.stderr = DualOutput(log_path)  # 可选：同时捕获错误输出

    if opt.log:
        enable_progress_bar = False
    else:
        enable_progress_bar = True

    csv_logger = CSVLogger(save_dir=log_setting.save_metrics_path)
    checkpoint_callback = ModelCheckpoint(
        monitor='val_acc',  # 监控验证损失
        dirpath=log_setting.save_checkpoints_path,  # 模型保存的目录
        filename='{epoch}-{val_loss:.2f}',  # 文件命名模板
        save_top_k=1,  # 只保存最好的模型
        mode='max',  
        save_weights_only=True  # 只保存模型权重
    )
    early_stop_callback = EarlyStopping(
        monitor="val_acc",  # 监控验证集损失
        patience=50,         # 5 个 epoch 无改善则停止
        mode="max",         
        min_delta=0.001,    # 损失变化小于 0.001 不算改进
        verbose=True,       # 打印日志
    )
    lightning_setting = base_config['lightning']

    if opt.epoch is not None:
        max_epoch = opt.epoch
    else:
        try:
            max_epoch = lightning_setting['trainer']['max_epochs']
        except:
            max_epoch = 50

    trainer = Trainer(**lightning_setting['lightning']['trainer'], logger=[logger, csv_logger],
                      callbacks=[checkpoint_callback, early_stop_callback], devices=opt.gpus, max_epochs=max_epoch,
                      enable_progress_bar=enable_progress_bar, deterministic=True)
    if hasattr(model, 'prepare_model'):
        # 从 pl_dataset 获取 dataloader
        #import pdb; pdb.set_trace()
        train_dataset = instantiate_from_config(base_config['data']['params']['train'])
        test_dataset = instantiate_from_config(base_config['data']['params']['validation'])
        train_loader = DataLoader(train_dataset, batch_size=batch_size, num_workers=4, shuffle=True, worker_init_fn=worker_init_fn)  # 确保多进程数据加载可复现)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, num_workers=4, shuffle=False, worker_init_fn=worker_init_fn)
        # 准备 XGBoost 模型（如果 model.prepare_xgb_model 需要 dataloader）
        model.prepare_model(train_loader, test_loader)
    # Begin training or testing
    if not opt.test:
        trainer.fit(model, pl_dataset, ckpt_path=opt.resume)
        # 在训练结束后自动调用 test
        print("🎯 开始在测试集上测试 best model ...")
        trainer.test(model, datamodule=pl_dataset)
    else:
        trainer.test(model, pl_dataset, ckpt_path=opt.resume)