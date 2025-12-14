"""
任务管理器 - 可扩展的训练框架核心

支持：
- 热插拔任务配置
- 多种模型架构
- 灵活的数据处理
- 统一的训练接口
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
import torch
from torch.utils.data import DataLoader

from data.tokenizer import SimpleTokenizer
from core.models.transformer import MoETransformer
from core.training.trainer import Trainer
from core.training.loss import LabelSmoothingLoss, MoELoss
from core.training.early_stopping import EarlyStoppingWithWarmup
from utils.device import get_device


class TaskConfig:
    """任务配置类"""
    
    def __init__(self, config_path: str):
        """
        加载任务配置
        
        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.task_name = self.config['task']['name']
        self.task_type = self.config['task']['task_type']
    
    def get(self, key: str, default=None):
        """获取配置值"""
        keys = key.split('.')
        value = self.config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value
    
    def __getitem__(self, key: str):
        """字典式访问"""
        return self.get(key)


class TaskManager:
    """
    任务管理器 - 统一的训练框架
    
    使用方法：
        manager = TaskManager('configs/tasks/zh2en_large.yaml')
        manager.setup()
        manager.train()
    """
    
    def __init__(self, config_path: str):
        """
        初始化任务管理器
        
        Args:
            config_path: 任务配置文件路径
        """
        self.config = TaskConfig(config_path)
        self.task_name = self.config.task_name
        
        # 组件
        self.tokenizer = None
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.criterion = None
        self.trainer = None
        self.train_loader = None
        self.val_loader = None
        self.device = None
        
        print(f'='*80)
        print(f'任务管理器 - {self.task_name}')
        print(f'='*80)
        print(f'任务类型: {self.config.task_type}')
        print(f'配置文件: {config_path}')
        print(f'='*80)
    
    def setup(self):
        """设置所有组件"""
        self._setup_device()
        self._setup_tokenizer()
        self._setup_data()
        self._setup_model()
        self._setup_optimizer()
        self._setup_scheduler()
        self._setup_criterion()
        self._setup_trainer()
        
        print(f'\n{"="*80}')
        print('✅ 所有组件设置完成')
        print(f'{"="*80}')
    
    def _setup_device(self):
        """设置设备"""
        device_name = self.config.get('training.device', 'cuda')
        self.device = get_device(device_name, verbose=True)
    
    def _setup_tokenizer(self):
        """设置分词器"""
        print(f'\n设置分词器...')
        vocab_path = self.config.get('vocab.vocab_path')
        
        if vocab_path and Path(vocab_path).exists():
            self.tokenizer = SimpleTokenizer()
            self.tokenizer.load_vocab(vocab_path)
            print(f'  ✅ 加载词汇表: {vocab_path}')
            print(f'  词汇表大小: {self.tokenizer.vocab_size}')
        else:
            print(f'  ⚠️  词汇表不存在，需要先构建: {vocab_path}')
            raise FileNotFoundError(f'词汇表文件不存在: {vocab_path}')
    
    def _setup_data(self):
        """设置数据加载器"""
        print(f'\n设置数据加载器...')
        
        cache_dir = Path(self.config.get('data.cache_dir'))
        batch_size = self.config.get('data.batch_size', 32)
        
        print(f'  缓存目录: {cache_dir}')
        
        # 检查训练数据
        train_file = cache_dir / 'zh2en_train.pkl'
        val_file = cache_dir / 'zh2en_validation.pkl'
        
        if not train_file.exists():
            print(f'  ❌ 训练数据不存在: {train_file}')
            print(f'  ⚠️  请先运行数据预处理: bash prepare_zh2en.sh')
            self.train_loader = None
            self.val_loader = None
            return
        
        # 加载训练数据（使用懒加载模式，避免一次性加载大文件）
        from data.preprocessor import PreprocessedDataset
        
        # 检查文件大小
        file_size_mb = train_file.stat().st_size / (1024 * 1024)
        print(f'  文件大小: {file_size_mb:.1f} MB')
        
        try:
            # 先尝试懒加载（如果有索引文件）
            train_dataset = PreprocessedDataset(str(train_file), lazy_load=True)
            print(f'  ✅ 训练数据: {train_file} (懒加载模式)')
        except FileNotFoundError:
            # 索引文件不存在，尝试全量加载
            print(f'  ⚠️  索引文件不存在，尝试全量加载...')
            try:
                train_dataset = PreprocessedDataset(str(train_file), lazy_load=False)
                print(f'  ✅ 训练数据: {train_file} (全量加载模式)')
            except EOFError as e:
                print(f'\n  ❌ 数据文件损坏或不完整！')
                print(f'  {str(e)}')
                print(f'\n  💡 解决方案:')
                print(f'     1. 删除损坏的文件: rm {train_file}')
                print(f'     2. 重新运行数据预处理: bash prepare_zh2en.sh')
                self.train_loader = None
                self.val_loader = None
                return
        except EOFError as e:
            # 懒加载时也遇到EOF错误
            print(f'\n  ❌ 数据文件损坏或不完整！')
            print(f'  {str(e)}')
            print(f'\n  💡 解决方案:')
            print(f'     1. 删除损坏的文件: rm {train_file}')
            print(f'     2. 重新运行数据预处理: bash prepare_zh2en.sh')
            self.train_loader = None
            self.val_loader = None
            return
        
        try:
            train_size = len(train_dataset)
            print(f'  训练样本数: {train_size:,}')
        except Exception as e:
            print(f'  ⚠️  无法获取数据大小: {e}')
            train_size = 0
        
        # 加载验证数据（如果存在）
        if val_file.exists():
            try:
                val_dataset = PreprocessedDataset(str(val_file), lazy_load=True)
                print(f'  ✅ 验证数据: {val_file} (懒加载模式)')
                try:
                    val_size = len(val_dataset)
                    print(f'  验证样本数: {val_size:,}')
                except:
                    pass
            except (EOFError, FileNotFoundError):
                try:
                    val_dataset = PreprocessedDataset(str(val_file), lazy_load=False)
                    print(f'  ✅ 验证数据: {val_file} (全量加载模式)')
                except EOFError:
                    print(f'  ⚠️  验证数据文件损坏，跳过验证集')
                    val_dataset = None
        else:
            print(f'  ⚠️  验证数据不存在: {val_file}')
            val_dataset = None
        
        # 创建collate函数
        def collate_fn(batch):
            """整理batch数据"""
            src = torch.nn.utils.rnn.pad_sequence(
                [item['src'] for item in batch],
                batch_first=True,
                padding_value=self.tokenizer.pad_idx
            )
            tgt_input = torch.nn.utils.rnn.pad_sequence(
                [item['tgt_input'] for item in batch],
                batch_first=True,
                padding_value=self.tokenizer.pad_idx
            )
            tgt_output = torch.nn.utils.rnn.pad_sequence(
                [item['tgt_output'] for item in batch],
                batch_first=True,
                padding_value=self.tokenizer.pad_idx
            )
            # 处理task_id（可能是tensor或标量）
            task_ids_list = []
            for item in batch:
                task_id = item.get('task_id', 0)
                if isinstance(task_id, torch.Tensor):
                    task_ids_list.append(task_id)
                else:
                    task_ids_list.append(torch.tensor(task_id, dtype=torch.long))
            task_ids = torch.stack(task_ids_list)
            
            return {
                'src': src,
                'tgt_input': tgt_input,
                'tgt_output': tgt_output,
                'task_ids': task_ids
            }
        
        # 创建DataLoader
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0,  # 避免多进程问题
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        if val_dataset is not None:
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=collate_fn,
                num_workers=0,
                pin_memory=True if self.device.type == 'cuda' else False
            )
        else:
            self.val_loader = None
        
        print(f'  ✅ 数据加载器创建完成')
        print(f'  批次大小: {batch_size}')
    
    def _setup_model(self):
        """设置模型"""
        print(f'\n设置模型...')
        
        model_type = self.config.get('model.type', 'transformer')
        
        if model_type == 'moe_transformer':
            self.model = self._create_moe_model()
        else:
            self.model = self._create_standard_model()
        
        num_params = sum(p.numel() for p in self.model.parameters())
        print(f'  ✅ 模型创建完成')
        print(f'  参数量: {num_params:,}')
    
    def _create_standard_model(self):
        """创建标准Transformer模型"""
        from core.models.transformer import MoETransformer
        
        model = MoETransformer(
            src_vocab_size=self.tokenizer.vocab_size,
            tgt_vocab_size=self.tokenizer.vocab_size,
            d_model=self.config.get('model.d_model', 512),
            num_encoder_layers=self.config.get('model.num_encoder_layers', 6),
            num_decoder_layers=self.config.get('model.num_decoder_layers', 6),
            num_heads=self.config.get('model.num_heads', 8),
            d_ff=self.config.get('model.d_ff', 2048),
            dropout=self.config.get('model.dropout', 0.1),
            max_seq_len=self.config.get('model.max_seq_len', 512),
            pad_idx=self.tokenizer.pad_idx,
            pre_norm=self.config.get('model.pre_norm', True),
            share_embeddings=self.config.get('model.share_embeddings', False),
            tie_output_weights=self.config.get('model.tie_output_weights', True)
        ).to(self.device)
        
        return model
    
    def _create_moe_model(self):
        """创建MoE Transformer模型"""
        # TODO: 实现MoE模型创建
        return self._create_standard_model()
    
    def _setup_optimizer(self):
        """设置优化器"""
        print(f'\n设置优化器...')
        
        optimizer_type = self.config.get('optimizer.type', 'adamw')
        lr = self.config.get('optimizer.lr', 0.0001)
        
        if optimizer_type.lower() == 'adamw':
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=lr,
                betas=tuple(self.config.get('optimizer.betas', [0.9, 0.98])),
                eps=self.config.get('optimizer.eps', 1e-9),
                weight_decay=self.config.get('optimizer.weight_decay', 0.01)
            )
        else:
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=lr
            )
        
        print(f'  ✅ 优化器: {optimizer_type}')
        print(f'  学习率: {lr}')
    
    def _setup_scheduler(self):
        """设置学习率调度器"""
        print(f'\n设置学习率调度器...')
        
        scheduler_type = self.config.get('scheduler.type', 'ReduceLROnPlateau')
        
        if scheduler_type == 'ReduceLROnPlateau':
            from torch.optim.lr_scheduler import ReduceLROnPlateau
            self.scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode=self.config.get('scheduler.reduce_lr.mode', 'min'),
                factor=self.config.get('scheduler.reduce_lr.factor', 0.5),
                patience=self.config.get('scheduler.reduce_lr.patience', 3),
                min_lr=self.config.get('scheduler.reduce_lr.min_lr', 1e-6),
                verbose=self.config.get('scheduler.reduce_lr.verbose', True)
            )
        else:
            from torch.optim.lr_scheduler import CosineAnnealingLR
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.get('training.num_epochs', 50),
                eta_min=1e-6
            )
        
        print(f'  ✅ 调度器: {scheduler_type}')
    
    def _setup_criterion(self):
        """设置损失函数"""
        print(f'\n设置损失函数...')
        
        loss_type = self.config.get('loss.type', 'label_smoothing')
        
        if loss_type == 'label_smoothing':
            self.criterion = LabelSmoothingLoss(
                num_classes=self.tokenizer.vocab_size,
                smoothing=self.config.get('loss.label_smoothing', 0.1),
                ignore_index=self.tokenizer.pad_idx
            )
        
        print(f'  ✅ 损失函数: {loss_type}')
    
    def _setup_trainer(self):
        """设置训练器"""
        print(f'\n设置训练器...')
        
        # 创建损失函数包装器
        # Trainer 使用 hasattr(criterion, 'translation_loss') 来判断是否为MoE损失
        # - 标准损失：criterion(logits, targets) -> 返回标量
        # - MoE损失：criterion(logits, targets, aux_loss) -> 返回 (total_loss, trans_loss, weighted_aux_loss)
        # 
        # 由于当前使用的是标准损失（LabelSmoothingLoss），包装函数应该：
        # - 当只有2个参数时，只返回标量（让trainer.py按标准损失处理）
        # - 当有3个参数时，返回元组（MoE损失模式）
        
        # 检查是否是MoE损失（通过检查模型是否有MoE层）
        is_moe = False  # 当前配置使用标准Transformer，不是MoE
        
        if is_moe:
            # MoE损失模式：总是返回元组
            def criterion_wrapper(*args):
                if len(args) == 3:
                    logits, targets, aux_loss = args
                    trans_loss = self.criterion(logits, targets)
                    aux_weight = 0.01
                    total_loss = trans_loss + aux_weight * aux_loss
                    return total_loss, trans_loss, aux_weight * aux_loss
                else:
                    raise ValueError(f"MoE损失需要3个参数，得到 {len(args)} 个")
            
            # 添加属性让trainer.py知道这是MoE损失
            criterion_wrapper.translation_loss = self.criterion
        else:
            # 标准损失模式：只返回标量
            def criterion_wrapper(logits, targets, aux_loss=None):
                # 标准损失，忽略aux_loss（如果有）
                return self.criterion(logits, targets)
        
        self.trainer = Trainer(
            model=self.model,
            optimizer=self.optimizer,
            criterion=criterion_wrapper,
            device=self.device,
            scheduler=self.scheduler,
            grad_clip=self.config.get('training.grad_clip', 1.0),
            log_interval=self.config.get('training.log_interval', 100),
            save_dir=self.config.get('training.save_dir', 'checkpoints'),
            max_checkpoints=self.config.get('training.max_checkpoints', 50),
            use_tensorboard=self.config.get('training.use_tensorboard', True),
            tensorboard_dir=self.config.get('training.tensorboard_dir', 'runs'),
            tokenizer=self.tokenizer  # 传入分词器用于保存翻译结果
        )
        
        print(f'  ✅ 训练器创建完成')
    
    def train(self):
        """开始训练"""
        if self.train_loader is None:
            print('⚠️  训练数据未加载，请先运行数据预处理')
            return
        
        num_epochs = self.config.get('training.num_epochs', 50)
        
        print(f'\n{"="*80}')
        print(f'开始训练 - {num_epochs} epochs')
        print(f'{"="*80}')
        
        self.trainer.train(
            train_loader=self.train_loader,
            num_epochs=num_epochs,
            eval_loader=self.val_loader
        )
    
    def evaluate(self):
        """评估模型"""
        if self.val_loader is None:
            print('⚠️  验证数据未加载')
            return
        
        print(f'\n{"="*80}')
        print('模型评估')
        print(f'{"="*80}')
        
        eval_stats = self.trainer.evaluate(self.val_loader)
        
        print(f'Loss: {eval_stats["loss"]:.4f}')
        print(f'TransLoss: {eval_stats["trans_loss"]:.4f}')
        print(f'AuxLoss: {eval_stats["aux_loss"]:.4f}')
        
        return eval_stats
    
    def save_config(self, output_path: str):
        """保存当前配置"""
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config.config, f, allow_unicode=True, default_flow_style=False)
        print(f'配置已保存到: {output_path}')


# 便捷函数
def create_task(config_path: str) -> TaskManager:
    """创建任务"""
    return TaskManager(config_path)


def list_available_tasks(tasks_dir: str = 'configs/tasks') -> list:
    """列出所有可用任务"""
    tasks_path = Path(tasks_dir)
    if not tasks_path.exists():
        return []
    
    tasks = []
    for config_file in tasks_path.glob('*.yaml'):
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
                tasks.append({
                    'name': config['task']['name'],
                    'description': config['task']['description'],
                    'file': str(config_file)
                })
        except:
            continue
    
    return tasks

