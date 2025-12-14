#!/usr/bin/env python3
"""
改进的训练脚本 - 集成所有改进

改进点：
1. 支持验证集
2. Early Stopping
3. ReduceLROnPlateau学习率调度
4. 更好的检查点保存策略
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

from utils.config import Config
from utils.device import get_device
from data.tokenizer import SimpleTokenizer
from data.preprocessor import load_preprocessed_datasets
from core.models.transformer import MoETransformer
from core.training.trainer import Trainer
from core.training.loss import LabelSmoothingLoss, MoELoss
from core.training.early_stopping import EarlyStoppingWithWarmup


def collate_fn(batch, pad_idx):
    """整理batch数据"""
    src = torch.nn.utils.rnn.pad_sequence(
        [item['src'] for item in batch],
        batch_first=True,
        padding_value=pad_idx
    )
    tgt_input = torch.nn.utils.rnn.pad_sequence(
        [item['tgt_input'] for item in batch],
        batch_first=True,
        padding_value=pad_idx
    )
    tgt_output = torch.nn.utils.rnn.pad_sequence(
        [item['tgt_output'] for item in batch],
        batch_first=True,
        padding_value=pad_idx
    )
    task_ids = torch.stack([item['task_id'] for item in batch])
    
    return {
        'src': src,
        'tgt_input': tgt_input,
        'tgt_output': tgt_output,
        'task_ids': task_ids
    }


def main():
    parser = argparse.ArgumentParser(description='改进的训练脚本')
    
    # 配置文件
    parser.add_argument('--config', type=str, default='configs/model_config.yaml',
                        help='模型配置文件')
    parser.add_argument('--train-config', type=str, default='configs/training_config.yaml',
                        help='训练配置文件')
    
    # 数据路径
    parser.add_argument('--cache-dir', type=str, default='cache/preprocessed',
                        help='预处理缓存目录')
    parser.add_argument('--vocab-file', type=str, default='vocab/shared_vocab.json',
                        help='词汇表文件')
    
    # 训练参数
    parser.add_argument('--device', type=str, default=None,
                        help='设备 (cuda/cpu)')
    parser.add_argument('--languages', type=str, nargs='+', default=['ja', 'zh'],
                        help='训练语言')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='批次大小（覆盖配置文件）')
    parser.add_argument('--num-epochs', type=int, default=None,
                        help='训练轮数（覆盖配置文件）')
    parser.add_argument('--use-validation', action='store_true',
                        help='使用验证集')
    
    args = parser.parse_args()
    
    print('='*60)
    print('MoE Translation - 改进的训练脚本')
    print('='*60)
    print('改进点:')
    print('  ✅ 支持验证集')
    print('  ✅ Early Stopping')
    print('  ✅ ReduceLROnPlateau学习率调度')
    print('  ✅ 更好的检查点保存策略')
    print('='*60)
    
    # 加载配置
    model_config = Config(args.config)
    train_config = Config(args.train_config)
    
    # 设备
    device = get_device(args.device or train_config.training.get('device', 'cuda'), verbose=True)
    
    # 加载词汇表
    print(f'\n加载词汇表: {args.vocab_file}')
    tokenizer = SimpleTokenizer()
    tokenizer.load_vocab(args.vocab_file)
    vocab_size = len(tokenizer)
    pad_idx = tokenizer.pad_idx
    print(f'  词汇表大小: {vocab_size}')
    print(f'  PAD索引: {pad_idx}')
    
    # 加载训练数据
    print(f'\n加载训练数据: {args.cache_dir}')
    train_dataset = load_preprocessed_datasets(
        cache_dir=args.cache_dir,
        split='train',
        languages=args.languages
    )
    print(f'  训练集大小: {len(train_dataset)}')
    
    # 加载验证数据
    val_loader = None
    use_validation = args.use_validation or train_config.data.get('use_validation', False)
    
    if use_validation:
        print(f'\n加载验证数据: {args.cache_dir}')
        try:
            val_dataset = load_preprocessed_datasets(
                cache_dir=args.cache_dir,
                split='validation',
                languages=args.languages
            )
            print(f'  验证集大小: {len(val_dataset)}')
            
            batch_size = args.batch_size or train_config.data.get('batch_size', 32)
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=lambda batch: collate_fn(batch, pad_idx)
            )
        except Exception as e:
            print(f'  ⚠️  无法加载验证集: {e}')
            print(f'  继续仅使用训练集')
            use_validation = False
    
    # 创建DataLoader
    batch_size = args.batch_size or train_config.data.get('batch_size', 32)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_fn(batch, pad_idx)
    )
    
    print(f'\n数据加载器:')
    print(f'  批次大小: {batch_size}')
    print(f'  训练批次数: {len(train_loader)}')
    if val_loader:
        print(f'  验证批次数: {len(val_loader)}')
    
    # 创建模型
    print(f'\n初始化模型...')
    model = MoETransformer(
        vocab_size=vocab_size,
        d_model=model_config.model.d_model,
        num_heads=model_config.model.num_heads,
        num_encoder_layers=model_config.model.num_encoder_layers,
        num_decoder_layers=model_config.model.num_decoder_layers,
        d_ff=model_config.model.d_ff,
        num_experts=model_config.model.num_experts,
        expert_capacity=model_config.model.expert_capacity,
        dropout=model_config.model.dropout,
        max_seq_len=model_config.model.max_seq_len,
        num_tasks=model_config.model.num_tasks,
        pad_idx=pad_idx
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f'  模型参数量: {num_params:,}')
    
    # 优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.optimizer.lr,
        betas=train_config.optimizer.betas,
        eps=train_config.optimizer.eps,
        weight_decay=train_config.optimizer.weight_decay
    )
    
    # 学习率调度器
    scheduler_type = train_config.scheduler.get('type', 'warmup_cosine')
    
    if scheduler_type == 'ReduceLROnPlateau':
        print(f'\n学习率调度器: ReduceLROnPlateau')
        reduce_config = train_config.scheduler.get('reduce_lr', {})
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode=reduce_config.get('mode', 'min'),
            factor=reduce_config.get('factor', 0.5),
            patience=reduce_config.get('patience', 3),
            min_lr=reduce_config.get('min_lr', 1e-6),
            verbose=True
        )
        print(f'  模式: {reduce_config.get("mode", "min")}')
        print(f'  降低因子: {reduce_config.get("factor", 0.5)}')
        print(f'  容忍轮数: {reduce_config.get("patience", 3)}')
        print(f'  最小学习率: {reduce_config.get("min_lr", 1e-6)}')
    else:
        # 使用原有的CosineAnnealingLR
        from torch.optim.lr_scheduler import CosineAnnealingLR
        num_epochs = args.num_epochs or train_config.training.num_epochs
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=num_epochs,
            eta_min=1e-6
        )
        print(f'\n学习率调度器: CosineAnnealingLR')
    
    # Early Stopping
    early_stopping = None
    if use_validation:
        es_config = train_config.training.get('early_stopping', {})
        if es_config.get('enabled', False):
            early_stopping = EarlyStoppingWithWarmup(
                patience=es_config.get('patience', 5),
                min_delta=es_config.get('min_delta', 0.001),
                mode='min',
                verbose=True,
                warmup_epochs=es_config.get('warmup_epochs', 3)
            )
            print(f'\nEarly Stopping:')
            print(f'  启用: 是')
            print(f'  容忍轮数: {es_config.get("patience", 5)}')
            print(f'  最小改善: {es_config.get("min_delta", 0.001)}')
            print(f'  Warmup轮数: {es_config.get("warmup_epochs", 3)}')
    
    # 损失函数
    criterion = LabelSmoothingLoss(
        num_classes=vocab_size,
        smoothing=train_config.loss.label_smoothing,
        ignore_index=pad_idx
    )
    
    aux_criterion = MoELoss(
        aux_loss_weight=train_config.loss.aux_loss_weight
    )
    
    # 组合损失
    def combined_criterion(logits, targets, aux_loss):
        trans_loss = criterion(logits, targets)
        total_loss, aux_loss_val = aux_criterion(trans_loss, aux_loss)
        return total_loss, trans_loss, aux_loss_val
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=combined_criterion,
        device=device,
        scheduler=scheduler,
        grad_clip=train_config.training.get('grad_clip', 1.0),
        log_interval=train_config.training.get('log_interval', 100),
        save_dir=train_config.training.get('save_dir', 'checkpoints'),
        max_checkpoints=train_config.training.get('max_checkpoints', 50),
        use_tensorboard=train_config.training.get('use_tensorboard', True),
        tensorboard_dir=train_config.training.get('tensorboard_dir', 'runs')
    )
    
    # 开始训练
    num_epochs = args.num_epochs or train_config.training.num_epochs
    print(f'\n开始训练:')
    print(f'  总轮数: {num_epochs}')
    print(f'  使用验证集: {"是" if use_validation else "否"}')
    print(f'  Early Stopping: {"是" if early_stopping else "否"}')
    print('='*60)
    
    # 训练循环（带Early Stopping）
    if early_stopping and val_loader:
        for epoch in range(1, num_epochs + 1):
            trainer.epoch = epoch
            
            # 训练
            train_stats = trainer.train_epoch(train_loader, epoch)
            trainer.logger.info(
                f'Epoch {epoch} 训练完成: '
                f'Loss={train_stats["loss"]:.4f}, '
                f'TransLoss={train_stats["trans_loss"]:.4f}, '
                f'AuxLoss={train_stats["aux_loss"]:.4f}'
            )
            
            # 验证
            eval_stats = trainer.evaluate(val_loader)
            trainer.logger.info(
                f'Epoch {epoch} 验证结果: '
                f'Loss={eval_stats["loss"]:.4f}, '
                f'TransLoss={eval_stats["trans_loss"]:.4f}, '
                f'AuxLoss={eval_stats["aux_loss"]:.4f}'
            )
            
            # 更新学习率（ReduceLROnPlateau需要验证Loss）
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(eval_stats['loss'])
            else:
                scheduler.step()
            
            # 保存最佳模型
            if eval_stats['loss'] < trainer.best_loss:
                trainer.best_loss = eval_stats['loss']
                trainer.save_checkpoint('best_model.pt', keep_optimizer=True)
                trainer.logger.info(f'保存最佳模型，loss={trainer.best_loss:.4f}')
            
            # 保存epoch检查点
            trainer.save_checkpoint(f'checkpoint_epoch_{epoch}.pt', keep_optimizer=False)
            
            # TensorBoard记录
            if trainer.writer is not None:
                trainer.writer.add_scalar('Epoch/TrainLoss', train_stats['loss'], epoch)
                trainer.writer.add_scalar('Epoch/ValLoss', eval_stats['loss'], epoch)
                trainer.writer.add_scalar('Epoch/LearningRate', 
                                         optimizer.param_groups[0]['lr'], epoch)
            
            # Early Stopping检查
            if early_stopping(eval_stats['loss'], epoch):
                trainer.logger.info(f'Early Stopping触发，在第{epoch}轮停止训练')
                break
    else:
        # 原有训练逻辑（无验证集）
        trainer.train(
            train_loader=train_loader,
            num_epochs=num_epochs,
            eval_loader=val_loader
        )
    
    # 训练完成
    if trainer.writer is not None:
        trainer.writer.close()
    
    print('\n' + '='*60)
    print('训练完成！')
    print(f'最佳模型: checkpoints/best_model.pt')
    print(f'最佳Loss: {trainer.best_loss:.4f}')
    print('='*60)


if __name__ == '__main__':
    main()

