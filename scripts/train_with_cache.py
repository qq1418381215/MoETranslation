#!/usr/bin/env python3
"""
使用预处理缓存数据的训练脚本
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader

from utils.config import Config
from utils.device import get_device
from data.tokenizer import SimpleTokenizer
from data.preprocessor import load_preprocessed_datasets
from core.models.transformer import MoETransformer
from core.training.trainer import Trainer
from core.training.loss import LabelSmoothingLoss, MoELoss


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
    parser = argparse.ArgumentParser(description='使用预处理数据训练')
    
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
    
    args = parser.parse_args()
    
    print('='*60)
    print('MoE Translation - 使用预处理数据训练')
    print('='*60)
    print(f'缓存目录: {args.cache_dir}')
    print(f'词汇表: {args.vocab_file}')
    print(f'语言: {args.languages}')
    
    # 加载配置
    model_config = Config.from_file(args.config)
    train_config = Config.from_file(args.train_config)
    
    # 覆盖参数
    if args.batch_size:
        train_config.data.batch_size = args.batch_size
    if args.num_epochs:
        train_config.training.num_epochs = args.num_epochs
    
    # 设置设备
    device_name = args.device or train_config.training.get('device', 'cuda')
    device = get_device(device_name, verbose=True)
    
    # 加载词汇表
    print(f'\n加载词汇表: {args.vocab_file}')
    vocab_path = Path(args.vocab_file)
    if not vocab_path.exists():
        print(f'❌ 词汇表文件不存在: {args.vocab_file}')
        print(f'\n请先运行数据预处理:')
        print(f'  python scripts/preprocess_data.py --all')
        return
    
    tokenizer = SimpleTokenizer(vocab_file=str(vocab_path))
    print(f'✅ 词汇表大小: {tokenizer.vocab_size}')
    
    # 加载预处理的数据集
    print(f'\n加载预处理数据...')
    train_dataset = load_preprocessed_datasets(
        cache_dir=args.cache_dir,
        split='train',
        languages=args.languages,
        sampling_strategy=train_config.data.get('sampling_strategy', 'proportional')
    )
    print(f'✅ 训练数据: {len(train_dataset):,} 样本')
    
    # 显示任务统计
    stats = train_dataset.get_task_statistics()
    print(f'\n任务统计:')
    for name, info in stats.items():
        print(f'  {name:10s}: {info["size"]:8,d} 样本 (task_id={info["task_id"]}, '
              f'采样概率={info["sampling_prob"]:.4f})')
    
    # 创建DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config.data.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_fn(batch, pad_idx=tokenizer.pad_idx),
        num_workers=4,  # 使用多进程加载
        pin_memory=True if device.type == 'cuda' else False
    )
    
    print(f'✅ DataLoader: {len(train_loader)} batches')
    
    # 创建模型
    print(f'\n创建模型...')
    model = MoETransformer(
        src_vocab_size=tokenizer.vocab_size,
        tgt_vocab_size=tokenizer.vocab_size,
        d_model=model_config.model.d_model,
        num_encoder_layers=model_config.model.num_encoder_layers,
        num_decoder_layers=model_config.model.num_decoder_layers,
        num_heads=model_config.model.num_heads,
        d_ff=model_config.model.d_ff,
        dropout=model_config.model.dropout,
        max_seq_len=model_config.model.max_seq_len,
        pad_idx=tokenizer.pad_idx,
        attention_config=model_config.attention.to_dict(),
        encoder_feedforward_config=model_config.encoder_feedforward.to_dict(),
        decoder_feedforward_config=model_config.decoder_feedforward.to_dict(),
        norm_config=model_config.norm.to_dict(),
        pre_norm=model_config.model.pre_norm
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'✅ 模型参数量: {num_params:,}')
    
    # 创建优化器
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_config.optimizer.lr,
        betas=(train_config.optimizer.get('beta1', 0.9), 
               train_config.optimizer.get('beta2', 0.999)),
        weight_decay=train_config.optimizer.get('weight_decay', 0.0)
    )
    
    # 创建学习率调度器
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=train_config.training.num_epochs,
        eta_min=train_config.optimizer.get('min_lr', 1e-6)
    )
    
    # 创建损失函数
    trans_loss_fn = LabelSmoothingLoss(
        num_classes=tokenizer.vocab_size,
        smoothing=train_config.loss.label_smoothing,
        ignore_index=tokenizer.pad_idx
    )
    
    criterion = MoELoss(
        translation_loss=trans_loss_fn,
        aux_loss_weight=train_config.loss.aux_loss_weight
    )
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        scheduler=scheduler,
        grad_clip=train_config.training.get('grad_clip', 1.0),
        log_interval=train_config.training.get('log_interval', 100),
        save_dir=train_config.training.get('save_dir', 'checkpoints'),
        max_checkpoints=train_config.training.get('max_checkpoints', 3)
    )
    
    # 开始训练
    print('\n' + '='*60)
    print('开始训练...')
    print('='*60)
    trainer.train(
        train_loader=train_loader,
        num_epochs=train_config.training.num_epochs,
        start_epoch=train_config.training.get('start_epoch', 1)
    )
    
    print('\n✅ 训练完成!')


if __name__ == '__main__':
    main()

