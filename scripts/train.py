#!/usr/bin/env python3
"""
统一训练入口
支持通过配置文件进行训练
"""

import argparse
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader
from torch.optim import Adam, AdamW

from utils.config import Config
from utils.device import get_device
from utils.registry import REGISTRY

from core.models import MoETransformer
from core.training import Trainer, LabelSmoothingLoss, MoELoss
from data.dataset import TranslationDataset, MultiTaskTranslationDataset, collate_fn
from data.tokenizer import SimpleTokenizer


def create_dummy_data():
    """创建虚拟数据用于演示"""
    ja_texts = ["こんにちは 世界", "今日 は いい 天気 です", "私 は 学生 です"] * 100
    zh_texts_from_ja = ["你好 世界", "今天 天气 很 好", "我 是 学生"] * 100
    en_texts = ["hello world", "today is a nice day", "i am a student"] * 100
    zh_texts_from_en = ["你好 世界", "今天 是 美好 的 一天", "我 是 一名 学生"] * 100
    return ja_texts, zh_texts_from_ja, en_texts, zh_texts_from_en


def main():
    parser = argparse.ArgumentParser(description='MoE Translation - 训练')
    parser.add_argument('--config', type=str, default='configs/model_config.yaml',
                        help='模型配置文件')
    parser.add_argument('--train-config', type=str, default='configs/training_config.yaml',
                        help='训练配置文件')
    parser.add_argument('--device', type=str, default=None,
                        help='设备 (cuda/cpu)')
    args = parser.parse_args()
    
    # 加载配置
    model_config = Config.from_file(args.config)
    train_config = Config.from_file(args.train_config)
    
    # 设置设备
    device_name = args.device or train_config.training.get('device', 'cuda')
    device = get_device(device_name, verbose=True)
    
    print('\n创建分词器...')
    ja_texts, zh_texts_from_ja, en_texts, zh_texts_from_en = create_dummy_data()
    all_texts = ja_texts + en_texts + zh_texts_from_ja + zh_texts_from_en
    
    tokenizer = SimpleTokenizer(max_vocab_size=model_config.model.src_vocab_size)
    tokenizer.build_vocab(all_texts)
    print(f'词汇表大小: {tokenizer.vocab_size}')
    
    # 创建数据集
    print('\n创建数据集...')
    ja2zh_dataset = TranslationDataset(
        ja_texts, zh_texts_from_ja, tokenizer, tokenizer,
        max_len=train_config.data.max_len
    )
    en2zh_dataset = TranslationDataset(
        en_texts, zh_texts_from_en, tokenizer, tokenizer,
        max_len=train_config.data.max_len
    )
    
    multi_task_dataset = MultiTaskTranslationDataset(
        datasets=[ja2zh_dataset, en2zh_dataset],
        task_ids=[0, 1],
        sampling_strategy=train_config.data.sampling_strategy
    )
    
    train_loader = DataLoader(
        multi_task_dataset,
        batch_size=train_config.data.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_fn(batch, pad_idx=tokenizer.pad_idx),
        num_workers=0
    )
    
    # 创建模型
    print('\n创建模型...')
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
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f'模型参数量: {num_params:,}')
    
    # 创建优化器
    optimizer = AdamW(
        model.parameters(),
        lr=float(train_config.optimizer.lr),
        betas=tuple(train_config.optimizer.betas),
        eps=float(train_config.optimizer.eps),
        weight_decay=float(train_config.optimizer.weight_decay)
    )
    
    # 创建损失函数
    translation_loss = LabelSmoothingLoss(
        num_classes=tokenizer.vocab_size,
        smoothing=train_config.loss.label_smoothing,
        ignore_index=tokenizer.pad_idx
    )
    criterion = MoELoss(
        translation_loss=translation_loss,
        aux_loss_weight=train_config.loss.aux_loss_weight
    )
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        scheduler=None,
        grad_clip=train_config.training.grad_clip,
        log_interval=train_config.training.log_interval,
        save_dir=train_config.training.save_dir,
        max_checkpoints=train_config.training.get('max_checkpoints', 3),
        use_tensorboard=train_config.training.get('use_tensorboard', True),
        tensorboard_dir=train_config.training.get('tensorboard_dir', './runs')
    )
    
    # 开始训练
    print('\n' + '='*60)
    print('开始训练...')
    print('='*60)
    
    trainer.train(
        train_loader=train_loader,
        num_epochs=train_config.training.num_epochs,
        eval_loader=None,
        save_every=train_config.training.save_every
    )
    
    print('\n训练完成！')


if __name__ == '__main__':
    main()


