#!/usr/bin/env python3
"""
组件测试脚本 - 测试各个核心组件是否正常工作

运行方式：
    python tests/test_components.py
    python tests/test_components.py --component tokenizer
    python tests/test_components.py --component model
    python tests/test_components.py --component trainer
    python tests/test_components.py --component task_manager
"""

import sys
import argparse
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from data.tokenizer import SimpleTokenizer
from core.models.transformer import MoETransformer
from core.training.loss import LabelSmoothingLoss
from core.training.trainer import Trainer
from framework.task_manager import TaskManager
from utils.device import get_device


def test_tokenizer():
    """测试分词器"""
    print("\n" + "="*60)
    print("测试分词器")
    print("="*60)
    
    try:
        # 测试加载词汇表
        vocab_path = 'vocab/zh2en_vocab.json'
        if not Path(vocab_path).exists():
            print(f"❌ 词汇表文件不存在: {vocab_path}")
            return False
        
        tokenizer = SimpleTokenizer()
        tokenizer.load_vocab(vocab_path)
        print(f"✅ 词汇表加载成功: {tokenizer.vocab_size} 个词")
        
        # 测试编码和解码
        text = "你好世界"
        ids = tokenizer.encode(text, add_bos=True, add_eos=True)
        decoded = tokenizer.decode(ids, skip_special_tokens=True)
        print(f"✅ 编码/解码测试: '{text}' -> {ids[:5]}... -> '{decoded}'")
        
        # 测试属性
        assert hasattr(tokenizer, 'pad_idx'), "缺少 pad_idx 属性"
        assert hasattr(tokenizer, 'bos_idx'), "缺少 bos_idx 属性"
        assert hasattr(tokenizer, 'eos_idx'), "缺少 eos_idx 属性"
        print(f"✅ 属性检查通过: pad_idx={tokenizer.pad_idx}, bos_idx={tokenizer.bos_idx}, eos_idx={tokenizer.eos_idx}")
        
        return True
    except Exception as e:
        print(f"❌ 分词器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model():
    """测试模型"""
    print("\n" + "="*60)
    print("测试模型")
    print("="*60)
    
    try:
        device = get_device('cuda' if torch.cuda.is_available() else 'cpu', verbose=False)
        vocab_size = 1000  # 小词汇表用于测试
        
        # 创建模型
        model = MoETransformer(
            src_vocab_size=vocab_size,
            tgt_vocab_size=vocab_size,
            d_model=128,
            num_encoder_layers=2,
            num_decoder_layers=2,
            num_heads=4,
            d_ff=512,
            pad_idx=0
        ).to(device)
        
        print(f"✅ 模型创建成功")
        num_params = sum(p.numel() for p in model.parameters())
        print(f"   参数量: {num_params:,}")
        
        # 测试前向传播
        batch_size = 2
        src_len = 10
        tgt_len = 8
        
        src = torch.randint(1, vocab_size, (batch_size, src_len)).to(device)
        tgt = torch.randint(1, vocab_size, (batch_size, tgt_len)).to(device)
        
        logits, aux_loss = model(src, tgt)
        print(f"✅ 前向传播成功")
        print(f"   logits shape: {logits.shape} (期望: [{batch_size}, {tgt_len}, {vocab_size}])")
        print(f"   aux_loss: {aux_loss}")
        
        assert logits.shape == (batch_size, tgt_len, vocab_size), f"logits形状错误: {logits.shape}"
        
        # 测试生成
        generated = model.generate(src, max_len=20, bos_idx=1, eos_idx=2)
        print(f"✅ 生成测试成功")
        print(f"   generated shape: {generated.shape}")
        
        return True
    except Exception as e:
        print(f"❌ 模型测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_loss():
    """测试损失函数"""
    print("\n" + "="*60)
    print("测试损失函数")
    print("="*60)
    
    try:
        vocab_size = 1000
        criterion = LabelSmoothingLoss(
            num_classes=vocab_size,
            smoothing=0.1,
            ignore_index=0
        )
        print(f"✅ 损失函数创建成功")
        
        # 测试损失计算
        batch_size = 2
        seq_len = 10
        logits = torch.randn(batch_size, seq_len, vocab_size)
        targets = torch.randint(1, vocab_size, (batch_size, seq_len))
        
        loss = criterion(logits, targets)
        print(f"✅ 损失计算成功: {loss.item():.4f}")
        
        assert loss.item() > 0, "损失应该大于0"
        # 损失值本身是标量，不需要梯度，但应该可以反向传播
        assert isinstance(loss, torch.Tensor), "损失应该是tensor"
        
        return True
    except Exception as e:
        print(f"❌ 损失函数测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_trainer_basic():
    """测试训练器基础功能"""
    print("\n" + "="*60)
    print("测试训练器基础功能")
    print("="*60)
    
    try:
        device = get_device('cuda' if torch.cuda.is_available() else 'cpu', verbose=False)
        vocab_size = 100
        
        # 创建小模型
        model = MoETransformer(
            src_vocab_size=vocab_size,
            tgt_vocab_size=vocab_size,
            d_model=64,
            num_encoder_layers=1,
            num_decoder_layers=1,
            num_heads=2,
            d_ff=256,
            pad_idx=0
        ).to(device)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        criterion = LabelSmoothingLoss(num_classes=vocab_size, ignore_index=0)
        
        # 创建简单的损失函数包装器
        def criterion_wrapper(logits, targets, aux_loss=None):
            return criterion(logits, targets)
        
        # 创建调度器（测试ReduceLROnPlateau）
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=2
        )
        
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=criterion_wrapper,
            device=device,
            scheduler=scheduler,
            log_interval=10,
            use_tensorboard=False
        )
        
        print(f"✅ 训练器创建成功")
        
        # 创建虚拟数据
        from torch.utils.data import Dataset, DataLoader
        
        class DummyDataset(Dataset):
            def __init__(self, size=10):
                self.size = size
            
            def __len__(self):
                return self.size
            
            def __getitem__(self, idx):
                return {
                    'src': torch.randint(1, vocab_size, (8,)),
                    'tgt_input': torch.randint(1, vocab_size, (6,)),
                    'tgt_output': torch.randint(1, vocab_size, (6,)),
                    'task_ids': torch.tensor(0)
                }
        
        def collate_fn(batch):
            src = torch.nn.utils.rnn.pad_sequence(
                [item['src'] for item in batch], batch_first=True, padding_value=0
            )
            tgt_input = torch.nn.utils.rnn.pad_sequence(
                [item['tgt_input'] for item in batch], batch_first=True, padding_value=0
            )
            tgt_output = torch.nn.utils.rnn.pad_sequence(
                [item['tgt_output'] for item in batch], batch_first=True, padding_value=0
            )
            task_ids = torch.stack([item['task_ids'] for item in batch])
            return {
                'src': src,
                'tgt_input': tgt_input,
                'tgt_output': tgt_output,
                'task_ids': task_ids
            }
        
        dataset = DummyDataset(size=20)
        loader = DataLoader(dataset, batch_size=2, collate_fn=collate_fn)
        
        # 测试训练一个epoch
        print("   测试训练一个epoch...")
        stats = trainer.train_epoch(loader, epoch=1)
        print(f"✅ 训练epoch成功")
        print(f"   Loss: {stats['loss']:.4f}")
        print(f"   TransLoss: {stats['trans_loss']:.4f}")
        
        # 测试评估
        print("   测试评估...")
        eval_stats = trainer.evaluate(loader)
        print(f"✅ 评估成功")
        print(f"   Eval Loss: {eval_stats['loss']:.4f}")
        
        # 测试调度器（ReduceLROnPlateau需要metrics）
        print("   测试调度器...")
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(eval_stats['loss'])
            print(f"✅ ReduceLROnPlateau调度器测试成功")
        else:
            scheduler.step()
            print(f"✅ 调度器测试成功")
        
        return True
    except Exception as e:
        print(f"❌ 训练器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_task_manager():
    """测试任务管理器"""
    print("\n" + "="*60)
    print("测试任务管理器")
    print("="*60)
    
    try:
        config_path = 'configs/tasks/zh2en_large.yaml'
        if not Path(config_path).exists():
            print(f"❌ 配置文件不存在: {config_path}")
            return False
        
        # 创建任务管理器
        manager = TaskManager(config_path)
        print(f"✅ 任务管理器创建成功: {manager.task_name}")
        
        # 测试setup（但不实际加载大数据）
        print("   测试组件设置...")
        
        # 只测试部分组件，避免加载大数据
        manager._setup_device()
        print("   ✅ 设备设置成功")
        
        manager._setup_tokenizer()
        print("   ✅ 分词器设置成功")
        
        manager._setup_model()
        print("   ✅ 模型设置成功")
        
        manager._setup_optimizer()
        print("   ✅ 优化器设置成功")
        
        manager._setup_scheduler()
        print("   ✅ 调度器设置成功")
        
        manager._setup_criterion()
        print("   ✅ 损失函数设置成功")
        
        manager._setup_trainer()
        print("   ✅ 训练器设置成功")
        
        # 测试损失函数包装器
        print("   测试损失函数包装器...")
        test_logits = torch.randn(2, 10, manager.tokenizer.vocab_size)
        test_targets = torch.randint(1, manager.tokenizer.vocab_size, (2, 10))
        
        # 测试2参数调用（标准损失）
        loss = manager.trainer.criterion(test_logits, test_targets)
        if isinstance(loss, tuple):
            print(f"   ⚠️  警告: 标准损失返回了元组，应该是标量")
            return False
        print(f"   ✅ 标准损失调用成功: {loss.item():.4f}")
        
        # 测试3参数调用（MoE损失，即使不是MoE也应该能处理）
        try:
            loss_tuple = manager.trainer.criterion(test_logits, test_targets, torch.tensor(0.0))
            if isinstance(loss_tuple, tuple):
                print(f"   ✅ MoE损失调用成功（返回元组）")
            else:
                print(f"   ✅ MoE损失调用成功（返回标量，这是正常的）")
        except Exception as e:
            print(f"   ⚠️  MoE损失调用失败（可能不支持）: {e}")
        
        return True
    except Exception as e:
        print(f"❌ 任务管理器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description='测试各个组件')
    parser.add_argument('--component', type=str, default='all',
                        choices=['all', 'tokenizer', 'model', 'loss', 'trainer', 'task_manager'],
                        help='要测试的组件')
    
    args = parser.parse_args()
    
    results = {}
    
    if args.component == 'all' or args.component == 'tokenizer':
        results['tokenizer'] = test_tokenizer()
    
    if args.component == 'all' or args.component == 'model':
        results['model'] = test_model()
    
    if args.component == 'all' or args.component == 'loss':
        results['loss'] = test_loss()
    
    if args.component == 'all' or args.component == 'trainer':
        results['trainer'] = test_trainer_basic()
    
    if args.component == 'all' or args.component == 'task_manager':
        results['task_manager'] = test_task_manager()
    
    # 总结
    print("\n" + "="*60)
    print("测试总结")
    print("="*60)
    for component, passed in results.items():
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"{component:20s}: {status}")
    
    all_passed = all(results.values())
    if all_passed:
        print("\n🎉 所有测试通过！")
        return 0
    else:
        print("\n⚠️  部分测试失败，请检查上述错误信息")
        return 1


if __name__ == '__main__':
    sys.exit(main())

