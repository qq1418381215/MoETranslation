#!/usr/bin/env python3
"""
在测试集上评估模型并生成翻译样例
"""

import argparse
import sys
from pathlib import Path
import random
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.device import get_device
from data.tokenizer import SimpleTokenizer
from data.preprocessor import load_preprocessed_datasets
from core.models.transformer import MoETransformer


def translate_batch(model, tokenizer, batch, device, max_len=100):
    """批量翻译"""
    model.eval()
    
    src = batch['src'].to(device)
    task_ids = batch['task_ids'].to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            src,
            max_len=max_len,
            task_ids=task_ids,
            bos_idx=tokenizer.bos_idx,
            eos_idx=tokenizer.eos_idx
        )
    
    translations = []
    for output in outputs:
        output_ids = output.cpu().tolist()
        translation = tokenizer.decode(output_ids, skip_special_tokens=True)
        translations.append(translation)
    
    return translations


def collate_fn(batch, pad_idx):
    """整理batch数据"""
    src = torch.nn.utils.rnn.pad_sequence(
        [item['src'] for item in batch],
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
        'tgt_output': tgt_output,
        'task_ids': task_ids
    }


def decode_tokens(tokenizer, token_ids):
    """解码token ids为文本"""
    if isinstance(token_ids, torch.Tensor):
        token_ids = token_ids.cpu().tolist()
    return tokenizer.decode(token_ids, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description='在测试集上评估模型')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pt',
                        help='模型检查点')
    parser.add_argument('--config', type=str, default='configs/model_config.yaml',
                        help='模型配置文件')
    parser.add_argument('--vocab-file', type=str, default='vocab/shared_vocab.json',
                        help='词汇表文件')
    parser.add_argument('--test-data', type=str, default='cache/small_test',
                        help='测试数据目录')
    parser.add_argument('--num-samples', type=int, default=20,
                        help='显示的样例数量')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='批次大小')
    parser.add_argument('--output-file', type=str, default='test_results.txt',
                        help='输出文件')
    parser.add_argument('--languages', type=str, nargs='+', default=['ja', 'zh'],
                        help='测试语言')
    
    args = parser.parse_args()
    
    print('='*60)
    print('模型评估 - 测试集翻译')
    print('='*60)
    
    # 设备
    device = get_device('cuda', verbose=True)
    
    # 加载词汇表
    print(f'\n加载词汇表: {args.vocab_file}')
    tokenizer = SimpleTokenizer()
    tokenizer.load_vocab(args.vocab_file)
    vocab_size = tokenizer.vocab_size
    pad_idx = tokenizer.pad_idx
    print(f'  词汇表大小: {vocab_size}')
    
    # 加载模型配置
    print(f'\n加载模型配置: {args.config}')
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 创建模型（使用与训练脚本相同的方式）
    print(f'加载模型: {args.checkpoint}')
    
    model = MoETransformer(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        d_model=config['model']['d_model'],
        num_encoder_layers=config['model']['num_encoder_layers'],
        num_decoder_layers=config['model']['num_decoder_layers'],
        num_heads=config['model']['num_heads'],
        d_ff=config['model']['d_ff'],
        dropout=config['model']['dropout'],
        max_seq_len=config['model']['max_seq_len'],
        pad_idx=pad_idx,
        attention_config=config['attention'],
        encoder_feedforward_config=config['encoder_feedforward'],
        decoder_feedforward_config=config['decoder_feedforward'],
        norm_config=config['norm'],
        pre_norm=config['model']['pre_norm']
    ).to(device)
    
    # 加载检查点
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print('  模型加载完成')
    
    # 加载测试数据
    print(f'\n加载测试数据: {args.test_data}')
    test_dataset = load_preprocessed_datasets(
        cache_dir=args.test_data,
        split='train',  # 小测试集保存为train
        languages=args.languages
    )
    print(f'  测试集大小: {len(test_dataset)}')
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_fn(batch, pad_idx)
    )
    
    # 批量翻译
    print(f'\n开始批量翻译...')
    all_sources = []
    all_references = []
    all_predictions = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc='翻译'):
            # 解码源文本
            for src_ids in batch['src']:
                src_text = decode_tokens(tokenizer, src_ids)
                all_sources.append(src_text)
            
            # 解码参考翻译
            for tgt_ids in batch['tgt_output']:
                ref_text = decode_tokens(tokenizer, tgt_ids)
                all_references.append(ref_text)
            
            # 模型翻译
            predictions = translate_batch(model, tokenizer, batch, device)
            all_predictions.extend(predictions)
    
    print(f'  完成！共翻译 {len(all_predictions)} 条')
    
    # 保存结果
    print(f'\n保存结果到: {args.output_file}')
    with open(args.output_file, 'w', encoding='utf-8') as f:
        f.write('='*80 + '\n')
        f.write('模型评估结果 - 测试集翻译\n')
        f.write('='*80 + '\n')
        f.write(f'模型: {args.checkpoint}\n')
        f.write(f'测试集: {args.test_data}\n')
        f.write(f'样本数: {len(all_predictions)}\n')
        f.write('='*80 + '\n\n')
        
        for i, (src, ref, pred) in enumerate(zip(all_sources, all_references, all_predictions)):
            f.write(f'样例 {i+1}:\n')
            f.write(f'  源文本: {src}\n')
            f.write(f'  参考译文: {ref}\n')
            f.write(f'  模型译文: {pred}\n')
            f.write('\n')
    
    # 显示部分样例
    print('\n' + '='*60)
    print(f'翻译样例（随机{args.num_samples}条）')
    print('='*60)
    
    # 随机选择样例
    indices = random.sample(range(len(all_sources)), min(args.num_samples, len(all_sources)))
    
    for idx in indices:
        src = all_sources[idx]
        ref = all_references[idx]
        pred = all_predictions[idx]
        
        print(f'\n样例 {idx+1}:')
        print(f'  源文本: {src}')
        print(f'  参考译文: {ref}')
        print(f'  模型译文: {pred}')
        
        # 简单评价
        if pred == ref:
            print('  评价: ✅ 完全正确')
        elif pred and len(pred) > 0:
            print('  评价: ⚠️  部分翻译')
        else:
            print('  评价: ❌ 翻译失败')
    
    print('\n' + '='*60)
    print(f'完整结果已保存到: {args.output_file}')
    print('='*60)


if __name__ == '__main__':
    main()

