#!/usr/bin/env python3
"""
数据预处理脚本
将原始数据处理成训练所需格式，并保存词汇表
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.tokenizer import SimpleTokenizer
from data.preprocessor import DataPreprocessor


def main():
    parser = argparse.ArgumentParser(description='数据预处理')
    parser.add_argument('--src-file', type=str, required=True, help='源语言文件')
    parser.add_argument('--tgt-file', type=str, required=True, help='目标语言文件')
    parser.add_argument('--output-dir', type=str, default='dataset/processed', help='输出目录')
    parser.add_argument('--vocab-size', type=int, default=10000, help='词汇表大小')
    parser.add_argument('--max-len', type=int, default=128, help='最大序列长度')
    parser.add_argument('--min-len', type=int, default=1, help='最小序列长度')
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print('=' * 60)
    print('数据预处理')
    print('=' * 60)
    print(f'源文件: {args.src_file}')
    print(f'目标文件: {args.tgt_file}')
    print(f'输出目录: {args.output_dir}')
    print()
    
    # 读取数据
    print('读取数据...')
    with open(args.src_file, 'r', encoding='utf-8') as f:
        src_texts = [line.strip() for line in f if line.strip()]
    
    with open(args.tgt_file, 'r', encoding='utf-8') as f:
        tgt_texts = [line.strip() for line in f if line.strip()]
    
    if len(src_texts) != len(tgt_texts):
        print(f'⚠️ 警告: 源文件和目标文件行数不一致')
        print(f'  源文件: {len(src_texts)} 行')
        print(f'  目标文件: {len(tgt_texts)} 行')
        min_len = min(len(src_texts), len(tgt_texts))
        src_texts = src_texts[:min_len]
        tgt_texts = tgt_texts[:min_len]
    
    print(f'✅ 读取 {len(src_texts)} 条数据')
    print()
    
    # 数据清洗
    print('数据清洗...')
    preprocessor = DataPreprocessor(
        min_len=args.min_len,
        max_len=args.max_len
    )
    
    src_clean, tgt_clean = [], []
    for src, tgt in zip(src_texts, tgt_texts):
        src_processed = preprocessor.preprocess(src)
        tgt_processed = preprocessor.preprocess(tgt)
        
        if src_processed and tgt_processed:
            src_clean.append(src_processed)
            tgt_clean.append(tgt_processed)
    
    print(f'✅ 清洗后: {len(src_clean)} 条数据 (过滤掉 {len(src_texts) - len(src_clean)} 条)')
    print()
    
    # 构建词汇表
    print('构建词汇表...')
    all_texts = src_clean + tgt_clean
    tokenizer = SimpleTokenizer(max_vocab_size=args.vocab_size)
    tokenizer.build_vocab(all_texts)
    
    print(f'✅ 词汇表大小: {tokenizer.vocab_size}')
    print()
    
    # 保存处理后的数据
    print('保存数据...')
    
    # 保存文本
    src_output = output_dir / 'train.src'
    tgt_output = output_dir / 'train.tgt'
    
    with open(src_output, 'w', encoding='utf-8') as f:
        f.write('\n'.join(src_clean))
    
    with open(tgt_output, 'w', encoding='utf-8') as f:
        f.write('\n'.join(tgt_clean))
    
    print(f'✅ 源文件: {src_output}')
    print(f'✅ 目标文件: {tgt_output}')
    
    # 保存词汇表
    vocab_output = output_dir / 'vocab.json'
    tokenizer.save_vocab(str(vocab_output))
    print(f'✅ 词汇表: {vocab_output}')
    
    # 保存统计信息
    stats = {
        'total_pairs': len(src_clean),
        'vocab_size': tokenizer.vocab_size,
        'max_len': args.max_len,
        'min_len': args.min_len,
        'src_file': args.src_file,
        'tgt_file': args.tgt_file,
    }
    
    stats_output = output_dir / 'stats.json'
    with open(stats_output, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    print(f'✅ 统计信息: {stats_output}')
    print()
    
    # 显示示例
    print('=' * 60)
    print('数据示例（前3条）')
    print('=' * 60)
    for i in range(min(3, len(src_clean))):
        print(f'\n[{i+1}]')
        print(f'源: {src_clean[i]}')
        print(f'目标: {tgt_clean[i]}')
        print(f'源ID: {tokenizer.encode(src_clean[i])[:10]}...')
        print(f'目标ID: {tokenizer.encode(tgt_clean[i])[:10]}...')
    
    print()
    print('=' * 60)
    print('✅ 数据预处理完成')
    print('=' * 60)
    print()
    print('下一步：训练模型')
    print(f'  python scripts/train.py --vocab {vocab_output}')


if __name__ == '__main__':
    main()


