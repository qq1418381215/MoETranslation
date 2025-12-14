#!/usr/bin/env python3
"""
数据预处理脚本 - 支持训练/验证集分割

将原始数据预处理并分割为训练集和验证集
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.tokenizer import SimpleTokenizer
from data.preprocessor import preprocess_language_pair
from data.dataset import LANGUAGE_TOKENS, TASK_ID_MAP


def main():
    parser = argparse.ArgumentParser(description='预处理数据（带验证集分割）')
    parser.add_argument('--dataset-dir', type=str, default='dataset',
                        help='数据集根目录')
    parser.add_argument('--output-dir', type=str, default='cache/preprocessed_with_val',
                        help='输出目录')
    parser.add_argument('--vocab-file', type=str, default='vocab/shared_vocab.json',
                        help='词汇表文件')
    parser.add_argument('--val-ratio', type=float, default=None,
                        help='验证集比例（0-1），例如0.1表示10%')
    parser.add_argument('--val-size', type=int, default=2000,
                        help='验证集固定数量（默认2000条）')
    parser.add_argument('--max-len', type=int, default=128,
                        help='最大序列长度')
    parser.add_argument('--languages', type=str, nargs='+', default=['ja', 'zh'],
                        help='要处理的语言')
    
    args = parser.parse_args()
    
    print('='*60)
    print('数据预处理 - 带验证集分割')
    print('='*60)
    print(f'数据集目录: {args.dataset_dir}')
    print(f'输出目录: {args.output_dir}')
    if args.val_ratio is not None:
        print(f'验证集比例: {args.val_ratio * 100:.1f}%')
    else:
        print(f'验证集数量: {args.val_size} 条')
    print(f'最大序列长度: {args.max_len}')
    print(f'语言: {args.languages}')
    print('='*60)
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载词汇表
    print(f'\n加载词汇表: {args.vocab_file}')
    tokenizer = SimpleTokenizer(vocab_file=args.vocab_file)
    print(f'  词汇表大小: {tokenizer.vocab_size}')
    
    # 处理每个语言对
    # 兼容两种目录结构：
    # 1. dataset/cleaned/zh2en/train.zh  (清洗后的数据)
    # 2. dataset/opus100_en_zh/train.zh  (原始数据)
    
    for lang in args.languages:
        # 尝试方式1：直接在dataset_dir下查找
        src_file = Path(args.dataset_dir) / f'train.{lang}'
        tgt_file = Path(args.dataset_dir) / 'train.en'
        
        # 如果不存在，尝试方式2：在子目录中查找
        if not src_file.exists() or not tgt_file.exists():
            dataset_mapping = {
                'ja': 'opus100_en_ja',
                'zh': 'opus100_en_zh'
            }
            if lang in dataset_mapping:
                dataset_name = dataset_mapping[lang]
                src_file = Path(args.dataset_dir) / dataset_name / f'train.{lang}'
                tgt_file = Path(args.dataset_dir) / dataset_name / 'train.en'
        
        if not src_file.exists() or not tgt_file.exists():
            print(f'\n⚠️  跳过 {lang}2en: 文件不存在')
            print(f'     源文件: {src_file}')
            print(f'     目标文件: {tgt_file}')
            continue
        
        print(f'\n处理 {lang}2en...')
        print(f'  源文件: {src_file}')
        print(f'  目标文件: {tgt_file}')
        
        # 预处理并分割
        output_file = output_dir / f'{lang}2en_train.pkl'  # 这个参数会被忽略
        
        train_file, val_file = preprocess_language_pair(
            src_file=str(src_file),
            tgt_file=str(tgt_file),
            src_tokenizer=tokenizer,
            tgt_tokenizer=tokenizer,
            output_file=str(output_file),
            src_lang=lang,
            tgt_lang='en',
            max_len=args.max_len,
            add_lang_token=True,
            show_progress=True,
            val_ratio=args.val_ratio if args.val_ratio is not None else 0.0,
            val_size=args.val_size if args.val_ratio is None else None,
            output_dir=str(output_dir)
        )
    
    print('\n' + '='*60)
    print('预处理完成！')
    print(f'输出目录: {output_dir}')
    print('\n生成的文件:')
    for file in sorted(output_dir.glob('*.pkl')):
        size_mb = file.stat().st_size / (1024 * 1024)
        print(f'  {file.name} ({size_mb:.1f} MB)')
    print('='*60)
    
    print('\n下一步：使用改进的训练脚本')
    print('  python scripts/train_improved.py \\')
    print(f'      --cache-dir {output_dir} \\')
    print('      --use-validation')


if __name__ == '__main__':
    main()

