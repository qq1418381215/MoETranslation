#!/usr/bin/env python3
"""
创建小数据集用于快速测试

直接从原始文本数据采样并预处理，避免加载大的缓存文件
"""

import argparse
import pickle
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from data.tokenizer import SimpleTokenizer
from data.dataset import LANGUAGE_TOKENS, TASK_ID_MAP


def create_small_dataset_from_text(
    src_file,
    tgt_file,
    output_file,
    tokenizer,
    src_lang='ja',
    tgt_lang='en',
    sample_size=1000,
    max_len=128
):
    """
    直接从原始文本采样并预处理
    
    Args:
        src_file: 源语言文件
        tgt_file: 目标语言文件
        output_file: 输出缓存文件
        tokenizer: 分词器
        src_lang: 源语言代码
        tgt_lang: 目标语言代码
        sample_size: 采样大小
        max_len: 最大序列长度
    """
    print(f'\n从原始文本创建小数据集: {src_lang}→{tgt_lang}')
    print(f'  源文件: {src_file}')
    print(f'  目标文件: {tgt_file}')
    
    # 读取文本（只读取前N行以加速）
    print(f'  读取并采样 {sample_size} 条数据...')
    with open(src_file, 'r', encoding='utf-8') as f:
        src_lines = [line.strip() for line in f]
    
    with open(tgt_file, 'r', encoding='utf-8') as f:
        tgt_lines = [line.strip() for line in f]
    
    total_lines = min(len(src_lines), len(tgt_lines))
    print(f'  原始数据: {total_lines:,} 条')
    
    # 随机采样
    if total_lines > sample_size:
        indices = random.sample(range(total_lines), sample_size)
        src_texts = [src_lines[i] for i in indices]
        tgt_texts = [tgt_lines[i] for i in indices]
    else:
        src_texts = src_lines
        tgt_texts = tgt_lines
    
    print(f'  采样数据: {len(src_texts):,} 条')
    
    # 预处理
    print(f'  预处理数据...')
    task_key = f"{src_lang}2{tgt_lang}"
    task_id = TASK_ID_MAP.get(task_key, 0)
    lang_token = LANGUAGE_TOKENS.get(src_lang, '<unk>')
    
    processed_data = []
    for src_text, tgt_text in zip(src_texts, tgt_texts):
        # 添加语言标识
        src_text_with_lang = f"{lang_token} {src_text}"
        
        # Tokenize
        src_ids = tokenizer.encode(src_text_with_lang, add_bos=True, add_eos=True)
        tgt_ids = tokenizer.encode(tgt_text, add_bos=True, add_eos=True)
        
        # 截断
        src_ids = src_ids[:max_len]
        tgt_ids = tgt_ids[:max_len]
        
        # Decoder输入/输出
        tgt_input = tgt_ids[:-1]
        tgt_output = tgt_ids[1:]
        
        processed_data.append({
            'src': torch.tensor(src_ids, dtype=torch.long),
            'tgt_input': torch.tensor(tgt_input, dtype=torch.long),
            'tgt_output': torch.tensor(tgt_output, dtype=torch.long),
            'src_len': len(src_ids),
            'tgt_len': len(tgt_input),
            'task_id': torch.tensor(task_id, dtype=torch.long),
            'src_lang': src_lang,
            'tgt_lang': tgt_lang
        })
    
    # 保存
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'wb') as f:
        pickle.dump(processed_data, f)
    
    # 保存元数据
    meta = {
        'src_lang': src_lang,
        'tgt_lang': tgt_lang,
        'task_id': task_id,
        'num_samples': len(processed_data),
        'max_len': max_len,
        'src_file': str(src_file),
        'tgt_file': str(tgt_file),
        'sampled_from_text': True
    }
    
    meta_file = output_path.with_suffix('.meta.json')
    with open(meta_file, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    
    file_size = output_path.stat().st_size / (1024 ** 2)
    print(f'  ✅ 保存到: {output_path} ({file_size:.1f} MB)')


def main():
    parser = argparse.ArgumentParser(description='创建小数据集用于测试')
    parser.add_argument('--data-dir', type=str, default='dataset',
                        help='原始数据目录')
    parser.add_argument('--output-dir', type=str, default='cache/small_test',
                        help='输出目录')
    parser.add_argument('--vocab-file', type=str, default='vocab/shared_vocab.json',
                        help='词汇表文件')
    parser.add_argument('--sample-size', type=int, default=1000,
                        help='每个数据集的采样大小')
    parser.add_argument('--languages', type=str, nargs='+', default=['ja', 'zh'],
                        help='要处理的语言')
    parser.add_argument('--max-len', type=int, default=128,
                        help='最大序列长度')
    
    args = parser.parse_args()
    
    print('='*60)
    print('创建小数据集用于测试（从原始文本）')
    print('='*60)
    print(f'数据目录: {args.data_dir}')
    print(f'输出目录: {args.output_dir}')
    print(f'词汇表: {args.vocab_file}')
    print(f'采样大小: {args.sample_size}')
    print(f'语言: {args.languages}')
    
    # 加载词汇表
    print(f'\n加载词汇表...')
    vocab_path = Path(args.vocab_file)
    if not vocab_path.exists():
        print(f'❌ 词汇表不存在: {args.vocab_file}')
        print(f'请先运行: python scripts/preprocess_data.py --all')
        return
    
    tokenizer = SimpleTokenizer(vocab_file=str(vocab_path))
    print(f'✅ 词汇表大小: {tokenizer.vocab_size}')
    
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    
    # 处理每个语言
    cache_files = {}
    total_samples = 0
    
    for lang in args.languages:
        # 查找数据目录
        possible_dirs = [
            data_dir / f'opus100_en_{lang}',
            data_dir / f'opus100_{lang}_en',
        ]
        
        lang_dir = None
        for d in possible_dirs:
            if d.exists():
                lang_dir = d
                break
        
        if lang_dir is None:
            print(f'\n⚠️ 跳过 {lang}: 未找到数据目录')
            continue
        
        # 处理训练数据
        src_file = lang_dir / f'train.{lang}'
        tgt_file = lang_dir / 'train.en'
        
        if not src_file.exists() or not tgt_file.exists():
            print(f'\n⚠️ 跳过 {lang}: 文件不存在')
            continue
        
        output_file = output_dir / f'{lang}2en_train.pkl'
        
        create_small_dataset_from_text(
            src_file=src_file,
            tgt_file=tgt_file,
            output_file=output_file,
            tokenizer=tokenizer,
            src_lang=lang,
            tgt_lang='en',
            sample_size=args.sample_size,
            max_len=args.max_len
        )
        
        cache_files[f'{lang}2en_train'] = str(output_file)
        total_samples += args.sample_size
    
    # 保存缓存索引
    index_file = output_dir / 'cache_index.json'
    with open(index_file, 'w', encoding='utf-8') as f:
        json.dump(cache_files, f, indent=2, ensure_ascii=False)
    
    print('\n' + '='*60)
    print('✅ 小数据集创建完成')
    print('='*60)
    print(f'缓存索引: {index_file}')
    print(f'总样本数: {total_samples:,}')
    print()
    print('快速测试训练（交互式）:')
    print(f'  srun -G 1 -N 1 python scripts/train_with_cache.py \\')
    print(f'      --cache-dir {args.output_dir} \\')
    print(f'      --num-epochs 5')
    print()
    print('或提交测试作业:')
    print(f'  sbatch scripts/test_train_quick.sh')


if __name__ == '__main__':
    main()

