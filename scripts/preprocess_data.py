#!/usr/bin/env python3
"""
完整数据预处理脚本
将OPUS100数据集预处理并缓存，避免训练时重复处理

功能：
1. 构建共享词汇表
2. 预处理并缓存所有数据（train/validation/test）
3. 支持多语言数据集
4. 生成统计信息

使用：
    python scripts/preprocess_data.py --all
    python scripts/preprocess_data.py --languages ja zh --splits train validation
"""

import argparse
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.tokenizer import SimpleTokenizer, LANGUAGE_TOKENS
from data.preprocessor import preprocess_language_pair, MultiPreprocessedDataset
from tqdm import tqdm
import json


def build_shared_vocab(data_dir, languages, vocab_size=50000, sample_size=100000):
    """
    构建共享词汇表
    
    Args:
        data_dir: 数据目录
        languages: 语言列表
        vocab_size: 词汇表大小
        sample_size: 采样大小（用于加速）
    """
    print('\n' + '='*60)
    print('步骤 1: 构建共享词汇表')
    print('='*60)
    
    data_dir = Path(data_dir)
    all_texts = []
    
    # 收集所有语言的文本
    for lang in languages:
        print(f'\n收集 {lang} 的文本...')
        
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
            print(f'  ⚠️ 未找到 {lang} 的数据目录')
            continue
        
        # 读取训练数据（采样以加速）
        train_file = lang_dir / f'train.{lang}'
        if train_file.exists():
            with open(train_file, 'r', encoding='utf-8') as f:
                texts = [line.strip() for line in f]
            
            # 采样
            if len(texts) > sample_size:
                import random
                texts = random.sample(texts, sample_size)
            
            all_texts.extend(texts)
            print(f'  ✅ 收集了 {len(texts)} 条文本')
    
    # 收集英文文本
    print(f'\n收集 en 的文本...')
    for lang in languages:
        possible_dirs = [
            data_dir / f'opus100_en_{lang}',
            data_dir / f'opus100_{lang}_en',
        ]
        
        for d in possible_dirs:
            if d.exists():
                train_file = d / 'train.en'
                if train_file.exists():
                    with open(train_file, 'r', encoding='utf-8') as f:
                        texts = [line.strip() for line in f]
                    
                    if len(texts) > sample_size:
                        import random
                        texts = random.sample(texts, sample_size)
                    
                    all_texts.extend(texts)
                    print(f'  ✅ 收集了 {len(texts)} 条英文文本 (来自{lang})')
                    break
    
    print(f'\n总计收集: {len(all_texts)} 条文本')
    
    # 构建词汇表
    print(f'\n构建词汇表（大小: {vocab_size}）...')
    tokenizer = SimpleTokenizer(
        max_vocab_size=vocab_size,
        min_freq=2,
        include_lang_tokens=True
    )
    tokenizer.build_vocab(all_texts)
    
    print(f'✅ 词汇表大小: {tokenizer.vocab_size}')
    print(f'   特殊token: {tokenizer.special_tokens[:10]}...')
    
    return tokenizer


def preprocess_all_datasets(
    data_dir,
    output_dir,
    tokenizer,
    languages,
    splits,
    max_len=128
):
    """
    预处理所有数据集
    
    Args:
        data_dir: 原始数据目录
        output_dir: 输出目录
        tokenizer: 分词器
        languages: 语言列表
        splits: 数据划分列表
        max_len: 最大序列长度
    """
    print('\n' + '='*60)
    print('步骤 2: 预处理并缓存数据')
    print('='*60)
    
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cache_files = {}
    statistics = {}
    
    # 预处理每个语言对的每个划分
    for lang in languages:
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
        
        for split in splits:
            # 源语言 -> 英语
            src_file = lang_dir / f'{split}.{lang}'
            tgt_file = lang_dir / f'{split}.en'
            
            if not src_file.exists() or not tgt_file.exists():
                print(f'\n⚠️ 跳过 {lang}→en/{split}: 文件不存在')
                continue
            
            output_file = output_dir / f'{lang}2en_{split}.pkl'
            
            print(f'\n预处理 {lang}→en/{split}...')
            print(f'  源文件: {src_file}')
            print(f'  目标文件: {tgt_file}')
            
            # 使用preprocessor.py中的函数
            cache_file = preprocess_language_pair(
                src_file=str(src_file),
                tgt_file=str(tgt_file),
                src_tokenizer=tokenizer,
                tgt_tokenizer=tokenizer,
                output_file=str(output_file),
                src_lang=lang,
                tgt_lang='en',
                max_len=max_len,
                add_lang_token=True,
                show_progress=True
            )
            
            cache_files[f'{lang}2en_{split}'] = str(cache_file)
            
            # 读取元数据
            meta_file = output_file.with_suffix('.meta.json')
            if meta_file.exists():
                with open(meta_file, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                    statistics[f'{lang}2en_{split}'] = meta
    
    return cache_files, statistics


def save_cache_index(cache_files, statistics, output_dir):
    """保存缓存索引和统计信息"""
    print('\n' + '='*60)
    print('步骤 3: 保存索引和统计')
    print('='*60)
    
    output_dir = Path(output_dir)
    
    # 保存缓存索引
    index_file = output_dir / 'cache_index.json'
    with open(index_file, 'w', encoding='utf-8') as f:
        json.dump(cache_files, f, ensure_ascii=False, indent=2)
    print(f'\n✅ 缓存索引: {index_file}')
    
    # 保存统计信息
    stats_file = output_dir / 'statistics.json'
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(statistics, f, ensure_ascii=False, indent=2)
    print(f'✅ 统计信息: {stats_file}')
    
    # 打印汇总
    print('\n' + '='*60)
    print('数据集汇总')
    print('='*60)
    
    total_samples = 0
    for key, meta in statistics.items():
        num_samples = meta.get('num_samples', 0)
        total_samples += num_samples
        print(f'  {key:20s}: {num_samples:8,d} 样本')
    
    print(f'  {"总计":20s}: {total_samples:8,d} 样本')
    
    # 计算缓存大小
    total_size = 0
    for cache_file in cache_files.values():
        cache_path = Path(cache_file)
        if cache_path.exists():
            total_size += cache_path.stat().st_size
    
    print(f'\n缓存大小: {total_size / (1024**3):.2f} GB')


def test_loading(cache_dir, languages):
    """测试加载预处理的数据"""
    print('\n' + '='*60)
    print('步骤 4: 测试数据加载')
    print('='*60)
    
    cache_dir = Path(cache_dir)
    
    # 构建缓存文件字典
    cache_files = {}
    for lang in languages:
        cache_file = cache_dir / f'{lang}2en_train.pkl'
        if cache_file.exists():
            cache_files[f'{lang}2en'] = str(cache_file)
    
    if not cache_files:
        print('⚠️ 没有找到缓存文件')
        return
    
    # 加载数据集
    print(f'\n加载数据集...')
    dataset = MultiPreprocessedDataset(
        cache_files=cache_files,
        sampling_strategy='proportional'
    )
    
    print(f'✅ 数据集大小: {len(dataset):,d}')
    
    # 获取统计信息
    stats = dataset.get_task_statistics()
    print(f'\n任务统计:')
    for name, info in stats.items():
        print(f'  {name:10s}: {info["size"]:8,d} 样本, '
              f'task_id={info["task_id"]}, '
              f'采样概率={info["sampling_prob"]:.4f}')
    
    # 测试获取样本
    print(f'\n测试获取样本...')
    sample = dataset[0]
    print(f'  src shape: {sample["src"].shape}')
    print(f'  tgt_input shape: {sample["tgt_input"].shape}')
    print(f'  tgt_output shape: {sample["tgt_output"].shape}')
    print(f'  task_id: {sample["task_id"]}')
    print(f'  src_lang: {sample["src_lang"]}')
    print(f'  tgt_lang: {sample["tgt_lang"]}')
    
    print('\n✅ 数据加载测试通过！')


def main():
    parser = argparse.ArgumentParser(description='OPUS100数据预处理')
    
    # 数据路径
    parser.add_argument('--data-dir', type=str, default='dataset',
                        help='原始数据目录')
    parser.add_argument('--output-dir', type=str, default='cache/preprocessed',
                        help='输出缓存目录')
    parser.add_argument('--vocab-dir', type=str, default='vocab',
                        help='词汇表保存目录')
    
    # 数据选择
    parser.add_argument('--languages', type=str, nargs='+', default=['ja', 'zh'],
                        help='要处理的语言')
    parser.add_argument('--splits', type=str, nargs='+', 
                        default=['train', 'validation', 'test'],
                        help='要处理的数据划分')
    parser.add_argument('--all', action='store_true',
                        help='处理所有数据（等价于默认设置）')
    
    # 参数
    parser.add_argument('--vocab-size', type=int, default=50000,
                        help='词汇表大小')
    parser.add_argument('--max-len', type=int, default=128,
                        help='最大序列长度')
    parser.add_argument('--sample-size', type=int, default=100000,
                        help='构建词汇表时的采样大小')
    
    # 选项
    parser.add_argument('--skip-vocab', action='store_true',
                        help='跳过词汇表构建（使用已有词汇表）')
    parser.add_argument('--test-only', action='store_true',
                        help='仅测试数据加载')
    
    args = parser.parse_args()
    
    print('\n' + '='*60)
    print('OPUS100 数据预处理')
    print('='*60)
    print(f'数据目录: {args.data_dir}')
    print(f'输出目录: {args.output_dir}')
    print(f'语言: {args.languages}')
    print(f'划分: {args.splits}')
    print(f'词汇表大小: {args.vocab_size}')
    print(f'最大序列长度: {args.max_len}')
    
    # 仅测试模式
    if args.test_only:
        test_loading(args.output_dir, args.languages)
        return
    
    # 步骤1: 构建或加载词汇表
    vocab_dir = Path(args.vocab_dir)
    vocab_dir.mkdir(parents=True, exist_ok=True)
    vocab_file = vocab_dir / 'shared_vocab.json'
    
    if args.skip_vocab and vocab_file.exists():
        print(f'\n加载现有词汇表: {vocab_file}')
        tokenizer = SimpleTokenizer(vocab_file=str(vocab_file))
        print(f'✅ 词汇表大小: {tokenizer.vocab_size}')
    else:
        tokenizer = build_shared_vocab(
            data_dir=args.data_dir,
            languages=args.languages + ['en'],  # 包含英语
            vocab_size=args.vocab_size,
            sample_size=args.sample_size
        )
        
        # 保存词汇表
        tokenizer.save_vocab(str(vocab_file))
        print(f'\n✅ 词汇表已保存: {vocab_file}')
    
    # 步骤2: 预处理数据
    cache_files, statistics = preprocess_all_datasets(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        tokenizer=tokenizer,
        languages=args.languages,
        splits=args.splits,
        max_len=args.max_len
    )
    
    # 步骤3: 保存索引
    save_cache_index(cache_files, statistics, args.output_dir)
    
    # 步骤4: 测试加载
    test_loading(args.output_dir, args.languages)
    
    print('\n' + '='*60)
    print('✅ 预处理完成！')
    print('='*60)
    print(f'\n使用预处理数据训练：')
    print(f'  python scripts/train.py --use-cache --cache-dir {args.output_dir}')


if __name__ == '__main__':
    main()


