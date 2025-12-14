#!/usr/bin/env python3
"""
数据预处理模块 - 将数据预先tokenize并缓存到磁盘

这样可以：
1. 数据处理和训练完全分离
2. 避免训练时重复tokenize，大幅提升速度
3. 支持大规模数据集
"""

import os
import json
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from tqdm import tqdm
import torch
from torch.utils.data import Dataset

from .tokenizer import SimpleTokenizer
from .dataset import LANGUAGE_TOKENS, TASK_ID_MAP


class PreprocessedDataset(Dataset):
    """
    预处理后的数据集 - 直接从缓存加载已tokenize的数据
    
    比实时tokenize快10-100倍
    """
    
    def __init__(
        self,
        cache_file: str,
        lazy_load: bool = False
    ):
        """
        Args:
            cache_file: 缓存文件路径
            lazy_load: 是否懒加载（大数据集时使用）
        """
        self.cache_file = Path(cache_file)
        self.lazy_load = lazy_load
        
        if not self.cache_file.exists():
            raise FileNotFoundError(f"缓存文件不存在: {cache_file}")
        
        # 加载元数据
        meta_file = self.cache_file.with_suffix('.meta.json')
        if meta_file.exists():
            with open(meta_file, 'r', encoding='utf-8') as f:
                self.meta = json.load(f)
        else:
            self.meta = {}
        
        if lazy_load:
            # 懒加载模式：只读取索引
            self._load_index()
        else:
            # 全量加载模式：一次性加载所有数据到内存
            self._load_all()
    
    def _load_all(self):
        """一次性加载所有数据"""
        try:
            with open(self.cache_file, 'rb') as f:
                self.data = pickle.load(f)
            self.length = len(self.data)
        except EOFError as e:
            file_size = self.cache_file.stat().st_size
            raise EOFError(
                f"数据文件损坏或不完整: {self.cache_file}\n"
                f"文件大小: {file_size / (1024*1024):.1f} MB\n"
                f"可能原因: 文件在写入过程中被中断\n"
                f"解决方案: 删除文件并重新运行数据预处理\n"
                f"  删除命令: rm {self.cache_file}\n"
                f"  重新预处理: bash prepare_zh2en.sh"
            ) from e
    
    def _load_index(self):
        """懒加载模式：加载索引"""
        index_file = self.cache_file.with_suffix('.index.pkl')
        if index_file.exists():
            with open(index_file, 'rb') as f:
                self.index = pickle.load(f)
            self.length = len(self.index)
        else:
            # 如果没有索引文件，回退到全量加载
            self._load_all()
            self.lazy_load = False
    
    def __len__(self) -> int:
        return self.length
    
    def __getitem__(self, idx: int) -> dict:
        if self.lazy_load:
            # 懒加载：从文件读取单个样本
            offset, size = self.index[idx]
            with open(self.cache_file, 'rb') as f:
                f.seek(offset)
                return pickle.loads(f.read(size))
        else:
            return self.data[idx]
    
    @property
    def task_id(self):
        return self.meta.get('task_id', 0)
    
    @property
    def src_lang(self):
        return self.meta.get('src_lang', 'unknown')
    
    @property
    def tgt_lang(self):
        return self.meta.get('tgt_lang', 'en')


class MultiPreprocessedDataset(Dataset):
    """
    多语言预处理数据集 - 合并多个预处理后的数据集
    """
    
    def __init__(
        self,
        cache_files: Dict[str, str],
        sampling_strategy: str = 'proportional',
        temperature: float = 1.0
    ):
        """
        Args:
            cache_files: {语言对名称: 缓存文件路径}
            sampling_strategy: 采样策略
            temperature: 温度参数
        """
        self.datasets = {}
        self.sampling_strategy = sampling_strategy
        self.temperature = temperature
        
        for name, cache_file in cache_files.items():
            self.datasets[name] = PreprocessedDataset(cache_file)
            print(f"[Loaded] {name}: {len(self.datasets[name])} samples")
        
        self._build_index()
    
    def _build_index(self):
        """构建全局索引"""
        self.dataset_list = list(self.datasets.values())
        self.dataset_names = list(self.datasets.keys())
        self.dataset_sizes = [len(ds) for ds in self.dataset_list]
        self.total_size = sum(self.dataset_sizes)
        
        # 计算采样概率
        if self.sampling_strategy == 'uniform':
            self.sampling_probs = [1.0 / len(self.dataset_list)] * len(self.dataset_list)
        elif self.sampling_strategy == 'temperature':
            sizes = torch.tensor(self.dataset_sizes, dtype=torch.float)
            probs = sizes ** (1.0 / self.temperature)
            probs = probs / probs.sum()
            self.sampling_probs = probs.tolist()
        else:  # proportional
            probs = torch.tensor(self.dataset_sizes, dtype=torch.float)
            probs = probs / probs.sum()
            self.sampling_probs = probs.tolist()
        
        # 构建索引映射
        self.index_map = []
        for dataset_idx, dataset in enumerate(self.dataset_list):
            for local_idx in range(len(dataset)):
                self.index_map.append((dataset_idx, local_idx))
    
    def __len__(self) -> int:
        return self.total_size
    
    def __getitem__(self, idx: int) -> dict:
        dataset_idx, local_idx = self.index_map[idx]
        return self.dataset_list[dataset_idx][local_idx]
    
    def get_task_statistics(self) -> Dict[str, dict]:
        stats = {}
        for i, name in enumerate(self.dataset_names):
            ds = self.datasets[name]
            stats[name] = {
                'size': len(ds),
                'task_id': ds.task_id,
                'src_lang': ds.src_lang,
                'tgt_lang': ds.tgt_lang,
                'sampling_prob': self.sampling_probs[i]
            }
        return stats


def preprocess_language_pair(
    src_file: str,
    tgt_file: str,
    src_tokenizer: SimpleTokenizer,
    tgt_tokenizer: SimpleTokenizer,
    output_file: str,
    src_lang: str = 'ja',
    tgt_lang: str = 'en',
    max_len: int = 128,
    add_lang_token: bool = True,
    show_progress: bool = True,
    val_ratio: float = 0.0,
    val_size: int = None,
    output_dir: str = None
):
    """
    预处理单个语言对的数据
    
    Args:
        src_file: 源语言文件
        tgt_file: 目标语言文件
        src_tokenizer: 源语言分词器
        tgt_tokenizer: 目标语言分词器
        output_file: 输出缓存文件（训练集）
        src_lang: 源语言代码
        tgt_lang: 目标语言代码
        max_len: 最大序列长度
        add_lang_token: 是否添加语言标识
        show_progress: 是否显示进度条
        val_ratio: 验证集比例（0-1），如果>0则按比例分割
        val_size: 验证集固定数量，如果提供则优先使用此参数
        output_dir: 输出目录（如果提供val_ratio或val_size则需要此参数）
    """
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # 读取数据
    src_texts = Path(src_file).read_text(encoding='utf-8').strip().split('\n')
    tgt_texts = Path(tgt_file).read_text(encoding='utf-8').strip().split('\n')
    
    assert len(src_texts) == len(tgt_texts), "源和目标文本数量必须相同"
    
    # 获取任务ID和语言token
    task_key = f"{src_lang}2{tgt_lang}"
    task_id = TASK_ID_MAP.get(task_key, 0)
    lang_token = LANGUAGE_TOKENS.get(src_lang, '<unk>')
    
    # 预处理所有样本
    processed_data = []
    
    iterator = tqdm(zip(src_texts, tgt_texts), total=len(src_texts), 
                    desc=f"预处理 {src_lang}2{tgt_lang}") if show_progress else zip(src_texts, tgt_texts)
    
    for src_text, tgt_text in iterator:
        # 添加语言标识
        if add_lang_token:
            src_text = f"{lang_token} {src_text}"
        
        # Tokenize
        src_ids = src_tokenizer.encode(src_text, add_bos=True, add_eos=True)
        tgt_ids = tgt_tokenizer.encode(tgt_text, add_bos=True, add_eos=True)
        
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
    
    # 如果需要验证集，进行分割
    if (val_ratio > 0 or val_size is not None) and output_dir is not None:
        import random
        random.shuffle(processed_data)
        
        # 优先使用固定数量，否则使用比例
        if val_size is not None:
            actual_val_size = min(val_size, len(processed_data))
            if actual_val_size < val_size:
                print(f"⚠️  警告: 请求的验证集大小({val_size})大于数据总量({len(processed_data)})，使用实际大小: {actual_val_size}")
        else:
            actual_val_size = int(len(processed_data) * val_ratio)
        
        val_data = processed_data[:actual_val_size]
        train_data = processed_data[actual_val_size:]
        
        # 保存训练集
        train_file = Path(output_dir) / f"{src_lang}2{tgt_lang}_train.pkl"
        with open(train_file, 'wb') as f:
            pickle.dump(train_data, f)
        
        meta_train = {
            'src_lang': src_lang,
            'tgt_lang': tgt_lang,
            'task_id': task_id,
            'num_samples': len(train_data),
            'max_len': max_len,
            'split': 'train'
        }
        with open(train_file.with_suffix('.meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta_train, f, ensure_ascii=False, indent=2)
        
        # 保存验证集
        val_file = Path(output_dir) / f"{src_lang}2{tgt_lang}_validation.pkl"
        with open(val_file, 'wb') as f:
            pickle.dump(val_data, f)
        
        meta_val = {
            'src_lang': src_lang,
            'tgt_lang': tgt_lang,
            'task_id': task_id,
            'num_samples': len(val_data),
            'max_len': max_len,
            'split': 'validation'
        }
        with open(val_file.with_suffix('.meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta_val, f, ensure_ascii=False, indent=2)
        
        train_size = train_file.stat().st_size / (1024 * 1024)
        val_size_mb = val_file.stat().st_size / (1024 * 1024)
        print(f"  训练集: {train_file} ({train_size:.1f}MB, {len(train_data)} 样本)")
        print(f"  验证集: {val_file} ({val_size_mb:.1f}MB, {len(val_data)} 样本)")
        
        return train_file, val_file
    else:
        # 仅保存训练集（原有逻辑）
        with open(output_file, 'wb') as f:
            pickle.dump(processed_data, f)
        
        # 保存元数据
        meta = {
            'src_lang': src_lang,
            'tgt_lang': tgt_lang,
            'task_id': task_id,
            'num_samples': len(processed_data),
            'max_len': max_len,
            'src_file': str(src_file),
            'tgt_file': str(tgt_file)
        }
        meta_file = output_file.with_suffix('.meta.json')
        with open(meta_file, 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        
        file_size = output_file.stat().st_size / (1024 * 1024)
        print(f"  保存到: {output_file} ({file_size:.1f}MB, {len(processed_data)} 样本)")
        
        return output_file


def preprocess_all_data(
    data_dir: str,
    vocab_dir: str,
    cache_dir: str,
    languages: List[str] = None,
    splits: List[str] = None,
    max_len: int = 128
):
    """
    预处理所有数据
    
    Args:
        data_dir: 数据目录
        vocab_dir: 词汇表目录
        cache_dir: 缓存输出目录
        languages: 语言列表
        splits: 数据划分列表
        max_len: 最大序列长度
    """
    if languages is None:
        languages = ['ja', 'zh']
    if splits is None:
        splits = ['train', 'validation', 'test']
    
    data_dir = Path(data_dir)
    vocab_dir = Path(vocab_dir)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载分词器
    print("加载分词器...")
    src_tokenizer = SimpleTokenizer(vocab_file=str(vocab_dir / 'shared_src_vocab.json'))
    tgt_tokenizer = SimpleTokenizer(vocab_file=str(vocab_dir / 'en_vocab.json'))
    print(f"  源语言词汇量: {src_tokenizer.vocab_size}")
    print(f"  目标语言词汇量: {tgt_tokenizer.vocab_size}")
    
    # 预处理每个语言对的每个split
    cache_files = {}
    
    for lang in languages:
        # 查找数据目录
        possible_dirs = [
            data_dir / f"opus100_en_{lang}",
            data_dir / f"opus100_{lang}_en",
            data_dir / f"{lang}2en",
        ]
        
        lang_dir = None
        for d in possible_dirs:
            if d.exists():
                lang_dir = d
                break
        
        if lang_dir is None:
            print(f"[警告] 未找到语言 {lang} 的数据目录")
            continue
        
        for split in splits:
            src_file = lang_dir / f"{split}.{lang}"
            tgt_file = lang_dir / f"{split}.en"
            
            if not src_file.exists() or not tgt_file.exists():
                print(f"[跳过] {lang}2en/{split}: 文件不存在")
                continue
            
            output_file = cache_dir / f"{lang}2en_{split}.pkl"
            
            print(f"\n预处理 {lang}2en/{split}...")
            preprocess_language_pair(
                src_file=str(src_file),
                tgt_file=str(tgt_file),
                src_tokenizer=src_tokenizer,
                tgt_tokenizer=tgt_tokenizer,
                output_file=str(output_file),
                src_lang=lang,
                tgt_lang='en',
                max_len=max_len
            )
            
            cache_files[f"{lang}2en_{split}"] = str(output_file)
    
    # 保存缓存索引
    index_file = cache_dir / 'cache_index.json'
    with open(index_file, 'w', encoding='utf-8') as f:
        json.dump(cache_files, f, ensure_ascii=False, indent=2)
    
    print(f"\n预处理完成！缓存索引: {index_file}")
    return cache_files


def load_preprocessed_datasets(
    cache_dir: str,
    split: str = 'train',
    languages: List[str] = None,
    sampling_strategy: str = 'proportional'
) -> MultiPreprocessedDataset:
    """
    加载预处理后的数据集
    
    Args:
        cache_dir: 缓存目录
        split: 数据划分
        languages: 语言列表
        sampling_strategy: 采样策略
    
    Returns:
        MultiPreprocessedDataset
    """
    if languages is None:
        languages = ['ja', 'zh']
    
    cache_dir = Path(cache_dir)
    cache_files = {}
    
    for lang in languages:
        cache_file = cache_dir / f"{lang}2en_{split}.pkl"
        if cache_file.exists():
            cache_files[f"{lang}2en"] = str(cache_file)
        else:
            print(f"[警告] 缓存文件不存在: {cache_file}")
    
    return MultiPreprocessedDataset(
        cache_files=cache_files,
        sampling_strategy=sampling_strategy
    )


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='数据预处理')
    parser.add_argument('--data_dir', type=str, default='./dataset')
    parser.add_argument('--vocab_dir', type=str, default='./vocab')
    parser.add_argument('--cache_dir', type=str, default='./cache')
    parser.add_argument('--languages', type=str, nargs='+', default=['ja', 'zh'])
    parser.add_argument('--max_len', type=int, default=128)
    
    args = parser.parse_args()
    
    preprocess_all_data(
        data_dir=args.data_dir,
        vocab_dir=args.vocab_dir,
        cache_dir=args.cache_dir,
        languages=args.languages,
        max_len=args.max_len
    )

