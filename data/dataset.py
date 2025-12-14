"""数据集模块 - 支持多语言翻译到英文"""
import torch
from torch.utils.data import Dataset, ConcatDataset
from typing import List, Tuple, Optional, Dict, Union
from pathlib import Path
import json


# 语言标识符映射
LANGUAGE_TOKENS = {
    'ja': '<ja>',  # 日语
    'zh': '<zh>',  # 中文
    'en': '<en>',  # 英语
    'ko': '<ko>',  # 韩语 (预留)
    'de': '<de>',  # 德语 (预留)
    'fr': '<fr>',  # 法语 (预留)
}

# 任务ID映射
TASK_ID_MAP = {
    'ja2en': 0,
    'zh2en': 1,
    'ko2en': 2,  # 预留
    'de2en': 3,  # 预留
    'fr2en': 4,  # 预留
}


class TranslationDataset(Dataset):
    """
    单任务翻译数据集
    
    Args:
        src_texts: 源语言文本列表
        tgt_texts: 目标语言文本列表
        src_tokenizer: 源语言分词器
        tgt_tokenizer: 目标语言分词器
        max_len: 最大序列长度
        src_lang: 源语言代码 (ja, zh, en等)
        tgt_lang: 目标语言代码
        add_lang_token: 是否添加语言标识token
    """
    
    def __init__(
        self,
        src_texts: List[str],
        tgt_texts: List[str],
        src_tokenizer,
        tgt_tokenizer,
        max_len: int = 128,
        src_lang: str = 'ja',
        tgt_lang: str = 'en',
        add_lang_token: bool = True
    ):
        assert len(src_texts) == len(tgt_texts), "源和目标文本数量必须相同"
        
        self.src_texts = src_texts
        self.tgt_texts = tgt_texts
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.max_len = max_len
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.add_lang_token = add_lang_token
        
        # 获取任务ID
        task_key = f"{src_lang}2{tgt_lang}"
        self.task_id = TASK_ID_MAP.get(task_key, 0)
        
        # 获取语言token
        self.src_lang_token = LANGUAGE_TOKENS.get(src_lang, '<unk>')
        self.tgt_lang_token = LANGUAGE_TOKENS.get(tgt_lang, '<unk>')
    
    def __len__(self) -> int:
        return len(self.src_texts)
    
    def __getitem__(self, idx: int) -> dict:
        """
        获取一个样本
        
        Returns:
            {
                'src': 源序列 [src_len],
                'tgt_input': decoder输入 [tgt_len],
                'tgt_output': decoder目标 [tgt_len],
                'src_len': 源序列长度,
                'tgt_len': 目标序列长度,
                'task_id': 任务ID,
                'src_lang': 源语言代码,
                'tgt_lang': 目标语言代码
            }
        """
        src_text = self.src_texts[idx]
        tgt_text = self.tgt_texts[idx]
        
        # 如果添加语言标识，在源文本前添加语言token
        if self.add_lang_token:
            src_text = f"{self.src_lang_token} {src_text}"
        
        # 编码
        src_ids = self.src_tokenizer.encode(src_text, add_bos=True, add_eos=True)
        tgt_ids = self.tgt_tokenizer.encode(tgt_text, add_bos=True, add_eos=True)
        
        # 截断
        src_ids = src_ids[:self.max_len]
        tgt_ids = tgt_ids[:self.max_len]
        
        # Decoder输入是tgt去掉最后一个token
        # Decoder输出是tgt去掉第一个token
        tgt_input = tgt_ids[:-1]
        tgt_output = tgt_ids[1:]
        
        return {
            'src': torch.tensor(src_ids, dtype=torch.long),
            'tgt_input': torch.tensor(tgt_input, dtype=torch.long),
            'tgt_output': torch.tensor(tgt_output, dtype=torch.long),
            'src_len': len(src_ids),
            'tgt_len': len(tgt_input),
            'task_id': torch.tensor(self.task_id, dtype=torch.long),
            'src_lang': self.src_lang,
            'tgt_lang': self.tgt_lang
        }
    
    @classmethod
    def from_files(
        cls,
        src_file: str,
        tgt_file: str,
        src_tokenizer,
        tgt_tokenizer,
        max_len: int = 128,
        src_lang: str = 'ja',
        tgt_lang: str = 'en',
        add_lang_token: bool = True
    ):
        """从文件加载数据集"""
        src_texts = Path(src_file).read_text(encoding='utf-8').strip().split('\n')
        tgt_texts = Path(tgt_file).read_text(encoding='utf-8').strip().split('\n')
        
        return cls(
            src_texts, tgt_texts, 
            src_tokenizer, tgt_tokenizer, 
            max_len, src_lang, tgt_lang, add_lang_token
        )
    
    @classmethod
    def from_jsonl(
        cls,
        jsonl_file: str,
        src_tokenizer,
        tgt_tokenizer,
        src_key: str = 'src',
        tgt_key: str = 'tgt',
        max_len: int = 128,
        src_lang: str = 'ja',
        tgt_lang: str = 'en',
        add_lang_token: bool = True
    ):
        """从JSONL文件加载数据集"""
        src_texts = []
        tgt_texts = []
        
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line.strip())
                src_texts.append(data[src_key])
                tgt_texts.append(data[tgt_key])
        
        return cls(
            src_texts, tgt_texts,
            src_tokenizer, tgt_tokenizer,
            max_len, src_lang, tgt_lang, add_lang_token
        )


class MultiLanguageTranslationDataset(Dataset):
    """
    多语言翻译数据集 - 支持热插拔语言对
    
    支持多个源语言翻译到统一的目标语言（如日语→英语、中文→英语）
    
    特性：
    - 热插拔：可动态添加/移除语言对
    - 统一编码器：所有源语言共享编码器
    - 任务路由：通过task_id让MoE专家专门处理不同语言
    
    Args:
        datasets: TranslationDataset列表（或dict，key为语言对名称）
        sampling_strategy: 采样策略 ('proportional', 'uniform', 'temperature')
        temperature: 温度采样的温度参数
    """
    
    def __init__(
        self,
        datasets: Union[List[TranslationDataset], Dict[str, TranslationDataset]] = None,
        sampling_strategy: str = 'proportional',
        temperature: float = 1.0
    ):
        self.sampling_strategy = sampling_strategy
        self.temperature = temperature
        
        # 支持dict或list格式
        if datasets is None:
            self._datasets = {}
        elif isinstance(datasets, dict):
            self._datasets = datasets
        else:
            # 从list转换为dict
            self._datasets = {}
            for ds in datasets:
                key = f"{ds.src_lang}2{ds.tgt_lang}"
                self._datasets[key] = ds
        
        self._rebuild_index()
    
    def _rebuild_index(self):
        """重建索引映射"""
        self.dataset_list = list(self._datasets.values())
        self.dataset_keys = list(self._datasets.keys())
        
        if not self.dataset_list:
            self.dataset_sizes = []
            self.total_size = 0
            self.sampling_probs = []
            self.index_map = []
            return
        
        # 计算每个数据集的大小
        self.dataset_sizes = [len(ds) for ds in self.dataset_list]
        self.total_size = sum(self.dataset_sizes)
        
        # 计算采样概率
        self._compute_sampling_probs()
        
        # 构建索引映射：全局索引 -> (数据集索引, 局部索引)
        self._build_index_map()
    
    def _compute_sampling_probs(self):
        """计算各任务的采样概率"""
        if not self.dataset_list:
            self.sampling_probs = []
            return
            
        if self.sampling_strategy == 'uniform':
            # 均匀采样
            self.sampling_probs = [1.0 / len(self.dataset_list)] * len(self.dataset_list)
        elif self.sampling_strategy == 'temperature':
            # 温度采样
            sizes = torch.tensor(self.dataset_sizes, dtype=torch.float)
            probs = sizes ** (1.0 / self.temperature)
            probs = probs / probs.sum()
            self.sampling_probs = probs.tolist()
        else:  # proportional
            # 按比例采样
            probs = torch.tensor(self.dataset_sizes, dtype=torch.float)
            probs = probs / probs.sum()
            self.sampling_probs = probs.tolist()
    
    def _build_index_map(self):
        """构建索引映射"""
        self.index_map = []
        for dataset_idx, dataset in enumerate(self.dataset_list):
            for local_idx in range(len(dataset)):
                self.index_map.append((dataset_idx, local_idx))
    
    # ========== 热插拔接口 ==========
    
    def add_language_pair(
        self,
        dataset: TranslationDataset,
        lang_pair_name: Optional[str] = None
    ):
        """
        热插拔：添加新的语言对
        
        Args:
            dataset: 新的翻译数据集
            lang_pair_name: 语言对名称（如'ja2en'），不提供则自动生成
        """
        if lang_pair_name is None:
            lang_pair_name = f"{dataset.src_lang}2{dataset.tgt_lang}"
        
        self._datasets[lang_pair_name] = dataset
        self._rebuild_index()
        
        print(f"[HotPlug] 添加语言对: {lang_pair_name}, 样本数: {len(dataset)}")
    
    def remove_language_pair(self, lang_pair_name: str) -> Optional[TranslationDataset]:
        """
        热插拔：移除语言对
        
        Args:
            lang_pair_name: 语言对名称（如'ja2en'）
        
        Returns:
            被移除的数据集（如果存在）
        """
        if lang_pair_name in self._datasets:
            removed = self._datasets.pop(lang_pair_name)
            self._rebuild_index()
            print(f"[HotPlug] 移除语言对: {lang_pair_name}")
            return removed
        else:
            print(f"[HotPlug] 语言对不存在: {lang_pair_name}")
            return None
    
    def get_language_pairs(self) -> List[str]:
        """获取当前所有语言对"""
        return list(self._datasets.keys())
    
    def get_dataset(self, lang_pair_name: str) -> Optional[TranslationDataset]:
        """获取指定语言对的数据集"""
        return self._datasets.get(lang_pair_name)
    
    # ========== Dataset接口 ==========
    
    def __len__(self) -> int:
        return self.total_size
    
    def __getitem__(self, idx: int) -> dict:
        """
        获取一个样本
        
        Returns:
            {
                'src': 源序列,
                'tgt_input': decoder输入,
                'tgt_output': decoder目标,
                'task_id': 任务ID,
                'src_len': 源序列长度,
                'tgt_len': 目标序列长度,
                'src_lang': 源语言代码,
                'tgt_lang': 目标语言代码
            }
        """
        dataset_idx, local_idx = self.index_map[idx]
        sample = self.dataset_list[dataset_idx][local_idx]
        return sample
    
    def get_task_statistics(self) -> Dict[str, dict]:
        """获取各任务的统计信息"""
        stats = {}
        for key, ds in self._datasets.items():
            stats[key] = {
                'size': len(ds),
                'task_id': ds.task_id,
                'src_lang': ds.src_lang,
                'tgt_lang': ds.tgt_lang,
                'sampling_prob': self.sampling_probs[self.dataset_keys.index(key)] if self.sampling_probs else 0
            }
        return stats


class MultiTaskTranslationDataset(Dataset):
    """
    多任务翻译数据集（保留向后兼容）
    
    支持多个翻译任务（如日译英、中译英）
    
    Args:
        datasets: TranslationDataset列表
        task_ids: 任务ID列表
        sampling_strategy: 采样策略 ('proportional', 'uniform', 'temperature')
        temperature: 温度采样的温度参数
    """
    
    def __init__(
        self,
        datasets: List[TranslationDataset],
        task_ids: List[int] = None,
        sampling_strategy: str = 'proportional',
        temperature: float = 1.0
    ):
        self.datasets = datasets
        
        # 如果没有提供task_ids，从数据集中获取
        if task_ids is None:
            self.task_ids = [ds.task_id for ds in datasets]
        else:
            assert len(datasets) == len(task_ids), "数据集和任务ID数量必须相同"
            self.task_ids = task_ids
        
        self.sampling_strategy = sampling_strategy
        self.temperature = temperature
        
        # 计算每个数据集的大小
        self.dataset_sizes = [len(ds) for ds in datasets]
        self.total_size = sum(self.dataset_sizes)
        
        # 计算采样概率
        self._compute_sampling_probs()
        
        # 构建索引映射：全局索引 -> (数据集索引, 局部索引)
        self._build_index_map()
    
    def _compute_sampling_probs(self):
        """计算各任务的采样概率"""
        if self.sampling_strategy == 'uniform':
            # 均匀采样
            self.sampling_probs = [1.0 / len(self.datasets)] * len(self.datasets)
        elif self.sampling_strategy == 'temperature':
            # 温度采样
            sizes = torch.tensor(self.dataset_sizes, dtype=torch.float)
            probs = sizes ** (1.0 / self.temperature)
            probs = probs / probs.sum()
            self.sampling_probs = probs.tolist()
        else:  # proportional
            # 按比例采样
            probs = torch.tensor(self.dataset_sizes, dtype=torch.float)
            probs = probs / probs.sum()
            self.sampling_probs = probs.tolist()
    
    def _build_index_map(self):
        """构建索引映射"""
        self.index_map = []
        for dataset_idx, dataset in enumerate(self.datasets):
            for local_idx in range(len(dataset)):
                self.index_map.append((dataset_idx, local_idx))
    
    def __len__(self) -> int:
        return self.total_size
    
    def __getitem__(self, idx: int) -> dict:
        """
        获取一个样本
        
        Returns:
            {
                'src': 源序列,
                'tgt_input': decoder输入,
                'tgt_output': decoder目标,
                'task_id': 任务ID,
                'src_len': 源序列长度,
                'tgt_len': 目标序列长度
            }
        """
        dataset_idx, local_idx = self.index_map[idx]
        sample = self.datasets[dataset_idx][local_idx]
        # 确保task_id存在
        if 'task_id' not in sample:
            sample['task_id'] = torch.tensor(self.task_ids[dataset_idx], dtype=torch.long)
        return sample


def collate_fn(batch: List[dict], pad_idx: int = 0) -> dict:
    """
    批处理函数，处理变长序列
    
    Args:
        batch: 样本列表
        pad_idx: padding索引
    
    Returns:
        批处理后的字典
    """
    # 获取最大长度
    max_src_len = max(sample['src_len'] for sample in batch)
    max_tgt_len = max(sample['tgt_len'] for sample in batch)
    
    batch_size = len(batch)
    
    # 初始化
    src = torch.full((batch_size, max_src_len), pad_idx, dtype=torch.long)
    tgt_input = torch.full((batch_size, max_tgt_len), pad_idx, dtype=torch.long)
    tgt_output = torch.full((batch_size, max_tgt_len), pad_idx, dtype=torch.long)
    
    # 填充
    for i, sample in enumerate(batch):
        src_len = sample['src_len']
        tgt_len = sample['tgt_len']
        
        src[i, :src_len] = sample['src']
        tgt_input[i, :tgt_len] = sample['tgt_input']
        tgt_output[i, :tgt_len] = sample['tgt_output']
    
    result = {
        'src': src,
        'tgt_input': tgt_input,
        'tgt_output': tgt_output,
    }
    
    # 如果有task_id，也加入
    if 'task_id' in batch[0]:
        result['task_ids'] = torch.stack([sample['task_id'] for sample in batch])
    
    # 添加语言信息（用于日志）
    if 'src_lang' in batch[0]:
        result['src_langs'] = [sample['src_lang'] for sample in batch]
        result['tgt_langs'] = [sample['tgt_lang'] for sample in batch]
    
    return result


def create_multilang_to_en_dataset(
    data_dir: str,
    src_tokenizer,
    tgt_tokenizer,
    split: str = 'train',
    max_len: int = 128,
    languages: List[str] = None,
    sampling_strategy: str = 'proportional',
    temperature: float = 1.0
) -> MultiLanguageTranslationDataset:
    """
    便捷函数：创建多语言→英语的翻译数据集
    
    Args:
        data_dir: 数据目录路径
        src_tokenizer: 源语言分词器（共享）
        tgt_tokenizer: 目标语言（英语）分词器
        split: 数据集划分 ('train', 'validation', 'test')
        max_len: 最大序列长度
        languages: 要加载的源语言列表，如 ['ja', 'zh']
        sampling_strategy: 采样策略
        temperature: 温度参数
    
    Returns:
        MultiLanguageTranslationDataset实例
    """
    if languages is None:
        languages = ['ja', 'zh']
    
    data_dir = Path(data_dir)
    datasets = {}
    
    for src_lang in languages:
        # 尝试不同的目录命名格式
        possible_dirs = [
            data_dir / f"opus100_en_{src_lang}",
            data_dir / f"opus100_{src_lang}_en",
            data_dir / f"{src_lang}2en",
            data_dir / f"{src_lang}_en",
        ]
        
        lang_dir = None
        for d in possible_dirs:
            if d.exists():
                lang_dir = d
                break
        
        if lang_dir is None:
            print(f"[Warning] 未找到语言 {src_lang} 的数据目录")
            continue
        
        # 确定文件路径
        src_file = lang_dir / f"{split}.{src_lang}"
        tgt_file = lang_dir / f"{split}.en"
        
        if not src_file.exists() or not tgt_file.exists():
            print(f"[Warning] 语言对 {src_lang}→en 的 {split} 文件不存在")
            continue
        
        # 创建数据集
        ds = TranslationDataset.from_files(
            src_file=str(src_file),
            tgt_file=str(tgt_file),
            src_tokenizer=src_tokenizer,
            tgt_tokenizer=tgt_tokenizer,
            max_len=max_len,
            src_lang=src_lang,
            tgt_lang='en',
            add_lang_token=True
        )
        
        lang_pair = f"{src_lang}2en"
        datasets[lang_pair] = ds
        print(f"[Loaded] {lang_pair}: {len(ds)} samples")
    
    return MultiLanguageTranslationDataset(
        datasets=datasets,
        sampling_strategy=sampling_strategy,
        temperature=temperature
    )
