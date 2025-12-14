"""分词器模块 - 支持多语言"""
import json
from pathlib import Path
from typing import List, Optional, Union, Dict
from collections import Counter


# 语言标识token列表
LANGUAGE_TOKENS = ['<ja>', '<zh>', '<en>', '<ko>', '<de>', '<fr>']


class SimpleTokenizer:
    """
    简单的分词器
    
    支持基本的分词、编码和解码功能。
    在实际应用中，建议使用SentencePiece或Hugging Face tokenizers。
    
    Args:
        vocab_file: 词汇表文件路径（可选）
        max_vocab_size: 最大词汇表大小
        min_freq: 最小词频
        special_tokens: 特殊token列表
        include_lang_tokens: 是否包含语言标识token
    """
    
    PAD_TOKEN = '<pad>'
    BOS_TOKEN = '<bos>'
    EOS_TOKEN = '<eos>'
    UNK_TOKEN = '<unk>'
    
    def __init__(
        self,
        vocab_file: Optional[Union[str, Path]] = None,
        max_vocab_size: int = 50000,
        min_freq: int = 1,
        special_tokens: Optional[List[str]] = None,
        include_lang_tokens: bool = True
    ):
        self.max_vocab_size = max_vocab_size
        self.min_freq = min_freq
        self.include_lang_tokens = include_lang_tokens
        
        # 特殊token
        if special_tokens is None:
            special_tokens = [
                self.PAD_TOKEN,
                self.BOS_TOKEN,
                self.EOS_TOKEN,
                self.UNK_TOKEN
            ]
        
        # 添加语言标识token
        if include_lang_tokens:
            for lang_token in LANGUAGE_TOKENS:
                if lang_token not in special_tokens:
                    special_tokens.append(lang_token)
        
        self.special_tokens = special_tokens
        
        # 词汇表
        if vocab_file is not None:
            self.load_vocab(vocab_file)
        else:
            self.token2idx = {token: idx for idx, token in enumerate(special_tokens)}
            self.idx2token = {idx: token for token, idx in self.token2idx.items()}
    
    @property
    def pad_idx(self) -> int:
        return self.token2idx[self.PAD_TOKEN]
    
    @property
    def bos_idx(self) -> int:
        return self.token2idx[self.BOS_TOKEN]
    
    @property
    def eos_idx(self) -> int:
        return self.token2idx[self.EOS_TOKEN]
    
    @property
    def unk_idx(self) -> int:
        return self.token2idx[self.UNK_TOKEN]
    
    @property
    def vocab_size(self) -> int:
        return len(self.token2idx)
    
    def get_lang_token_id(self, lang: str) -> int:
        """获取语言标识token的ID"""
        lang_token = f'<{lang}>'
        return self.token2idx.get(lang_token, self.unk_idx)
    
    def tokenize(self, text: str) -> List[str]:
        """
        简单的字符级+空格分词
        
        对于中文和日语，使用字符级分词
        对于英语，使用空格分词
        """
        tokens = []
        current_word = []
        
        for char in text.strip():
            # 检查是否为CJK字符（中日韩）
            if self._is_cjk_character(char):
                # 如果有累积的单词，先添加
                if current_word:
                    tokens.append(''.join(current_word))
                    current_word = []
                # CJK字符单独作为token
                tokens.append(char)
            elif char.isspace():
                # 空格分隔
                if current_word:
                    tokens.append(''.join(current_word))
                    current_word = []
            else:
                # 累积非CJK字符
                current_word.append(char)
        
        # 添加最后累积的单词
        if current_word:
            tokens.append(''.join(current_word))
        
        return tokens
    
    def _is_cjk_character(self, char: str) -> bool:
        """检查是否为CJK字符"""
        cp = ord(char)
        # CJK统一表意文字
        if ((cp >= 0x4E00 and cp <= 0x9FFF) or  # CJK基本
            (cp >= 0x3400 and cp <= 0x4DBF) or  # CJK扩展A
            (cp >= 0x20000 and cp <= 0x2A6DF) or  # CJK扩展B
            (cp >= 0x2A700 and cp <= 0x2B73F) or  # CJK扩展C
            (cp >= 0x2B740 and cp <= 0x2B81F) or  # CJK扩展D
            (cp >= 0x2B820 and cp <= 0x2CEAF) or  # CJK扩展E
            (cp >= 0xF900 and cp <= 0xFAFF) or  # CJK兼容
            (cp >= 0x2F800 and cp <= 0x2FA1F) or  # CJK兼容补充
            # 日语假名
            (cp >= 0x3040 and cp <= 0x309F) or  # 平假名
            (cp >= 0x30A0 and cp <= 0x30FF) or  # 片假名
            (cp >= 0xFF65 and cp <= 0xFF9F)):   # 半角片假名
            return True
        return False
    
    def build_vocab(self, texts: List[str]):
        """
        从文本构建词汇表
        
        Args:
            texts: 文本列表
        """
        # 统计词频
        counter = Counter()
        for text in texts:
            tokens = self.tokenize(text)
            counter.update(tokens)
        
        # 过滤低频词
        counter = {token: freq for token, freq in counter.items() 
                  if freq >= self.min_freq}
        
        # 按频率排序
        sorted_tokens = sorted(counter.items(), key=lambda x: x[1], reverse=True)
        
        # 限制词汇表大小
        sorted_tokens = sorted_tokens[:self.max_vocab_size - len(self.special_tokens)]
        
        # 构建词汇表
        self.token2idx = {token: idx for idx, token in enumerate(self.special_tokens)}
        for token, _ in sorted_tokens:
            if token not in self.token2idx:
                self.token2idx[token] = len(self.token2idx)
        
        self.idx2token = {idx: token for token, idx in self.token2idx.items()}
    
    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False
    ) -> List[int]:
        """
        将文本编码为token ID列表
        
        Args:
            text: 输入文本
            add_bos: 是否添加BOS token
            add_eos: 是否添加EOS token
        
        Returns:
            token ID列表
        """
        tokens = self.tokenize(text)
        ids = [self.token2idx.get(token, self.unk_idx) for token in tokens]
        
        if add_bos:
            ids = [self.bos_idx] + ids
        if add_eos:
            ids = ids + [self.eos_idx]
        
        return ids
    
    def decode(
        self,
        ids: List[int],
        skip_special_tokens: bool = True
    ) -> str:
        """
        将token ID列表解码为文本
        
        Args:
            ids: token ID列表
            skip_special_tokens: 是否跳过特殊token
        
        Returns:
            解码后的文本
        """
        tokens = []
        for idx in ids:
            token = self.idx2token.get(idx, self.UNK_TOKEN)
            if skip_special_tokens and token in self.special_tokens:
                continue
            tokens.append(token)
        
        # 智能拼接：CJK字符不加空格
        result = []
        for i, token in enumerate(tokens):
            if i > 0 and not self._is_cjk_token(tokens[i-1]) and not self._is_cjk_token(token):
                result.append(' ')
            result.append(token)
        
        return ''.join(result)
    
    def _is_cjk_token(self, token: str) -> bool:
        """检查token是否为CJK token"""
        return len(token) == 1 and self._is_cjk_character(token)
    
    def save_vocab(self, filepath: Union[str, Path]):
        """保存词汇表"""
        filepath = Path(filepath)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump({
                'token2idx': self.token2idx,
                'special_tokens': self.special_tokens,
                'max_vocab_size': self.max_vocab_size,
                'min_freq': self.min_freq,
                'include_lang_tokens': self.include_lang_tokens
            }, f, ensure_ascii=False, indent=2)
    
    def load_vocab(self, filepath: Union[str, Path]):
        """加载词汇表"""
        filepath = Path(filepath)
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.token2idx = data['token2idx']
        self.idx2token = {int(idx): token for token, idx in self.token2idx.items()}
        self.special_tokens = data.get('special_tokens', self.special_tokens)
        self.max_vocab_size = data.get('max_vocab_size', self.max_vocab_size)
        self.min_freq = data.get('min_freq', self.min_freq)
        self.include_lang_tokens = data.get('include_lang_tokens', True)


class MultilingualTokenizer:
    """
    多语言分词器 - 支持共享词汇表
    
    适用于多语言→英语的翻译任务，使用统一的词汇表处理所有语言。
    
    Args:
        vocab_file: 共享词汇表文件路径（可选）
        max_vocab_size: 最大词汇表大小
        min_freq: 最小词频
    """
    
    def __init__(
        self,
        vocab_file: Optional[Union[str, Path]] = None,
        max_vocab_size: int = 50000,
        min_freq: int = 1
    ):
        self.base_tokenizer = SimpleTokenizer(
            vocab_file=vocab_file,
            max_vocab_size=max_vocab_size,
            min_freq=min_freq,
            include_lang_tokens=True
        )
    
    @property
    def vocab_size(self) -> int:
        return self.base_tokenizer.vocab_size
    
    @property
    def pad_idx(self) -> int:
        return self.base_tokenizer.pad_idx
    
    @property
    def bos_idx(self) -> int:
        return self.base_tokenizer.bos_idx
    
    @property
    def eos_idx(self) -> int:
        return self.base_tokenizer.eos_idx
    
    @property
    def unk_idx(self) -> int:
        return self.base_tokenizer.unk_idx
    
    def build_vocab_from_files(
        self,
        file_paths: List[str],
        languages: Optional[List[str]] = None
    ):
        """
        从多个文件构建共享词汇表
        
        Args:
            file_paths: 文件路径列表
            languages: 对应的语言代码列表（可选，用于日志）
        """
        all_texts = []
        
        for i, fp in enumerate(file_paths):
            lang = languages[i] if languages else f"file_{i}"
            texts = Path(fp).read_text(encoding='utf-8').strip().split('\n')
            all_texts.extend(texts)
            print(f"[Vocab] 加载 {lang}: {len(texts)} 行")
        
        self.base_tokenizer.build_vocab(all_texts)
        print(f"[Vocab] 总词汇量: {self.vocab_size}")
    
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        return self.base_tokenizer.encode(text, add_bos, add_eos)
    
    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return self.base_tokenizer.decode(ids, skip_special_tokens)
    
    def tokenize(self, text: str) -> List[str]:
        return self.base_tokenizer.tokenize(text)
    
    def save_vocab(self, filepath: Union[str, Path]):
        self.base_tokenizer.save_vocab(filepath)
    
    def load_vocab(self, filepath: Union[str, Path]):
        self.base_tokenizer.load_vocab(filepath)
