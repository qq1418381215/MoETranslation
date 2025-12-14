"""位置编码模块 - 支持RoPE和传统的Sinusoidal编码"""
import torch
import torch.nn as nn
import math
from typing import Tuple
from utils.registry import REGISTRY


@REGISTRY.register_module('rope')
class RotaryPositionEncoding(nn.Module):
    """
    旋转位置编码 (Rotary Position Embedding, RoPE)
    
    RoPE通过旋转变换将位置信息编码到query和key中，
    具有更好的外推性能和相对位置建模能力。
    
    Args:
        dim: 每个head的维度
        max_seq_len: 最大序列长度
        base: 旋转角度的基数，默认10000
    """
    
    def __init__(self, dim: int, max_seq_len: int = 2048, base: int = 10000):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        
        # 预计算旋转角度
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        
        # 预计算位置编码（可选，用于缓存）
        self._build_cache(max_seq_len)
    
    def _build_cache(self, seq_len: int):
        """预计算cos和sin值以加速推理"""
        t = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)  # [seq_len, dim//2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [seq_len, dim]
        
        self.register_buffer('cos_cached', emb.cos(), persistent=False)
        self.register_buffer('sin_cached', emb.sin(), persistent=False)
    
    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """将特征向量旋转，用于RoPE计算"""
        x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat([-x2, x1], dim=-1)
    
    def forward(self, q: torch.Tensor, k: torch.Tensor, 
                seq_len: int = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        对query和key应用旋转位置编码
        
        Args:
            q: query张量 [batch, num_heads, seq_len_q, head_dim]
            k: key张量 [batch, num_heads, seq_len_k, head_dim]
            seq_len: 序列长度（如果为None则从各自推断）
        
        Returns:
            (q_rotated, k_rotated): 应用RoPE后的query和key
        """
        q_len = q.shape[-2]
        k_len = k.shape[-2]
        
        # 如果序列长度超过缓存，重新构建
        max_len = max(q_len, k_len)
        if max_len > self.max_seq_len:
            self._build_cache(max_len)
            self.max_seq_len = max_len
        
        # 获取cos和sin值（分别处理q和k）
        cos_q = self.cos_cached[:q_len, :].unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len_q, dim]
        sin_q = self.sin_cached[:q_len, :].unsqueeze(0).unsqueeze(0)
        
        cos_k = self.cos_cached[:k_len, :].unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len_k, dim]
        sin_k = self.sin_cached[:k_len, :].unsqueeze(0).unsqueeze(0)
        
        # 应用旋转变换
        q_rot = (q * cos_q) + (self._rotate_half(q) * sin_q)
        k_rot = (k * cos_k) + (self._rotate_half(k) * sin_k)
        
        return q_rot, k_rot


@REGISTRY.register_module('sinusoidal')
class SinusoidalPositionEncoding(nn.Module):
    """
    传统的正弦余弦位置编码
    
    这是Transformer原始论文中使用的位置编码方式。
    
    Args:
        d_model: 模型维度
        max_seq_len: 最大序列长度
        dropout: dropout率
    """
    
    def __init__(self, d_model: int, max_seq_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_seq_len, d_model]
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        将位置编码加到输入上
        
        Args:
            x: 输入张量 [batch, seq_len, d_model]
        
        Returns:
            加上位置编码后的张量
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


@REGISTRY.register_module('learnable')
class LearnablePositionEncoding(nn.Module):
    """
    可学习的位置编码
    
    通过Embedding层学习位置信息。
    
    Args:
        max_seq_len: 最大序列长度
        d_model: 模型维度
        dropout: dropout率
    """
    
    def __init__(self, max_seq_len: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.position_embeddings = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.max_seq_len = max_seq_len
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        将位置编码加到输入上
        
        Args:
            x: 输入张量 [batch, seq_len, d_model]
        
        Returns:
            加上位置编码后的张量
        """
        seq_len = x.size(1)
        position_ids = torch.arange(seq_len, dtype=torch.long, device=x.device)
        position_ids = position_ids.unsqueeze(0).expand(x.size(0), -1)
        
        position_embeddings = self.position_embeddings(position_ids)
        x = x + position_embeddings
        return self.dropout(x)

