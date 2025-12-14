"""注意力机制模块 - 集成RoPE位置编码"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple
from utils.registry import REGISTRY


@REGISTRY.register_module('multi_head_attention')
class MultiHeadAttention(nn.Module):
    """
    多头注意力机制，支持集成RoPE位置编码
    
    Args:
        d_model: 模型维度
        num_heads: 注意力头数
        dropout: dropout率
        use_rope: 是否使用RoPE位置编码
        rope_config: RoPE配置（当use_rope=True时使用）
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_rope: bool = True,
        rope_config: Optional[dict] = None
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model必须能被num_heads整除"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = math.sqrt(self.head_dim)
        self.use_rope = use_rope
        
        # Q, K, V投影
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
        # RoPE位置编码
        if use_rope:
            rope_config = rope_config or {}
            from ..position import RotaryPositionEncoding
            self.rope = RotaryPositionEncoding(
                dim=self.head_dim,
                max_seq_len=rope_config.get('max_seq_len', 2048),
                base=rope_config.get('base', 10000)
            )
        else:
            self.rope = None
    
    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        分割为多个注意力头
        
        Args:
            x: [batch_size, seq_len, d_model]
        
        Returns:
            [batch_size, num_heads, seq_len, head_dim]
        """
        batch_size, seq_len, _ = x.shape
        x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)
        return x.transpose(1, 2)
    
    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        合并多个注意力头
        
        Args:
            x: [batch_size, num_heads, seq_len, head_dim]
        
        Returns:
            [batch_size, seq_len, d_model]
        """
        batch_size, _, seq_len, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch_size, seq_len, self.d_model)
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        多头注意力前向传播
        
        Args:
            query: [batch_size, seq_len_q, d_model]
            key: [batch_size, seq_len_k, d_model]
            value: [batch_size, seq_len_v, d_model]
            mask: [batch_size, 1, seq_len_q, seq_len_k] 或 [batch_size, seq_len_q, seq_len_k]
            return_attention: 是否返回注意力权重
        
        Returns:
            output: [batch_size, seq_len_q, d_model]
            attention_weights: [batch_size, num_heads, seq_len_q, seq_len_k] (可选)
        """
        batch_size = query.size(0)
        
        # 线性投影
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)
        
        # 分割头
        q = self._split_heads(q)  # [batch, num_heads, seq_len_q, head_dim]
        k = self._split_heads(k)  # [batch, num_heads, seq_len_k, head_dim]
        v = self._split_heads(v)  # [batch, num_heads, seq_len_v, head_dim]
        
        # 应用RoPE位置编码
        if self.use_rope and self.rope is not None:
            q, k = self.rope(q, k)
        
        # 计算注意力分数
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        # [batch, num_heads, seq_len_q, seq_len_k]
        
        # 应用mask
        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)  # [batch, 1, seq_len_q, seq_len_k]
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 应用注意力权重
        context = torch.matmul(attention_weights, v)
        # [batch, num_heads, seq_len_q, head_dim]
        
        # 合并头
        context = self._merge_heads(context)
        # [batch, seq_len_q, d_model]
        
        # 输出投影
        output = self.out_proj(context)
        output = self.dropout(output)
        
        if return_attention:
            return output, attention_weights
        return output, None


@REGISTRY.register_module('flash_attention')
class FlashMultiHeadAttention(MultiHeadAttention):
    """
    Flash Attention实现（简化版）
    
    在实际应用中，应使用官方的flash-attention库获得最佳性能。
    这里提供一个接口兼容的版本。
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 可以在这里添加flash attention特定的初始化
        pass
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        使用优化的Flash Attention计算
        
        在实际中，这里应该调用flash_attn包的函数。
        这里使用标准实现作为fallback。
        """
        # TODO: 集成真正的flash attention
        # from flash_attn import flash_attn_func
        # output = flash_attn_func(q, k, v, ...)
        
        return super().forward(query, key, value, mask, return_attention)


def create_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """
    创建因果注意力mask（用于decoder自注意力）
    
    Args:
        seq_len: 序列长度
        device: 设备
    
    Returns:
        mask: [seq_len, seq_len] 下三角矩阵
    """
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
    return mask == 0


def create_padding_mask(seq: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
    """
    创建padding mask
    
    Args:
        seq: 序列 [batch_size, seq_len]
        pad_idx: padding的索引值
    
    Returns:
        mask: [batch_size, 1, 1, seq_len]
    """
    mask = (seq != pad_idx).unsqueeze(1).unsqueeze(2)
    return mask

