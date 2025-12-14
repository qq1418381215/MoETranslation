"""词嵌入模块"""
import torch
import torch.nn as nn
import math
from utils.registry import REGISTRY


@REGISTRY.register_module('embedding')
class TokenEmbedding(nn.Module):
    """
    Token嵌入层，支持缩放
    
    Args:
        vocab_size: 词汇表大小
        d_model: 嵌入维度
        padding_idx: padding的索引
        scale_embedding: 是否缩放嵌入（Transformer论文中使用）
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        padding_idx: int = 0,
        scale_embedding: bool = True
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.d_model = d_model
        self.scale_embedding = scale_embedding
        
        # 初始化
        nn.init.normal_(self.embedding.weight, mean=0, std=d_model**-0.5)
        if padding_idx is not None:
            nn.init.constant_(self.embedding.weight[padding_idx], 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: token索引 [batch_size, seq_len]
        
        Returns:
            嵌入向量 [batch_size, seq_len, d_model]
        """
        embedding = self.embedding(x)
        if self.scale_embedding:
            embedding = embedding * math.sqrt(self.d_model)
        return embedding

