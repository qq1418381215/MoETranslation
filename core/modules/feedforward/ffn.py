"""前馈网络模块"""
import torch
import torch.nn as nn
from utils.registry import REGISTRY


@REGISTRY.register_module('ffn')
class FeedForward(nn.Module):
    """
    标准的前馈神经网络（Position-wise Feed-Forward Network）
    
    结构: Linear -> ReLU -> Dropout -> Linear -> Dropout
    
    Args:
        d_model: 输入和输出维度
        d_ff: 中间层维度，通常是d_model的4倍
        dropout: dropout率
    """
    
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.ReLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 [batch, seq_len, d_model]
        
        Returns:
            输出张量 [batch, seq_len, d_model]
        """
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout1(x)
        x = self.linear2(x)
        x = self.dropout2(x)
        return x


@REGISTRY.register_module('glu_ffn')
class GLUFeedForward(nn.Module):
    """
    基于GLU (Gated Linear Unit) 的前馈网络
    
    GLU使用门控机制，通常比标准FFN效果更好。
    结构: Linear -> (GLU) -> Dropout -> Linear -> Dropout
    
    Args:
        d_model: 输入和输出维度
        d_ff: 中间层维度
        dropout: dropout率
        activation: 激活函数类型 ('gelu', 'relu', 'swish')
    """
    
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1, 
                 activation: str = 'gelu'):
        super().__init__()
        # GLU需要两个线性层用于门控
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_model, d_ff)
        self.w3 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        
        # 选择激活函数
        if activation == 'gelu':
            self.activation = nn.GELU()
        elif activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'swish':
            self.activation = nn.SiLU()
        else:
            raise ValueError(f'不支持的激活函数: {activation}')
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 [batch, seq_len, d_model]
        
        Returns:
            输出张量 [batch, seq_len, d_model]
        """
        # GLU: (W1*x) * sigmoid(W2*x) 或使用其他激活函数
        gate = self.activation(self.w1(x))
        x = gate * self.w2(x)
        x = self.dropout(x)
        x = self.w3(x)
        x = self.dropout(x)
        return x


@REGISTRY.register_module('geglu_ffn')  
class GEGLUFeedForward(nn.Module):
    """
    GEGLU (Gated GELU) 前馈网络
    
    这是GLU的一个变体，使用GELU作为门控激活函数。
    在某些任务上表现优于标准GLU。
    
    Args:
        d_model: 输入和输出维度
        d_ff: 中间层维度
        dropout: dropout率
    """
    
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        # GEGLU需要的维度稍大
        self.w1 = nn.Linear(d_model, d_ff * 2)
        self.w2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.gelu = nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 [batch, seq_len, d_model]
        
        Returns:
            输出张量 [batch, seq_len, d_model]
        """
        x = self.w1(x)
        # 分割为两部分: value和gate
        x, gate = x.chunk(2, dim=-1)
        x = x * self.gelu(gate)  # GEGLU
        x = self.dropout(x)
        x = self.w2(x)
        x = self.dropout(x)
        return x

