"""
Base Classes for All Pluggable Modules
所有可插拔组件的基类
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Optional, Tuple, Dict, Any


class BaseModule(nn.Module, ABC):
    """所有可插拔组件的基类"""
    
    def __init__(self, **kwargs):
        super().__init__()
        self.config = kwargs
    
    @abstractmethod
    def forward(self, *args, **kwargs):
        """前向传播（子类必须实现）"""
        pass
    
    def get_config(self) -> Dict[str, Any]:
        """获取配置"""
        return self.config.copy()
    
    def extra_repr(self) -> str:
        """额外的字符串表示"""
        return f"config={self.config}"


class BaseAttention(BaseModule):
    """注意力机制基类"""
    
    @abstractmethod
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            query: [batch, seq_len, d_model]
            key: [batch, seq_len, d_model]
            value: [batch, seq_len, d_model]
            mask: [batch, seq_len, seq_len] or None
            
        Returns:
            output: [batch, seq_len, d_model]
            attention_weights: [batch, num_heads, seq_len, seq_len] or None
        """
        pass


class BaseFeedForward(BaseModule):
    """前馈网络基类"""
    
    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        task_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, float]:
        """
        Args:
            x: [batch, seq_len, d_model]
            task_ids: [batch] or None (for MoE)
            
        Returns:
            output: [batch, seq_len, d_model]
            aux_loss: float (0.0 for non-MoE)
        """
        pass


class BasePositionEncoding(BaseModule):
    """位置编码基类"""
    
    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        start_pos: int = 0
    ) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, d_model]
            start_pos: 起始位置（用于增量解码）
            
        Returns:
            output: [batch, seq_len, d_model]
        """
        pass


class BaseNormalization(BaseModule):
    """归一化层基类"""
    
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [..., d_model]
            
        Returns:
            output: [..., d_model]
        """
        pass


class BaseActivation(BaseModule):
    """激活函数基类"""
    
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: any shape
            
        Returns:
            output: same shape as input
        """
        pass


