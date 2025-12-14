"""归一化层模块"""
import torch
import torch.nn as nn
from utils.registry import REGISTRY


@REGISTRY.register_module('layer_norm')
class LayerNorm(nn.Module):
    """
    标准的Layer Normalization
    
    对每个样本的特征维度进行归一化。
    
    Args:
        d_model: 特征维度
        eps: 数值稳定性常数
    """
    
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 [batch, seq_len, d_model]
        
        Returns:
            归一化后的张量
        """
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta


@REGISTRY.register_module('rms_norm')
class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization
    
    RMSNorm是LayerNorm的简化版本，只进行缩放操作，
    计算效率更高，在大模型中越来越常用。
    
    Args:
        d_model: 特征维度
        eps: 数值稳定性常数
    """
    
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))
    
    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        """计算RMS归一化"""
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 [batch, seq_len, d_model]
        
        Returns:
            归一化后的张量
        """
        output = self._norm(x.float()).type_as(x)
        return output * self.weight

