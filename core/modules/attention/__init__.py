"""
Attention Mechanisms - 注意力机制
支持多种注意力实现，通过注册器实现热插拔
"""

from .multi_head import MultiHeadAttention

__all__ = [
    'MultiHeadAttention',
]

