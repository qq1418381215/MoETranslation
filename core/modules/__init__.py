"""
Pluggable Modules - 可热插拔组件
所有组件通过注册器实现热插拔
"""

# 导入所有子模块以触发注册
from . import attention
from . import feedforward
from . import position
from . import normalization
from . import activation

__all__ = [
    'attention',
    'feedforward',
    'position',
    'normalization',
    'activation',
]


