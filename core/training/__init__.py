"""
Training Module - 训练组件
包含训练器、损失函数、优化器等
"""

from .trainer import Trainer
from .loss import LabelSmoothingLoss, MoELoss

__all__ = [
    'Trainer',
    'LabelSmoothingLoss',
    'MoELoss',
]
