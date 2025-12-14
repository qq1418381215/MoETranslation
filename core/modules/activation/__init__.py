"""
Activation Functions - 激活函数
支持各种激活函数
"""

import torch
import torch.nn as nn
from ..base import BaseActivation
from utils.registry import REGISTRY


@REGISTRY.register_module('relu')
class ReLU(BaseActivation):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x)


@REGISTRY.register_module('gelu')
class GELU(BaseActivation):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.gelu(x)


@REGISTRY.register_module('swish')
class Swish(BaseActivation):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


@REGISTRY.register_module('glu')
class GLU(BaseActivation):
    """Gated Linear Unit"""
    def __init__(self, dim: int = -1, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.glu(x, dim=self.dim)


__all__ = ['ReLU', 'GELU', 'Swish', 'GLU']


