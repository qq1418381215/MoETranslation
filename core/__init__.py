"""
MoE Translation - Core Module
核心模块：包含所有可热插拔的组件
"""

__version__ = "1.0.0"

# 导入所有模块以触发注册
from . import models
from . import modules
from . import training

__all__ = ['models', 'modules', 'training', '__version__']

