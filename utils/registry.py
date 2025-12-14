"""组件注册器 - 实现热插拔机制"""
import inspect
from typing import Dict, Any, Callable


class Registry:
    """
    组件注册器，支持模块的热插拔
    
    使用方式:
        @REGISTRY.register_module("rope")
        class RotaryPositionEncoding:
            pass
        
        # 通过配置创建实例
        module = REGISTRY.build("rope", **params)
    """
    
    def __init__(self, name: str):
        self._name = name
        self._module_dict: Dict[str, Callable] = {}
    
    def register_module(self, name: str = None, force: bool = False):
        """
        注册一个模块
        
        Args:
            name: 模块名称，如果为None则使用类名
            force: 是否强制覆盖已存在的模块
        """
        def _register(cls):
            module_name = name if name is not None else cls.__name__
            
            # 如果已经注册且是同一个类，直接返回（防止重复导入）
            if module_name in self._module_dict:
                if self._module_dict[module_name] is cls:
                    return cls
                if not force:
                    raise KeyError(f'{module_name} 已经注册在 {self._name} 中')
            
            self._module_dict[module_name] = cls
            return cls
        
        return _register
    
    def build(self, cfg: Dict[str, Any] or str, **kwargs):
        """
        根据配置构建模块实例
        
        Args:
            cfg: 配置字典（包含type字段）或直接的类型名称
            **kwargs: 额外的参数
        
        Returns:
            模块实例
        """
        if isinstance(cfg, str):
            module_type = cfg
            module_args = kwargs
        elif isinstance(cfg, dict):
            cfg = cfg.copy()
            module_type = cfg.pop('type')
            module_args = {**cfg, **kwargs}
        else:
            raise TypeError(f'cfg必须是str或dict类型，当前是: {type(cfg)}')
        
        if module_type not in self._module_dict:
            raise KeyError(
                f'{module_type} 未在 {self._name} 中注册。'
                f'可用的模块: {list(self._module_dict.keys())}'
            )
        
        module_cls = self._module_dict[module_type]
        
        # 过滤掉不在类构造函数中的参数
        if inspect.isclass(module_cls):
            sig = inspect.signature(module_cls.__init__)
            valid_params = set(sig.parameters.keys()) - {'self'}
            filtered_args = {k: v for k, v in module_args.items() 
                           if k in valid_params or 'kwargs' in sig.parameters}
            return module_cls(**filtered_args)
        else:
            return module_cls(**module_args)
    
    def get(self, name: str):
        """获取已注册的模块类"""
        return self._module_dict.get(name, None)
    
    def list_modules(self):
        """列出所有已注册的模块"""
        return list(self._module_dict.keys())


# 创建全局注册器实例
REGISTRY = Registry('global')

