"""配置管理模块"""
import yaml
import json
from pathlib import Path
from typing import Any, Dict, Union


class Config:
    """
    配置管理类，支持从yaml/json文件加载配置
    
    使用方式:
        cfg = Config.from_file('config.yaml')
        print(cfg.model.d_model)
        print(cfg['model']['d_model'])
    """
    
    def __init__(self, cfg_dict: Dict[str, Any]):
        self._cfg_dict = cfg_dict
    
    def __getattr__(self, name: str) -> Any:
        if name.startswith('_'):
            return super().__getattribute__(name)
        
        if name not in self._cfg_dict:
            raise AttributeError(f'配置中不存在 {name}')
        
        value = self._cfg_dict[name]
        if isinstance(value, dict):
            return Config(value)
        return value
    
    def __getitem__(self, key: str) -> Any:
        value = self._cfg_dict[key]
        if isinstance(value, dict):
            return Config(value)
        return value
    
    def get(self, key: str, default: Any = None) -> Any:
        """安全获取配置项"""
        try:
            return self[key]
        except KeyError:
            return default
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return self._cfg_dict
    
    def __repr__(self) -> str:
        return f'Config({self._cfg_dict})'
    
    @classmethod
    def from_file(cls, filepath: Union[str, Path]) -> 'Config':
        """从文件加载配置"""
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f'配置文件不存在: {filepath}')
        
        with open(filepath, 'r', encoding='utf-8') as f:
            if filepath.suffix in ['.yaml', '.yml']:
                cfg_dict = yaml.safe_load(f)
            elif filepath.suffix == '.json':
                cfg_dict = json.load(f)
            else:
                raise ValueError(f'不支持的配置文件格式: {filepath.suffix}')
        
        return cls(cfg_dict)
    
    @classmethod
    def from_dict(cls, cfg_dict: Dict[str, Any]) -> 'Config':
        """从字典创建配置"""
        return cls(cfg_dict)
    
    def save(self, filepath: Union[str, Path]):
        """保存配置到文件"""
        filepath = Path(filepath)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            if filepath.suffix in ['.yaml', '.yml']:
                yaml.dump(self._cfg_dict, f, default_flow_style=False)
            elif filepath.suffix == '.json':
                json.dump(self._cfg_dict, f, indent=2, ensure_ascii=False)
            else:
                raise ValueError(f'不支持的配置文件格式: {filepath.suffix}')

