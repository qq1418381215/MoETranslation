"""设备管理工具模块"""
import torch


def get_device(preferred_device: str = None, verbose: bool = True):
    """
    获取最佳可用设备
    
    Args:
        preferred_device: 首选设备 ('cuda' 或 'cpu')，如果为None则自动选择
        verbose: 是否打印设备信息
    
    Returns:
        torch.device: 设备对象
    """
    if preferred_device is None:
        preferred_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    if preferred_device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        if verbose:
            print(f'✅ 使用GPU: {torch.cuda.get_device_name(0)}')
            print(f'   显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
            print(f'   CUDA版本: {torch.version.cuda}')
    else:
        device = torch.device('cpu')
        if verbose:
            if preferred_device == 'cuda':
                print('⚠️  警告: 未检测到GPU，使用CPU训练（速度会很慢）')
            else:
                print(f'使用设备: {device}')
    
    return device


def move_to_device(obj, device: torch.device):
    """
    将对象移动到指定设备（支持tensor、模型、字典等）
    
    Args:
        obj: 要移动的对象
        device: 目标设备
    
    Returns:
        移动后的对象
    """
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    elif isinstance(obj, torch.nn.Module):
        return obj.to(device)
    elif isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return type(obj)(move_to_device(item, device) for item in obj)
    else:
        return obj

