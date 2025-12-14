"""损失函数模块"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelSmoothingLoss(nn.Module):
    """
    标签平滑损失
    
    通过平滑真实标签，减少过拟合，提高泛化能力。
    
    Args:
        num_classes: 类别数（词汇表大小）
        smoothing: 平滑系数，通常在0.1左右
        ignore_index: 忽略的索引（通常是padding）
    """
    
    def __init__(self, num_classes: int, smoothing: float = 0.1, ignore_index: int = 0):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.ignore_index = ignore_index
        self.confidence = 1.0 - smoothing
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        计算标签平滑损失
        
        Args:
            pred: 预测logits [batch_size, seq_len, num_classes] 或 [batch_size * seq_len, num_classes]
            target: 真实标签 [batch_size, seq_len] 或 [batch_size * seq_len]
        
        Returns:
            损失标量
        """
        # 展平
        if pred.dim() == 3:
            pred = pred.view(-1, pred.size(-1))
        if target.dim() == 2:
            target = target.view(-1)
        
        # 计算log_softmax
        log_probs = F.log_softmax(pred, dim=-1)
        
        # 创建平滑标签
        with torch.no_grad():
            # 创建one-hot编码
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
            
            # 忽略padding
            mask = (target != self.ignore_index)
            true_dist = true_dist * mask.unsqueeze(1)
        
        # 计算KL散度
        loss = -(true_dist * log_probs).sum(dim=-1)
        
        # 只计算非padding位置的损失
        mask = (target != self.ignore_index)
        loss = loss.masked_select(mask).mean()
        
        return loss


class MoELoss(nn.Module):
    """
    MoE总损失
    
    包括翻译损失和辅助损失（负载均衡等）
    
    Args:
        translation_loss: 翻译损失函数
        aux_loss_weight: 辅助损失的权重
    """
    
    def __init__(self, translation_loss: nn.Module, aux_loss_weight: float = 0.01):
        super().__init__()
        self.translation_loss = translation_loss
        self.aux_loss_weight = aux_loss_weight
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        aux_loss: torch.Tensor
    ) -> tuple:
        """
        计算总损失
        
        Args:
            pred: 预测logits
            target: 真实标签
            aux_loss: 辅助损失（MoE的负载均衡损失）
        
        Returns:
            total_loss: 总损失
            trans_loss: 翻译损失
            weighted_aux_loss: 加权后的辅助损失
        """
        trans_loss = self.translation_loss(pred, target)
        weighted_aux_loss = self.aux_loss_weight * aux_loss
        total_loss = trans_loss + weighted_aux_loss
        
        return total_loss, trans_loss, weighted_aux_loss

