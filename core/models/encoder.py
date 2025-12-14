"""Transformer Encoder模块"""
import torch
import torch.nn as nn
from typing import Optional
from utils.registry import REGISTRY


class EncoderLayer(nn.Module):
    """
    Transformer Encoder层
    
    结构: 
        Multi-Head Self-Attention -> Add & Norm
        -> Feed-Forward (或MoE) -> Add & Norm
    
    Args:
        d_model: 模型维度
        num_heads: 注意力头数
        d_ff: 前馈网络维度
        dropout: dropout率
        attention_config: 注意力配置
        feedforward_config: 前馈网络配置（可以是MoE）
        norm_config: 归一化层配置
        pre_norm: 是否使用Pre-LN（True）还是Post-LN（False）
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        attention_config: Optional[dict] = None,
        feedforward_config: Optional[dict] = None,
        norm_config: Optional[dict] = None,
        pre_norm: bool = True
    ):
        super().__init__()
        self.pre_norm = pre_norm
        
        # 导入必要的模块
        from .attention import MultiHeadAttention
        from utils.registry import REGISTRY
        
        # 自注意力
        attention_config = attention_config or {'type': 'multi_head_attention'}
        if 'type' not in attention_config:
            attention_config['type'] = 'multi_head_attention'
        
        self.self_attn = REGISTRY.build(
            attention_config,
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # 前馈网络（可能是MoE）
        feedforward_config = feedforward_config or {'type': 'ffn'}
        if 'type' not in feedforward_config:
            feedforward_config['type'] = 'ffn'
        
        self.feedforward = REGISTRY.build(
            feedforward_config,
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout
        )
        
        # 归一化层
        norm_config = norm_config or {'type': 'layer_norm'}
        if 'type' not in norm_config:
            norm_config['type'] = 'layer_norm'
        
        self.norm1 = REGISTRY.build(norm_config, d_model=d_model)
        self.norm2 = REGISTRY.build(norm_config, d_model=d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None
    ) -> tuple:
        """
        前向传播
        
        Args:
            x: 输入 [batch_size, seq_len, d_model]
            mask: 注意力mask [batch_size, 1, 1, seq_len]
            task_ids: 任务ID（用于MoE）[batch_size]
        
        Returns:
            output: [batch_size, seq_len, d_model]
            aux_loss: 辅助损失（如果使用MoE）
        """
        aux_loss = 0.0
        
        # Self-Attention
        if self.pre_norm:
            # Pre-LN
            attn_output, _ = self.self_attn(
                self.norm1(x), self.norm1(x), self.norm1(x), mask
            )
            x = x + self.dropout(attn_output)
            
            # Feed-Forward
            ff_input = self.norm2(x)
        else:
            # Post-LN
            attn_output, _ = self.self_attn(x, x, x, mask)
            x = self.norm1(x + self.dropout(attn_output))
            ff_input = x
        
        # 前馈网络（可能返回aux_loss）
        if hasattr(self.feedforward, 'forward') and 'task_ids' in self.feedforward.forward.__code__.co_varnames:
            ff_output, ff_aux_loss = self.feedforward(ff_input, task_ids)
            aux_loss += ff_aux_loss
        else:
            ff_output = self.feedforward(ff_input)
        
        if self.pre_norm:
            x = x + self.dropout(ff_output)
        else:
            x = self.norm2(x + self.dropout(ff_output))
        
        return x, aux_loss


@REGISTRY.register_module('encoder')
class TransformerEncoder(nn.Module):
    """
    Transformer Encoder
    
    Args:
        num_layers: Encoder层数
        d_model: 模型维度
        num_heads: 注意力头数
        d_ff: 前馈网络维度
        dropout: dropout率
        attention_config: 注意力配置
        feedforward_config: 前馈网络配置
        norm_config: 归一化配置
        pre_norm: 是否使用Pre-LN
    """
    
    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        attention_config: Optional[dict] = None,
        feedforward_config: Optional[dict] = None,
        norm_config: Optional[dict] = None,
        pre_norm: bool = True
    ):
        super().__init__()
        
        # 创建多层Encoder
        self.layers = nn.ModuleList([
            EncoderLayer(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout=dropout,
                attention_config=attention_config,
                feedforward_config=feedforward_config,
                norm_config=norm_config,
                pre_norm=pre_norm
            )
            for _ in range(num_layers)
        ])
        
        # 最后的归一化层（Pre-LN时需要）
        self.pre_norm = pre_norm
        if pre_norm:
            norm_config = norm_config or {'type': 'layer_norm'}
            self.final_norm = REGISTRY.build(norm_config, d_model=d_model)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None
    ) -> tuple:
        """
        前向传播
        
        Args:
            x: 输入 [batch_size, seq_len, d_model]
            mask: padding mask [batch_size, 1, 1, seq_len]
            task_ids: 任务ID [batch_size]
        
        Returns:
            output: [batch_size, seq_len, d_model]
            total_aux_loss: 总辅助损失
        """
        total_aux_loss = 0.0
        
        for layer in self.layers:
            x, aux_loss = layer(x, mask, task_ids)
            total_aux_loss += aux_loss
        
        if self.pre_norm:
            x = self.final_norm(x)
        
        return x, total_aux_loss

