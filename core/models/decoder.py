"""Transformer Decoder模块"""
import torch
import torch.nn as nn
from typing import Optional
from utils.registry import REGISTRY


class DecoderLayer(nn.Module):
    """
    Transformer Decoder层
    
    结构:
        Masked Multi-Head Self-Attention -> Add & Norm
        -> Cross-Attention -> Add & Norm
        -> Feed-Forward (或MoE) -> Add & Norm
    
    Args:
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
        
        from utils.registry import REGISTRY
        
        # 自注意力（带mask）
        attention_config = attention_config or {'type': 'multi_head_attention'}
        if 'type' not in attention_config:
            attention_config['type'] = 'multi_head_attention'
        
        self.self_attn = REGISTRY.build(
            attention_config,
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # 交叉注意力
        self.cross_attn = REGISTRY.build(
            attention_config,
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # 前馈网络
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
        self.norm3 = REGISTRY.build(norm_config, d_model=d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None
    ) -> tuple:
        """
        前向传播
        
        Args:
            x: decoder输入 [batch_size, tgt_len, d_model]
            encoder_output: encoder输出 [batch_size, src_len, d_model]
            tgt_mask: 目标序列的causal mask [batch_size, 1, tgt_len, tgt_len]
            memory_mask: encoder的padding mask [batch_size, 1, 1, src_len]
            task_ids: 任务ID [batch_size]
        
        Returns:
            output: [batch_size, tgt_len, d_model]
            aux_loss: 辅助损失
        """
        aux_loss = 0.0
        
        # Masked Self-Attention
        if self.pre_norm:
            attn_output, _ = self.self_attn(
                self.norm1(x), self.norm1(x), self.norm1(x), tgt_mask
            )
            x = x + self.dropout(attn_output)
            
            # Cross-Attention
            cross_output, _ = self.cross_attn(
                self.norm2(x), encoder_output, encoder_output, memory_mask
            )
            x = x + self.dropout(cross_output)
            
            # Feed-Forward
            ff_input = self.norm3(x)
        else:
            attn_output, _ = self.self_attn(x, x, x, tgt_mask)
            x = self.norm1(x + self.dropout(attn_output))
            
            cross_output, _ = self.cross_attn(x, encoder_output, encoder_output, memory_mask)
            x = self.norm2(x + self.dropout(cross_output))
            
            ff_input = x
        
        # 前馈网络
        if hasattr(self.feedforward, 'forward') and 'task_ids' in self.feedforward.forward.__code__.co_varnames:
            ff_output, ff_aux_loss = self.feedforward(ff_input, task_ids)
            aux_loss += ff_aux_loss
        else:
            ff_output = self.feedforward(ff_input)
        
        if self.pre_norm:
            x = x + self.dropout(ff_output)
        else:
            x = self.norm3(x + self.dropout(ff_output))
        
        return x, aux_loss


@REGISTRY.register_module('decoder')
class TransformerDecoder(nn.Module):
    """
    Transformer Decoder
    
    Args:
        num_layers: Decoder层数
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
        
        # 创建多层Decoder
        self.layers = nn.ModuleList([
            DecoderLayer(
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
        
        # 最后的归一化层
        self.pre_norm = pre_norm
        if pre_norm:
            norm_config = norm_config or {'type': 'layer_norm'}
            self.final_norm = REGISTRY.build(norm_config, d_model=d_model)
    
    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None
    ) -> tuple:
        """
        前向传播
        
        Args:
            x: decoder输入 [batch_size, tgt_len, d_model]
            encoder_output: encoder输出 [batch_size, src_len, d_model]
            tgt_mask: 目标序列mask [batch_size, 1, tgt_len, tgt_len]
            memory_mask: encoder的padding mask [batch_size, 1, 1, src_len]
            task_ids: 任务ID [batch_size]
        
        Returns:
            output: [batch_size, tgt_len, d_model]
            total_aux_loss: 总辅助损失
        """
        total_aux_loss = 0.0
        
        for layer in self.layers:
            x, aux_loss = layer(x, encoder_output, tgt_mask, memory_mask, task_ids)
            total_aux_loss += aux_loss
        
        if self.pre_norm:
            x = self.final_norm(x)
        
        return x, total_aux_loss

