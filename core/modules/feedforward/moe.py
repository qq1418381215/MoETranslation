"""MoE (Mixture of Experts) 专家混合层"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
from utils.registry import REGISTRY


class Expert(nn.Module):
    """
    单个专家网络
    
    每个专家是一个独立的前馈网络，可以学习特定的模式。
    
    Args:
        d_model: 输入和输出维度
        d_ff: 中间层维度
        dropout: dropout率
    """
    
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入 [batch_size, seq_len, d_model]
        
        Returns:
            输出 [batch_size, seq_len, d_model]
        """
        x = self.w1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.w2(x)
        return x


class Router(nn.Module):
    """
    路由网络（门控网络）
    
    决定每个token应该由哪些专家处理。
    支持任务条件路由，可以根据任务ID引导不同的专家选择。
    
    Args:
        d_model: 输入维度
        num_experts: 专家数量
        num_tasks: 任务数量（用于任务条件路由）
        task_embedding_dim: 任务嵌入维度
    """
    
    def __init__(self, d_model: int, num_experts: int, 
                 num_tasks: int = 0, task_embedding_dim: int = 64):
        super().__init__()
        self.num_experts = num_experts
        self.num_tasks = num_tasks
        
        # 任务条件路由
        if num_tasks > 0:
            self.task_embedding = nn.Embedding(num_tasks, task_embedding_dim)
            self.gate = nn.Linear(d_model + task_embedding_dim, num_experts)
        else:
            self.gate = nn.Linear(d_model, num_experts)
    
    def forward(self, x: torch.Tensor, task_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算路由权重
        
        Args:
            x: 输入 [batch_size, seq_len, d_model]
            task_ids: 任务ID [batch_size] (可选)
        
        Returns:
            路由logits [batch_size, seq_len, num_experts]
        """
        batch_size, seq_len, _ = x.shape
        
        # 如果有任务ID，加入任务嵌入
        if task_ids is not None and self.num_tasks > 0:
            task_emb = self.task_embedding(task_ids)  # [batch_size, task_emb_dim]
            task_emb = task_emb.unsqueeze(1).expand(-1, seq_len, -1)  # [batch_size, seq_len, task_emb_dim]
            x = torch.cat([x, task_emb], dim=-1)
        
        logits = self.gate(x)  # [batch_size, seq_len, num_experts]
        return logits


@REGISTRY.register_module('moe')
class MoELayer(nn.Module):
    """
    MoE（专家混合）层
    
    使用Top-K路由机制，每个token只激活K个专家，实现稀疏激活。
    支持任务条件路由和负载均衡。
    
    Args:
        d_model: 输入和输出维度
        d_ff: 专家网络的中间层维度
        num_experts: 专家数量
        top_k: 每个token激活的专家数量
        dropout: dropout率
        num_tasks: 任务数量（0表示不使用任务条件路由）
        capacity_factor: 容量因子，用于负载均衡
        drop_tokens: 是否丢弃超出容量的token
    """
    
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 8,
        top_k: int = 2,
        dropout: float = 0.1,
        num_tasks: int = 0,
        capacity_factor: float = 1.25,
        drop_tokens: bool = False
    ):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor
        self.drop_tokens = drop_tokens
        
        # 创建多个专家
        self.experts = nn.ModuleList([
            Expert(d_model, d_ff, dropout) for _ in range(num_experts)
        ])
        
        # 路由网络
        self.router = Router(d_model, num_experts, num_tasks)
        
        # 用于计算负载均衡损失
        self.register_buffer('expert_usage', torch.zeros(num_experts))
    
    def _compute_routing_weights(
        self, 
        logits: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        计算Top-K路由权重
        
        Args:
            logits: 路由logits [batch_size, seq_len, num_experts]
        
        Returns:
            weights: Top-K专家权重 [batch_size, seq_len, top_k]
            selected_experts: 选中的专家索引 [batch_size, seq_len, top_k]
            router_probs: 所有专家的概率 [batch_size, seq_len, num_experts]
        """
        # 计算softmax概率
        router_probs = F.softmax(logits, dim=-1)
        
        # 选择Top-K专家
        weights, selected_experts = torch.topk(router_probs, self.top_k, dim=-1)
        
        # 重新归一化权重
        weights = weights / weights.sum(dim=-1, keepdim=True)
        
        return weights, selected_experts, router_probs
    
    def _compute_load_balancing_loss(
        self, 
        router_probs: torch.Tensor, 
        selected_experts: torch.Tensor
    ) -> torch.Tensor:
        """
        计算负载均衡损失
        
        鼓励路由网络均匀地使用所有专家。
        
        Args:
            router_probs: 路由概率 [batch_size, seq_len, num_experts]
            selected_experts: 选中的专家 [batch_size, seq_len, top_k]
        
        Returns:
            负载均衡损失标量
        """
        # 计算每个专家被选中的频率
        expert_mask = F.one_hot(selected_experts, self.num_experts).float()
        expert_mask = expert_mask.sum(dim=-2)  # [batch_size, seq_len, num_experts]
        
        # 平均频率
        tokens_per_expert = expert_mask.mean(dim=[0, 1])  # [num_experts]
        
        # 平均路由概率
        router_prob_per_expert = router_probs.mean(dim=[0, 1])  # [num_experts]
        
        # 负载均衡损失：频率 * 概率，希望它们都接近1/num_experts
        loss = (tokens_per_expert * router_prob_per_expert).sum() * self.num_experts
        
        return loss
    
    def forward(
        self, 
        x: torch.Tensor, 
        task_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入 [batch_size, seq_len, d_model]
            task_ids: 任务ID [batch_size] (可选)
        
        Returns:
            output: 输出 [batch_size, seq_len, d_model]
            aux_loss: 辅助损失（负载均衡损失）
        """
        batch_size, seq_len, d_model = x.shape
        
        # 路由
        logits = self.router(x, task_ids)
        weights, selected_experts, router_probs = self._compute_routing_weights(logits)
        
        # 计算负载均衡损失
        aux_loss = self._compute_load_balancing_loss(router_probs, selected_experts)
        
        # 初始化输出
        output = torch.zeros_like(x)
        
        # 对每个专家计算输出
        for expert_idx in range(self.num_experts):
            # 找到使用这个专家的所有位置
            expert_mask = (selected_experts == expert_idx).any(dim=-1)  # [batch_size, seq_len]
            
            if expert_mask.any():
                # 获取这个专家对应的权重
                expert_weights = torch.where(
                    selected_experts == expert_idx,
                    weights,
                    torch.zeros_like(weights)
                ).sum(dim=-1, keepdim=True)  # [batch_size, seq_len, 1]
                
                # 专家计算
                expert_output = self.experts[expert_idx](x)
                
                # 加权累加
                output = output + expert_weights * expert_output
        
        return output, aux_loss


@REGISTRY.register_module('task_specific_moe')
class TaskSpecificMoE(MoELayer):
    """
    任务特定的MoE层
    
    为不同任务分配不同的专家子集，增强任务特化能力。
    
    Args:
        task_expert_map: 任务到专家的映射，例如 {0: [0,1,2], 1: [3,4,5]}
        其他参数同MoELayer
    """
    
    def __init__(self, task_expert_map: dict, **kwargs):
        super().__init__(**kwargs)
        self.task_expert_map = task_expert_map
    
    def forward(
        self, 
        x: torch.Tensor, 
        task_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播，限制每个任务只能使用指定的专家
        
        Args:
            x: 输入 [batch_size, seq_len, d_model]
            task_ids: 任务ID [batch_size] (必需)
        
        Returns:
            output: 输出 [batch_size, seq_len, d_model]
            aux_loss: 辅助损失
        """
        if task_ids is None:
            raise ValueError("TaskSpecificMoE requires task_ids")
        
        # 获取路由logits
        logits = self.router(x, task_ids)
        
        # 为每个任务mask掉不可用的专家
        batch_size, seq_len, num_experts = logits.shape
        mask = torch.full_like(logits, float('-inf'))
        
        for batch_idx, task_id in enumerate(task_ids):
            task_id = task_id.item()
            if task_id in self.task_expert_map:
                available_experts = self.task_expert_map[task_id]
                mask[batch_idx, :, available_experts] = 0
        
        logits = logits + mask
        
        # 其余计算同基类
        weights, selected_experts, router_probs = self._compute_routing_weights(logits)
        aux_loss = self._compute_load_balancing_loss(router_probs, selected_experts)
        
        output = torch.zeros_like(x)
        for expert_idx in range(self.num_experts):
            expert_mask = (selected_experts == expert_idx).any(dim=-1)
            if expert_mask.any():
                expert_weights = torch.where(
                    selected_experts == expert_idx,
                    weights,
                    torch.zeros_like(weights)
                ).sum(dim=-1, keepdim=True)
                expert_output = self.experts[expert_idx](x)
                output = output + expert_weights * expert_output
        
        return output, aux_loss

