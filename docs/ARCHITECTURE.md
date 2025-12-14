# 架构设计

## 核心设计

### 分层架构

```
┌─────────────────────────────────┐
│     Application (应用层)         │
│   scripts/train.py              │
│   scripts/inference.py          │
└──────────────┬──────────────────┘
               │
┌──────────────▼──────────────────┐
│      Core (核心层)               │
│  ┌────────────────────────┐    │
│  │  Models (模型)          │    │
│  │  • Transformer          │    │
│  │  • Encoder/Decoder      │    │
│  └────────────────────────┘    │
│  ┌────────────────────────┐    │
│  │  Pluggable Modules      │    │
│  │  • Attention            │    │
│  │  • FeedForward          │    │
│  │  • Position             │    │
│  │  • Normalization        │    │
│  └────────────────────────┘    │
│  ┌────────────────────────┐    │
│  │  Training               │    │
│  │  • Trainer              │    │
│  │  • Loss                 │    │
│  └────────────────────────┘    │
└──────────────┬──────────────────┘
               │
┌──────────────▼──────────────────┐
│   Infrastructure (基础设施层)    │
│  • Registry (注册器)             │
│  • Config (配置管理)             │
│  • Device (设备管理)             │
└─────────────────────────────────┘
```

## 热插拔机制

### 注册器模式

```python
# 1. 定义组件
@REGISTRY.register_module('my_component')
class MyComponent(BaseComponent):
    def forward(self, x):
        return x

# 2. 配置选择
config.yaml:
  component:
    type: my_component

# 3. 自动构建
component = REGISTRY.build(config.component)
```

## 组件接口

### 注意力机制

```python
class BaseAttention:
    def forward(query, key, value, mask) -> (output, weights)
```

### 前馈网络

```python
class BaseFeedForward:
    def forward(x, task_ids) -> (output, aux_loss)
```

### 位置编码

```python
class BasePositionEncoding:
    def forward(x, start_pos) -> output
```

## 扩展指南

### 添加新组件

```python
# core/modules/feedforward/my_ffn.py
from ..base import BaseFeedForward
from utils.registry import REGISTRY

@REGISTRY.register_module('my_ffn')
class MyFFN(BaseFeedForward):
    def __init__(self, d_model, d_ff, **kwargs):
        super().__init__(**kwargs)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
    
    def forward(self, x, task_ids=None):
        return self.fc2(F.relu(self.fc1(x))), 0.0
```

```python
# core/modules/feedforward/__init__.py
from .my_ffn import MyFFN
```

```yaml
# configs/model_config.yaml
encoder_feedforward:
  type: my_ffn
  d_ff: 2048
```

## 配置系统

### 配置文件结构

```yaml
model:
  d_model: 256
  num_encoder_layers: 3

encoder_feedforward:
  type: moe          # 组件类型
  num_experts: 4     # 组件参数
  top_k: 2

attention:
  use_rope: true

norm:
  type: layer_norm
```

## 可用组件

| 类型 | 组件 |
|------|------|
| 注意力 | MultiHeadAttention, RoPEAttention |
| 前馈网络 | FeedForward, GLU, GEGLU, MoE |
| 位置编码 | Sinusoidal, Learnable, RoPE |
| 归一化 | LayerNorm, RMSNorm |
| 激活函数 | ReLU, GELU, Swish, GLU |

更多详情查看 [QUICKSTART.md](QUICKSTART.md)
