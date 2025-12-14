# MoE Translation

**模块化、可热插拔、易扩展的多任务机器翻译系统**

## ✨ 核心特性

- 🏗️ **模块化架构** - 清晰分层，组件独立
- 🔌 **热插拔组件** - 配置驱动，零代码切换
- 🚀 **易于扩展** - 3行代码添加新组件
- 🎯 **MoE专家系统** - 任务特化，专家路由
- 🔄 **RoPE位置编码** - 长序列建模
- 🖥️ **SLURM支持** - 完整集群训练

## 📦 项目结构

```
MoETranslation/
├── core/                # 核心模块
│   ├── models/         # 模型 (Transformer, Encoder, Decoder)
│   ├── modules/        # 可插拔组件
│   │   ├── attention/  # 注意力机制
│   │   ├── feedforward/# 前馈网络 (FFN, MoE, GLU)
│   │   ├── position/   # 位置编码 (RoPE, Sinusoidal)
│   │   ├── normalization/ # 归一化 (LayerNorm, RMSNorm)
│   │   └── activation/ # 激活函数
│   └── training/       # 训练组件 (Trainer, Loss)
├── data/               # 数据处理
├── utils/              # 工具 (Registry, Config, Device)
├── configs/            # 配置文件
├── scripts/            # 脚本
│   ├── train.py        # 训练
│   ├── inference.py    # 推理
│   ├── evaluate.py     # 评估
│   ├── test_gpu.sh     # GPU测试
│   └── train_job.sh    # SLURM作业
└── docs/               # 文档
```

## 🚀 快速开始

```bash
# 1. 安装环境
bash setup.sh

# 2. 测试GPU
srun -G 1 -N 1 bash scripts/test_gpu.sh

# 3. 训练模型
python scripts/train.py
# 或提交作业
sbatch scripts/train_job.sh
```

## 🔧 热插拔示例

修改配置文件即可切换组件：

```yaml
# configs/model_config.yaml

# 前馈网络: moe / ffn / glu_ffn
encoder_feedforward:
  type: moe
  num_experts: 4
  top_k: 2

# 归一化: layer_norm / rms_norm
norm:
  type: layer_norm

# 位置编码: RoPE / Sinusoidal
attention:
  use_rope: true
```

## 🔨 添加组件

```python
# 1. 实现
from core.modules.base import BaseFeedForward
from utils.registry import REGISTRY

@REGISTRY.register_module('my_ffn')
class MyFFN(BaseFeedForward):
    def forward(self, x, task_ids=None):
        return output, aux_loss

# 2. 注册
# core/modules/feedforward/__init__.py
from .my_ffn import MyFFN

# 3. 使用
encoder_feedforward:
  type: my_ffn
```

## 📊 可用组件

**注意力**: MultiHeadAttention, RoPEAttention  
**前馈**: FeedForward, GLU, GEGLU, MoE  
**位置编码**: Sinusoidal, Learnable, RoPE  
**归一化**: LayerNorm, RMSNorm  

## 📖 文档

- [快速开始](docs/QUICKSTART.md) - 安装和使用
- [架构设计](docs/ARCHITECTURE.md) - 系统架构
- [SLURM使用](docs/SLURM.md) - 集群作业

## 🖥️ 集群使用

```bash
# 查看任务
squeue -u $USER

# 提交训练
sbatch scripts/train_job.sh

# 查看日志
tail -f logs/train_*.log

# 取消任务
scancel <JOB_ID>
```

## 📄 许可证

MIT License
