# 快速开始

## 安装

```bash
bash setup.sh
```

## 测试GPU

```bash
srun -G 1 -N 1 bash scripts/test_gpu.sh
```

## 训练

### 快速开始
```bash
python scripts/train.py
```

### SLURM作业
```bash
mkdir -p logs
sbatch scripts/train_job.sh
squeue -u $USER
tail -f logs/train_*.log
```

### 自定义配置
```bash
python scripts/train.py --config configs/my_config.yaml
```

## 推理

```bash
# 单句翻译
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --vocab vocab/vocab.json \
    --text "你好世界"

# 交互模式
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --vocab vocab/vocab.json \
    --interactive
```

## 配置

### 模型配置 (configs/model_config.yaml)

```yaml
model:
  d_model: 256              # 模型维度
  num_encoder_layers: 3     # 编码器层数
  num_decoder_layers: 3     # 解码器层数
  num_heads: 8
  d_ff: 1024

encoder_feedforward:
  type: moe                 # 前馈网络类型
  num_experts: 4
  top_k: 2

attention:
  use_rope: true            # 使用RoPE

norm:
  type: layer_norm          # 归一化类型
```

### 训练配置 (configs/training_config.yaml)

```yaml
data:
  batch_size: 32
  max_len: 128

training:
  num_epochs: 50
  device: cuda

optimizer:
  lr: 0.0001

loss:
  label_smoothing: 0.1
  aux_loss_weight: 0.01
```

## 热插拔

只需修改配置文件：

```yaml
# 切换前馈网络
encoder_feedforward:
  type: moe      # 或 ffn, glu_ffn, geglu_ffn

# 切换归一化
norm:
  type: layer_norm  # 或 rms_norm

# 切换位置编码
attention:
  use_rope: true    # 或 false
```

## 常用命令

```bash
# 查看任务
squeue -u $USER

# 取消任务
scancel <JOB_ID>

# 查看节点
sinfo

# GPU监控
nvidia-smi
```

## 故障排除

### GPU不可用
确保在GPU节点运行：
```bash
srun -G 1 -N 1 python scripts/train.py
```

### 内存不足
减小模型或batch_size：
```yaml
model:
  d_model: 128
data:
  batch_size: 16
```

### 导入错误
使用新的导入路径：
```python
from core.models import MoETransformer  # 正确
```

更多信息查看 [架构文档](ARCHITECTURE.md) 和 [SLURM指南](SLURM.md)
