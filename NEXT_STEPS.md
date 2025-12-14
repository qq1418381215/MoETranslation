# 🎯 下一步操作指南

## ✅ 当前状态

你已经完成：
- ✅ 数据预处理完成（2.9 GB，200万条数据）
- ✅ 词汇表已构建（vocab/shared_vocab.json）
- ✅ 缓存文件已生成（cache/preprocessed/）

## 🚀 现在开始训练

### 方式1：交互式训练（推荐测试）

快速验证一切正常：

```bash
srun -G 1 -N 1 python scripts/train_with_cache.py
```

**优点**：
- 立即看到输出
- 适合快速测试
- 可以随时中断

**缺点**：
- 终端关闭任务就停止
- 不适合长时间训练

### 方式2：提交SLURM作业（推荐生产）

长时间训练（推荐！）：

```bash
# 创建日志目录
mkdir -p logs

# 提交训练作业
sbatch scripts/train_job_with_cache.sh

# 查看任务状态
squeue -u $USER

# 实时查看日志
tail -f logs/train_*.log
```

**优点**：
- ✅ 后台运行，不依赖终端
- ✅ 可以运行几天
- ✅ 自动记录日志
- ✅ 资源管理更好

**缺点**：
- 需要查看日志文件才能看输出

### 方式3：交互式GPU终端（推荐调试）

如果需要调试或实验：

```bash
# 申请GPU节点的交互式终端
srun -G 1 -N 1 --pty bash

# 在GPU节点上
source venv/bin/activate
python scripts/train_with_cache.py
```

## 📊 训练配置

### 默认配置（来自 configs/training_config.yaml）

```yaml
data:
  batch_size: 32
  max_len: 128

training:
  num_epochs: 50
  device: cuda

optimizer:
  lr: 0.0001
```

### 自定义参数

```bash
# 调整批次大小（根据显存）
python scripts/train_with_cache.py --batch-size 64

# 调整训练轮数
python scripts/train_with_cache.py --num-epochs 100

# 只训练日语
python scripts/train_with_cache.py --languages ja

# 只训练中文
python scripts/train_with_cache.py --languages zh

# 训练两种语言（默认）
python scripts/train_with_cache.py --languages ja zh
```

## 📈 预期训练时间

根据你的GPU（NVIDIA L40S，44.5 GB）：

| 数据量 | 批次大小 | 每个epoch | 50个epoch | 说明 |
|--------|---------|----------|-----------|------|
| 200万条 | 32 | ~15-30分钟 | ~12-25小时 | 推荐 |
| 200万条 | 64 | ~10-20分钟 | ~8-17小时 | 如果显存够 |
| 200万条 | 128 | ~5-15分钟 | ~4-12小时 | 最快，需要大显存 |

**建议**：
- 第一次训练：先用小批次（32）测试1-2个epoch
- 确认正常后：提交完整训练作业

## 🔍 监控训练

### 查看任务状态

```bash
# 查看我的任务
squeue -u $USER

# 查看详细信息
scontrol show job <JOB_ID>
```

### 查看训练日志

```bash
# 实时查看
tail -f logs/train_<JOB_ID>.log

# 查看最后100行
tail -100 logs/train_<JOB_ID>.log

# 查看完整日志
cat logs/train_<JOB_ID>.log
```

### 查看TensorBoard（如果启用）

```bash
tensorboard --logdir runs/
```

## ⚙️ 推荐工作流

### 初次训练（测试）

```bash
# 1. 快速测试（1-2个epoch）
srun -G 1 -N 1 python scripts/train_with_cache.py --num-epochs 2

# 看到训练正常进行，Loss在下降
# Epoch 1: ... loss=4.02, trans_loss=3.88 ...
# ✅ 一切正常！
```

### 正式训练

```bash
# 2. 提交完整训练作业
sbatch scripts/train_job_with_cache.sh

# 返回：Submitted batch job 12345

# 3. 监控训练
tail -f logs/train_12345.log

# 4. 等待训练完成（12-25小时）
```

### 训练完成后

```bash
# 5. 查看保存的模型
ls -lh checkpoints/

# 6. 测试推理
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --vocab vocab/shared_vocab.json \
    --text "こんにちは世界"
```

## 📋 检查清单

在提交训练前，确认：

- [x] 预处理数据已生成 (`ls cache/preprocessed/`)
- [x] 词汇表已存在 (`ls vocab/shared_vocab.json`)
- [x] 日志目录已创建 (`mkdir -p logs`)
- [x] 在GPU节点运行（使用 `srun` 或 `sbatch`）

## 🆘 常见问题

**Q: 训练很慢怎么办？**  
A: 增加批次大小（`--batch-size 64` 或 `128`），需要更多显存。

**Q: 显存不够怎么办？**  
A: 减小批次大小（`--batch-size 16`）或减小模型（修改 `configs/model_config.yaml`）。

**Q: 如何恢复训练？**  
A: 训练器会自动保存检查点，可以从中断处继续。

**Q: 如何查看训练进度？**  
A: `tail -f logs/train_*.log` 实时查看日志。

**Q: 训练需要多久？**  
A: 200万条数据，约12-25小时（取决于批次大小和GPU）。

## 🎯 立即开始

### 快速测试（5分钟）

```bash
srun -G 1 -N 1 python scripts/train_with_cache.py --num-epochs 1
```

### 正式训练（推荐）

```bash
mkdir -p logs
sbatch scripts/train_job_with_cache.sh
tail -f logs/train_*.log
```

---

**准备好了吗？立即开始训练！** 🚀


