# 训练操作流程总结

**完整的端到端训练工作流程**

---

## 📋 目录

1. [环境准备](#环境准备)
2. [数据预处理](#数据预处理)
3. [小数据集测试](#小数据集测试)
4. [完整数据训练](#完整数据训练)
5. [训练监控](#训练监控)
6. [模型推理](#模型推理)
7. [常见问题](#常见问题)

---

## 1. 环境准备

### 首次安装

```bash
# 克隆或进入项目目录
cd /home/s202507030/project/MoETranslation

# 运行安装脚本
bash setup.sh
```

**安装内容：**
- Python虚拟环境
- PyTorch (CUDA 12.1)
- 其他依赖（pyyaml, tqdm, numpy, tensorboard等）

### 测试GPU环境

```bash
# 申请GPU节点测试
srun -G 1 -N 1 bash scripts/test_gpu.sh
```

**预期输出：**
```
✅ PyTorch: 2.5.1+cu121
✅ CUDA可用: True
✅ GPU: NVIDIA L40S
✅ 显存: 44.5 GB
```

---

## 2. 数据预处理

### 数据集信息

你的数据位于 `dataset/` 目录：
- **日英翻译** (ja→en): 1,000,000 条
- **中英翻译** (zh→en): 1,000,000 条
- **总计**: 2,000,000 条训练数据

### 运行预处理

```bash
# 一键预处理所有数据
python scripts/preprocess_data.py --all
```

**时间：** 约10-30分钟  
**输出：**
- `cache/preprocessed/ja2en_train.pkl` (1.4 GB)
- `cache/preprocessed/zh2en_train.pkl` (1.6 GB)
- `vocab/shared_vocab.json` (词汇表，50,000词)
- `cache/preprocessed/statistics.json` (统计信息)

### 验证预处理结果

```bash
# 查看缓存文件
ls -lh cache/preprocessed/

# 查看统计信息
cat cache/preprocessed/statistics.json

# 测试数据加载
python scripts/preprocess_data.py --test-only
```

---

## 3. 小数据集测试

### 为什么需要小数据集？

- ✅ 快速验证训练流程（5-10分钟）
- ✅ 提前发现问题
- ✅ 节省GPU资源
- ✅ 易于调试

### 创建小数据集

```bash
# 从原始数据采样1000条
python scripts/create_small_dataset.py
```

**时间：** 约10-30秒  
**输出：**
- `cache/small_test/ja2en_train.pkl` (1.4 MB)
- `cache/small_test/zh2en_train.pkl` (1.6 MB)
- **总计**: 2,000条数据

### 快速测试训练

#### 方式A：交互式运行（推荐）

```bash
srun -G 1 -N 1 python scripts/train_with_cache.py \
    --cache-dir cache/small_test \
    --num-epochs 5
```

**时间：** 5-10分钟  
**观察：** Loss应该从10.x降到6.x左右

#### 方式B：提交测试作业

```bash
mkdir -p logs
sbatch scripts/test_train_quick.sh
tail -f logs/test_*.log
```

### 验证成功的标志

- ✅ GPU正常使用（`✅ 使用GPU: NVIDIA L40S`）
- ✅ Loss正常下降
- ✅ 无报错信息
- ✅ 检查点正常保存

---

## 4. 完整数据训练

### 提交训练作业

```bash
# 确保日志目录存在
mkdir -p logs

# 提交完整数据训练
sbatch scripts/train_job_with_cache.sh

# 记录返回的作业ID
# 输出: Submitted batch job 2761
```

### 训练配置

**默认参数（configs/training_config.yaml）：**
- Batch size: 32
- Epochs: 50
- Learning rate: 0.0001
- 最大序列长度: 128
- Label smoothing: 0.1

**资源配置（scripts/train_job_with_cache.sh）：**
- GPU: 1个
- CPU: 8核
- 内存: 64GB
- 最长时间: 72小时

### 预期训练时间

| GPU | Batch Size | 每个Epoch | 50个Epoch |
|-----|-----------|----------|-----------|
| NVIDIA L40S | 32 | 15-30分钟 | 12-25小时 |
| NVIDIA L40S | 64 | 10-20分钟 | 8-17小时 |

---

## 5. 训练监控

### 查看任务状态

```bash
# 查看我的任务
squeue -u $USER

# 输出示例:
# JOBID  PARTITION  NAME      USER      ST  TIME   NODES
# 2761   global     moe_train s2025070  R   0:13   1
```

**状态说明：**
- `R` - Running（运行中）
- `PD` - Pending（排队中）
- `CG` - Completing（完成中）

### 查看训练日志

```bash
# 实时查看日志
tail -f logs/train_2761.log

# 查看最后100行
tail -100 logs/train_2761.log

# 搜索关键信息
grep "Epoch.*训练完成" logs/train_2761.log
```

**日志示例：**
```
2025-12-11 14:02:40,306 - INFO -   Batch [7790/31250] Loss: 6.6497 (Trans: 6.5287, Aux: 0.1210) LR: 9.05e-05
2025-12-11 14:02:41,225 - INFO -   Batch [7800/31250] Loss: 6.6489 (Trans: 6.5279, Aux: 0.1210) LR: 1.00e-04
```

### 使用TensorBoard可视化

#### 启动TensorBoard

```bash
# 启动服务
bash scripts/start_tensorboard.sh
```

#### 本地访问（SSH连接）

在**本地电脑**打开新终端：
```bash
ssh -L 6006:localhost:6006 s202507030@服务器地址
```

然后在浏览器访问：
```
http://localhost:6006
```

#### 查看内容

- 📈 **Train/Loss** - 总损失曲线
- 📉 **Train/TransLoss** - 翻译损失
- 🎯 **Train/AuxLoss** - MoE辅助损失
- 📊 **Train/LearningRate** - 学习率

### 管理任务

```bash
# 查看详细信息
scontrol show job 2761

# 取消任务（如需要）
scancel 2761

# 查看历史任务
sacct -u $USER
```

---

## 6. 模型推理

### 训练完成后

训练完成会生成：
- `checkpoints/best_model.pt` - 最佳模型
- `checkpoints/checkpoint_epoch_*.pt` - 各epoch检查点

### 测试推理

```bash
# 单句翻译
srun -G 1 -N 1 python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --vocab vocab/shared_vocab.json \
    --text "こんにちは世界" \
    --task-id 0

# 交互模式
srun -G 1 -N 1 python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --vocab vocab/shared_vocab.json \
    --interactive
```

### 任务ID说明

- `0` - 日语→英语 (ja2en)
- `1` - 中文→英语 (zh2en)

---

## 7. 常见问题

### Q: 如何确认在GPU上运行？

**A:** 检查日志开头：
```bash
head -20 logs/train_*.log
```

应该看到：
```
✅ 使用GPU: NVIDIA L40S
   显存: 44.5 GB
   CUDA版本: 12.1
```

如果看到：
```
⚠️ 警告: 未检测到GPU，使用CPU训练
```

说明在登录节点运行了，应该使用 `sbatch` 或 `srun`。

### Q: 训练中断了怎么办？

**A:** 训练器会自动保存检查点，可以从最近的检查点恢复。

### Q: 如何调整批次大小？

**A:** 修改 `configs/training_config.yaml`：
```yaml
data:
  batch_size: 64  # 增大（需要更多显存）
```

或命令行指定：
```bash
python scripts/train_with_cache.py --batch-size 64
```

### Q: 显存不够怎么办？

**A:** 减小批次大小或模型大小：
```yaml
# 减小批次
data:
  batch_size: 16

# 或减小模型
model:
  d_model: 256  # 从512减到256
  num_heads: 4  # 从8减到4
```

### Q: 如何查看训练进度？

**A:** 三种方式：
1. 实时日志：`tail -f logs/train_*.log`
2. TensorBoard：`bash scripts/start_tensorboard.sh`
3. 任务状态：`squeue -u $USER`

### Q: 训练需要多久？

**A:** 取决于数据量和配置：
- 小数据集（2000条）：5-10分钟（5 epochs）
- 完整数据集（200万条）：12-25小时（50 epochs）

### Q: 如何使用验证集？

**A:** 修改训练脚本加载验证数据：
```python
val_dataset = load_preprocessed_datasets(
    cache_dir='cache/preprocessed',
    split='validation',
    languages=['ja', 'zh']
)
```

---

## 📊 完整工作流程总结

### 一次性准备（首次）

```bash
# 1. 环境安装
bash setup.sh

# 2. 测试GPU
srun -G 1 -N 1 bash scripts/test_gpu.sh

# 3. 数据预处理（10-30分钟）
python scripts/preprocess_data.py --all
```

### 每次训练流程

#### 方案A：快速测试→正式训练（推荐）

```bash
# 1. 创建小数据集（30秒）
python scripts/create_small_dataset.py

# 2. 快速测试（5-10分钟）
srun -G 1 -N 1 python scripts/train_with_cache.py \
    --cache-dir cache/small_test \
    --num-epochs 5

# 3. 确认正常后，提交完整训练（12-25小时）
sbatch scripts/train_job_with_cache.sh

# 4. 监控训练
tail -f logs/train_*.log
```

#### 方案B：直接训练（快速）

```bash
# 提交训练
sbatch scripts/train_job_with_cache.sh

# 监控
tail -f logs/train_*.log
```

### 可视化监控

```bash
# 启动TensorBoard
bash scripts/start_tensorboard.sh

# 本地端口转发（在本地机器）
ssh -L 6006:localhost:6006 s202507030@服务器

# 浏览器访问
# http://localhost:6006
```

---

## 📈 本次训练记录

### 数据预处理

- **执行时间**: 2025-12-11 12:30-12:51 (21分钟)
- **输入**: 2,000,000 条原始文本
- **输出**: 2.9 GB 缓存文件
- **词汇表**: 50,000词

### 小数据集测试

- **数据量**: 2,000条 (ja:1000 + zh:1000)
- **训练配置**: 5 epochs, batch_size=32
- **时间**: 约5-10分钟
- **结果**: Loss从10.x降到6.6x ✅

### 完整数据训练

- **作业ID**: 2761
- **节点**: compute2
- **GPU**: NVIDIA L40S (44.5 GB)
- **数据量**: 2,000,000条
- **配置**: 50 epochs, batch_size=32
- **状态**: 运行中
- **进度**: Batch 7840/31250 (约25%)
- **Loss趋势**: 10.x → 6.6x (持续下降)

---

## 🎯 关键命令速查

### 环境和数据

```bash
bash setup.sh                                # 环境安装
python scripts/preprocess_data.py --all     # 数据预处理
python scripts/create_small_dataset.py      # 创建测试数据
```

### 训练

```bash
# 快速测试
srun -G 1 -N 1 python scripts/train_with_cache.py \
    --cache-dir cache/small_test --num-epochs 5

# 完整训练
sbatch scripts/train_job_with_cache.sh

# 自定义参数
python scripts/train_with_cache.py \
    --batch-size 64 \
    --num-epochs 100 \
    --languages ja zh
```

### 监控

```bash
squeue -u $USER                    # 任务状态
tail -f logs/train_*.log           # 实时日志
bash scripts/start_tensorboard.sh  # 可视化
scancel <JOB_ID>                   # 取消任务
```

### 推理

```bash
# 单句翻译
srun -G 1 -N 1 python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --vocab vocab/shared_vocab.json \
    --text "こんにちは世界"

# 交互模式
srun -G 1 -N 1 python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --vocab vocab/shared_vocab.json \
    --interactive
```

---

## 📁 重要目录结构

```
MoETranslation/
├── dataset/              # 原始数据（不会修改）
│   ├── opus100_en_ja/   # 日英数据
│   └── opus100_en_zh/   # 中英数据
│
├── cache/                # 预处理缓存
│   ├── preprocessed/    # 完整数据 (2.9 GB)
│   └── small_test/      # 测试数据 (3 MB)
│
├── vocab/                # 词汇表
│   └── shared_vocab.json (50,000词)
│
├── checkpoints/          # 模型保存
│   ├── best_model.pt    # 最佳模型
│   └── checkpoint_epoch_*.pt
│
├── logs/                 # 训练日志
│   └── train_*.log
│
└── runs/                 # TensorBoard日志
```

---

## ⚡ 性能优化建议

### 数据处理

- ✅ **预处理缓存** - 提速5-10倍（已采用）
- ✅ **小数据集测试** - 快速验证（已采用）
- 可选：增加DataLoader workers（如果CPU够）

### 训练速度

- 增大batch_size（如果显存够）：32 → 64 → 128
- 使用混合精度训练（AMP）
- 启用梯度累积（如果显存不够）

### 显存优化

- 减小batch_size：32 → 16
- 减小模型：d_model 512 → 256
- 使用梯度检查点（gradient checkpointing）

---

## 🔍 训练日志解读

### 正常的日志输出

```
2025-12-11 14:02:40,306 - INFO -   Batch [7790/31250] Loss: 6.6497 (Trans: 6.5287, Aux: 0.1210) LR: 9.05e-05
```

**含义：**
- `Batch [7790/31250]` - 当前进度（约25%）
- `Loss: 6.6497` - 总损失
- `Trans: 6.5287` - 翻译损失（主要）
- `Aux: 0.1210` - 辅助损失（MoE负载均衡）
- `LR: 9.05e-05` - 当前学习率

### Loss趋势判断

**健康的训练：**
```
Epoch 1: Loss: 10.2365
Epoch 2: Loss: 8.5123
Epoch 3: Loss: 7.1234
Epoch 4: Loss: 6.6497  ✅ 持续下降
```

**可能的问题：**
```
Epoch 1: Loss: 10.2365
Epoch 2: Loss: 15.6789  ❌ 突然上升（学习率太大）
或
Epoch 1-10: Loss: 10.2365  ❌ 不下降（学习率太小或数据问题）
```

---

## 🎓 最佳实践

### 训练前

1. ✅ 先用小数据集测试（5-10分钟）
2. ✅ 检查GPU是否可用
3. ✅ 确认数据预处理完成
4. ✅ 创建logs目录

### 训练中

1. ✅ 定期查看日志（`tail -f`）
2. ✅ 使用TensorBoard监控
3. ✅ 检查Loss趋势
4. ✅ 记录作业ID

### 训练后

1. ✅ 测试模型推理
2. ✅ 保存最佳模型
3. ✅ 记录训练参数和结果
4. ✅ 清理不需要的检查点

---

## 📝 实验记录模板

### 实验信息

- **日期**: 2025-12-11
- **作业ID**: 2761
- **GPU**: NVIDIA L40S
- **数据量**: 2,000,000条
- **词汇表**: 50,000词

### 配置

- **模型**: MoE Transformer
  - d_model: 512
  - num_heads: 8
  - num_experts: 4
  - top_k: 2
- **训练**:
  - batch_size: 32
  - epochs: 50
  - learning_rate: 0.0001
  - label_smoothing: 0.1

### 结果

- **训练时间**: ~12-25小时（预估）
- **最终Loss**: TBD
- **最佳模型**: checkpoints/best_model.pt
- **备注**: Loss稳定下降，训练正常

---

## 🚀 快速参考

### 完整训练（推荐）

```bash
# 1. 数据预处理（首次，20分钟）
python scripts/preprocess_data.py --all

# 2. 创建小数据集（30秒）
python scripts/create_small_dataset.py

# 3. 快速测试（5-10分钟）
srun -G 1 -N 1 python scripts/train_with_cache.py \
    --cache-dir cache/small_test --num-epochs 5

# 4. 提交完整训练（12-25小时）
mkdir -p logs
sbatch scripts/train_job_with_cache.sh

# 5. 监控
tail -f logs/train_*.log
bash scripts/start_tensorboard.sh
```

### 日常使用

```bash
# 查看任务
squeue -u $USER

# 查看日志
tail -f logs/train_*.log

# TensorBoard
bash scripts/start_tensorboard.sh

# 推理测试
srun -G 1 -N 1 python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --vocab vocab/shared_vocab.json \
    --text "你好世界"
```

---

## 📚 相关文档

- `README.md` - 项目说明
- `PREPROCESS_GUIDE.md` - 数据预处理详细指南
- `TENSORBOARD_GUIDE.md` - TensorBoard详细指南
- `GPU_USAGE.md` - GPU使用说明
- `NEXT_STEPS.md` - 下一步操作
- `docs/QUICKSTART.md` - 快速开始
- `docs/SLURM.md` - SLURM集群使用
- `docs/ARCHITECTURE.md` - 架构设计

---

**最后更新**: 2025-12-11  
**训练状态**: 作业2761运行中，Loss正常下降 ✅


