# GPU使用指南

## ⚠️ 重要提示

**登录节点没有GPU！** 必须使用以下方式申请GPU资源。

## 🚀 三种GPU运行方式

### 1. 交互式运行（推荐：快速测试）

```bash
# 申请1个GPU，交互式运行训练
srun -G 1 -N 1 python scripts/train.py
```

**优点：** 立即看到输出，适合调试  
**缺点：** 终端关闭任务就停止

### 2. 提交作业（推荐：长时间训练）

```bash
# 创建日志目录
mkdir -p logs

# 提交训练作业
sbatch scripts/train_job.sh

# 查看任务状态
squeue -u $USER

# 查看日志（实时）
tail -f logs/train_*.log
```

**优点：** 后台运行，不依赖终端  
**缺点：** 需要查看日志文件

### 3. 交互式终端（推荐：调试）

```bash
# 申请GPU节点的交互式终端
srun -G 1 -N 1 --pty bash

# 在GPU节点上执行
source venv/bin/activate
python scripts/train.py
```

**优点：** 完全控制，可以随时调整  
**缺点：** 占用资源，需要保持连接

## 📊 测试GPU

```bash
# 快速测试GPU是否可用
srun -G 1 -N 1 bash scripts/test_gpu.sh
```

## 🔍 常用命令

```bash
# 查看GPU节点
sinfo -o "%20N %10c %10m %25f %10G"

# 查看我的任务
squeue -u $USER

# 取消任务
scancel <JOB_ID>

# 查看任务详情
scontrol show job <JOB_ID>
```

## ❌ 错误示例

```bash
# ❌ 错误：直接在登录节点运行（无GPU）
python scripts/train.py

# 输出：⚠️ 警告: 未检测到GPU，使用CPU训练
```

## ✅ 正确示例

```bash
# ✅ 正确：使用srun申请GPU
srun -G 1 -N 1 python scripts/train.py

# 输出：✅ 使用GPU: NVIDIA A100-SXM4-80GB
```

## 📝 注意事项

1. **登录节点** - 用于编辑代码、提交作业
2. **计算节点** - 用于实际训练（通过srun/sbatch）
3. **GPU资源** - 需要申请，不是自动分配
4. **作业队列** - 资源繁忙时需要等待

## 🎯 推荐工作流

```bash
# 1. 测试环境
srun -G 1 -N 1 bash scripts/test_gpu.sh

# 2. 快速测试训练（1-2个epoch）
srun -G 1 -N 1 python scripts/train.py

# 3. 正式训练（提交作业）
sbatch scripts/train_job.sh

# 4. 监控训练
tail -f logs/train_*.log
```

查看更多：[docs/SLURM.md](docs/SLURM.md)


