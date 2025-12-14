# SLURM集群使用

## 基本命令

### 提交作业
```bash
sbatch scripts/train_job.sh
```

### 查看任务
```bash
squeue -u $USER
sinfo
```

### 管理任务
```bash
scancel <JOB_ID>        # 取消任务
scontrol show job <ID>  # 查看详情
```

### 交互式运行
```bash
srun -G 1 -N 1 bash scripts/test_gpu.sh
srun -G 1 -N 1 python scripts/train.py
```

## 作业脚本

### 参数说明

```bash
#SBATCH -J moe_train          # 任务名
#SBATCH -o logs/train_%j.log  # 日志文件
#SBATCH -N 1                  # 节点数
#SBATCH -G 1                  # GPU数量
#SBATCH --cpus-per-task=4     # CPU核心
#SBATCH --mem=32G             # 内存
#SBATCH --time=48:00:00       # 运行时间
```

### 环境加载

```bash
module purge
module add miniconda3
module add cuda-12.1
source venv/bin/activate
```

## 资源配置

| 任务 | GPU | CPU | 内存 | 时间 |
|------|-----|-----|------|------|
| 测试 | 1 | 2 | 16G | 1h |
| 训练 | 1 | 4 | 32G | 24h |
| 大规模 | 2 | 8 | 64G | 48h |

## 最佳实践

1. **测试用srun** - 快速验证
2. **训练用sbatch** - 后台运行
3. **定期查看日志** - `tail -f logs/*.log`
4. **及时释放资源** - 训练完成后取消任务

## 常见问题

### GPU不可用
在GPU节点运行：
```bash
srun -G 1 -N 1 python scripts/train.py
```

### 日志查看
```bash
tail -f logs/train_*.log
```

### 任务卡住
```bash
scancel <JOB_ID>
```

更多信息查看 [QUICKSTART.md](QUICKSTART.md)
