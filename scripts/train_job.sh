#!/bin/bash

#SBATCH -J moe_train          # 任务名
#SBATCH -o logs/train_%j.log  # 日志文件
#SBATCH -N 1                  # 节点数
#SBATCH -G 1                  # GPU数量
#SBATCH --cpus-per-task=4     # CPU核心
#SBATCH --mem=32G             # 内存
#SBATCH --time=48:00:00       # 运行时间

echo "============================================================"
echo "MoE Translation - 训练任务"
echo "============================================================"
echo "任务ID: $SLURM_JOB_ID"
echo "节点: $SLURMD_NODENAME"
echo "时间: $(date)"
echo ""

# 加载环境
module purge
module add miniconda3 cuda-12.1

# 激活虚拟环境
cd /home/s202507030/project/MoETranslation
source venv/bin/activate

# 显示GPU信息
echo "GPU信息:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo ""

# 验证PyTorch
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
echo ""

# 开始训练
echo "============================================================"
echo "开始训练"
echo "============================================================"
python -u scripts/train.py 2>&1

echo ""
echo "训练完成: $(date)"
