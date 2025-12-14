#!/bin/bash

#SBATCH -J moe_train_cache     # 任务名
#SBATCH -o logs/train_%j.log   # 日志文件
#SBATCH -N 1                   # 节点数
#SBATCH -G 1                   # GPU数量
#SBATCH --cpus-per-task=8      # CPU核心（数据加载需要更多）
#SBATCH --mem=64G              # 内存（缓存数据需要更多）
#SBATCH --time=72:00:00        # 运行时间（真实数据需要更长）

echo "============================================================"
echo "MoE Translation - 使用预处理数据训练"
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

# 验证PyTorch和预处理数据
echo "环境检查:"
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
echo ""

# 检查预处理数据
echo "预处理数据:"
ls -lh cache/preprocessed/*.pkl | head -5
echo ""

# 开始训练
echo "============================================================"
echo "开始训练（使用预处理数据）"
echo "============================================================"
python -u scripts/train_with_cache.py \
    --cache-dir cache/preprocessed \
    --vocab-file vocab/shared_vocab.json \
    --languages ja zh \
    --device cuda \
    2>&1

echo ""
echo "训练完成: $(date)"


