#!/bin/bash
#SBATCH --job-name=moe_train_improved
#SBATCH --output=logs/train_%j.log
#SBATCH --error=logs/train_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=72:00:00

#
# 改进的训练作业脚本
#
# 改进点:
# 1. 支持验证集
# 2. Early Stopping
# 3. ReduceLROnPlateau学习率调度
# 4. 更好的检查点保存策略
#

echo "=========================================="
echo "作业信息"
echo "=========================================="
echo "作业ID: $SLURM_JOB_ID"
echo "节点: $SLURM_NODELIST"
echo "开始时间: $(date)"
echo "=========================================="

# 加载环境
source /etc/profile.d/modules.sh
module purge
module add miniconda3
module add cuda-12.1

# 激活虚拟环境
source venv/bin/activate

# 检查GPU
echo ""
echo "=========================================="
echo "GPU信息"
echo "=========================================="
nvidia-smi
echo ""

# 验证PyTorch CUDA
python -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}'); print(f'CUDA版本: {torch.version.cuda}' if torch.cuda.is_available() else '')"
echo "=========================================="

# 运行训练
echo ""
echo "=========================================="
echo "开始训练"
echo "=========================================="
python scripts/train_improved.py \
    --cache-dir cache/preprocessed_with_val \
    --use-validation \
    --batch-size 32 \
    --num-epochs 50

echo ""
echo "=========================================="
echo "训练完成"
echo "结束时间: $(date)"
echo "=========================================="

