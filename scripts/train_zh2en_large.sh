#!/bin/bash
#SBATCH --job-name=zh2en_large
#SBATCH --output=logs/train_zh2en_%j.log
#SBATCH --error=logs/train_zh2en_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=72:00:00

#
# 中文→英文翻译训练 - 大模型
#
# 模型配置：
# - d_model: 512 (2x)
# - layers: 6 (2x)
# - 参数量: ~40M (4-5x)
#
# 数据：
# - 训练集: ~473K 对（90%）
# - 验证集: ~52K 对（10%）
# - 清洗后的高质量数据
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

# 检查数据
echo ""
echo "=========================================="
echo "检查数据"
echo "=========================================="

if [ ! -f "cache/zh2en_large/zh2en_train.pkl" ]; then
    echo "❌ 错误：训练数据不存在"
    echo "   请先运行：bash prepare_zh2en.sh"
    exit 1
fi

echo "✅ 训练数据: cache/zh2en_large/zh2en_train.pkl"
ls -lh cache/zh2en_large/*.pkl
echo "=========================================="

# 运行训练
echo ""
echo "=========================================="
echo "开始训练 - 中文→英文（大模型）"
echo "=========================================="
echo "配置文件: configs/tasks/zh2en_large.yaml"
echo "模型：d_model=512, layers=6"
echo "数据：清洗后的高质量数据（525K对）"
echo "=========================================="
echo ""

python train.py --task configs/tasks/zh2en_large.yaml

echo ""
echo "=========================================="
echo "训练完成"
echo "结束时间: $(date)"
echo "=========================================="

