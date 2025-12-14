#!/bin/bash
# MoE Translation - 环境安装

set -e
cd "$(dirname "$0")"

echo "============================================================"
echo "MoE Translation - 环境安装"
echo "============================================================"
echo ""

# 检查/创建虚拟环境
if [ -z "$VIRTUAL_ENV" ]; then
    echo "创建虚拟环境..."
    python3 -m venv venv
    source venv/bin/activate
    echo "✅ 虚拟环境已创建"
else
    echo "✅ 虚拟环境: $VIRTUAL_ENV"
fi
echo ""

# 升级pip
echo "升级pip..."
pip install --upgrade pip -q
echo "✅ pip已升级"
echo ""

# 加载CUDA
echo "加载CUDA模块..."
if [ -f /etc/profile.d/modules.sh ]; then
    source /etc/profile.d/modules.sh
    module load cuda-12.1 2>&1
    echo "✅ CUDA 12.1已加载"
fi
echo ""

# 安装PyTorch
echo "安装PyTorch (CUDA 12.1)..."
pip uninstall -y torch torchvision torchaudio 2>/dev/null || true
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
echo "✅ PyTorch已安装"
echo ""

# 安装依赖
echo "安装依赖..."
pip install -q pyyaml tqdm numpy tensorboard matplotlib
echo "✅ 依赖已安装"
echo ""

# 验证
echo "============================================================"
python -c "
import torch
print('✅ PyTorch:', torch.__version__)
print('✅ CUDA:', torch.version.cuda)
print()
print('注意: 登录节点无GPU，使用以下命令测试GPU:')
print('  srun -G 1 -N 1 bash scripts/test_gpu.sh')
"
echo ""
echo "============================================================"
echo "✅ 安装完成"
echo "============================================================"
echo ""
echo "下一步:"
echo "  测试GPU: srun -G 1 -N 1 bash scripts/test_gpu.sh"
echo "  开始训练: python scripts/train.py"
echo "  查看文档: cat docs/QUICKSTART.md"
echo ""
