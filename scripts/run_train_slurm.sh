#!/bin/bash
#
# SLURM计算节点训练包装脚本
# 确保虚拟环境和依赖正确加载
#

set -e

# 加载模块
source /etc/profile.d/modules.sh 2>/dev/null || true
module purge 2>/dev/null || true
module add miniconda3 2>/dev/null || true
module add cuda-12.1 2>/dev/null || true

# 激活虚拟环境
cd "$(dirname "$0")/.."
source venv/bin/activate

# 检查依赖
python -c "import yaml, torch" 2>/dev/null || {
    echo "⚠️  缺少依赖，正在安装..."
    pip install -q -r requirements.txt
}

# 运行训练命令
exec "$@"

