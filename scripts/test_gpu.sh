#!/bin/bash
# GPU环境测试脚本

echo "============================================================"
echo "GPU环境测试"
echo "============================================================"
echo ""

# 加载环境
if [ -f /etc/profile.d/modules.sh ]; then
    source /etc/profile.d/modules.sh
fi
module load cuda-12.1 2>&1

# 激活虚拟环境
cd "$(dirname "$0")/.."
source venv/bin/activate

# 显示节点信息
echo "节点: $(hostname)"
echo ""

# 显示GPU信息
echo "GPU状态:"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits
echo ""

# 测试PyTorch CUDA
echo "============================================================"
echo "PyTorch CUDA测试"
echo "============================================================"
python << 'PYEOF'
import torch

print(f"PyTorch: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU数量: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"\nGPU {i}: {torch.cuda.get_device_name(i)}")
        props = torch.cuda.get_device_properties(i)
        print(f"  显存: {props.total_memory/1024**3:.1f} GB")
        print(f"  计算能力: {props.major}.{props.minor}")
    
    print("\n测试GPU计算...")
    x = torch.randn(1000, 1000).cuda()
    y = torch.randn(1000, 1000).cuda()
    z = torch.matmul(x, y)
    print("✅ GPU计算成功！")
    print(f"\n{'='*60}")
    print("✅ 环境正常，可以开始训练")
    print('='*60)
else:
    print("\n❌ 未检测到GPU")
    exit(1)
PYEOF


