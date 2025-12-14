#!/bin/bash
#
# 准备中文→英文训练数据
#
# 这个脚本会：
# 1. 构建词汇表
# 2. 预处理数据（带验证集）
# 3. 显示训练命令
#

set -e  # 遇到错误立即退出

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║         准备中文→英文训练数据                                 ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# 激活环境
source /etc/profile.d/modules.sh
module purge
module add miniconda3
module add cuda-12.1
source venv/bin/activate

# 检查并安装依赖
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "检查依赖"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# 检查关键依赖
python -c "import yaml" 2>/dev/null || {
    echo "⚠️  缺少依赖，正在安装..."
    pip install -q -r requirements.txt
    echo "✅ 依赖安装完成"
}

# 验证关键依赖
python -c "
try:
    import yaml
    import torch
    import tqdm
    print('✅ 关键依赖检查通过')
    try:
        print(f'   - PyYAML: {yaml.__version__}')
    except:
        print('   - PyYAML: 已安装')
    print(f'   - PyTorch: {torch.__version__}')
    print(f'   - CUDA可用: {torch.cuda.is_available()}')
except ImportError as e:
    print(f'❌ 依赖检查失败: {e}')
    exit(1)
" || {
    echo "❌ 依赖检查失败，请运行：bash setup.sh"
    exit 1
}
echo ""

# 检查清洗后的数据
if [ ! -f "dataset/cleaned/zh2en/train.zh" ]; then
    echo "❌ 错误：清洗后的数据不存在"
    echo "   请先运行数据清洗：python scripts/clean_data.py"
    exit 1
fi

echo "✅ 找到清洗后的数据"
wc -l dataset/cleaned/zh2en/train.zh dataset/cleaned/zh2en/train.en

# 步骤1: 构建词汇表
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "步骤1: 构建词汇表"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if [ -f "vocab/zh2en_vocab.json" ]; then
    echo "⚠️  词汇表已存在，跳过构建"
    echo "   如需重建，请删除：vocab/zh2en_vocab.json"
else
    echo "构建词汇表（50,000词）..."
    python << 'PYEOF'
from data.tokenizer import MultilingualTokenizer
from pathlib import Path

print("加载数据...")
tokenizer = MultilingualTokenizer(max_vocab_size=50000, min_freq=2)

# 构建词汇表（从文件）
tokenizer.build_vocab_from_files(
    file_paths=[
        'dataset/cleaned/zh2en/train.zh',
        'dataset/cleaned/zh2en/train.en'
    ],
    languages=['zh', 'en']
)

# 保存
Path('vocab').mkdir(exist_ok=True)
tokenizer.save_vocab('vocab/zh2en_vocab.json')

print(f"✅ 词汇表构建完成")
print(f"   词汇量: {tokenizer.vocab_size}")
print(f"   保存到: vocab/zh2en_vocab.json")
PYEOF
fi

# 步骤2: 预处理数据
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "步骤2: 预处理数据（带验证集）"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if [ -d "cache/zh2en_large" ] && [ -f "cache/zh2en_large/zh2en_train.pkl" ]; then
    echo "⚠️  预处理数据已存在，跳过"
    echo "   训练集: cache/zh2en_large/zh2en_train.pkl"
    echo "   验证集: cache/zh2en_large/zh2en_validation.pkl"
    echo ""
    echo "   如需重新处理，请删除目录：cache/zh2en_large"
else
    echo "预处理数据（训练集 + 2000条验证集）..."
    python scripts/preprocess_with_validation.py \
        --dataset-dir dataset/cleaned/zh2en \
        --output-dir cache/zh2en_large \
        --vocab-file vocab/zh2en_vocab.json \
        --val-size 2000 \
        --languages zh
fi

# 显示数据统计
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "数据准备完成！"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "数据统计："
if [ -d "cache/zh2en_large" ]; then
    ls -lh cache/zh2en_large/*.pkl 2>/dev/null || echo "  预处理数据目录存在"
fi
echo ""

# 显示训练命令
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "下一步：开始训练"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "📋 快速参考命令："
echo ""
echo "  1. 数据准备（已完成）："
echo "     bash prepare_zh2en.sh"
echo ""
echo "  2. 训练："
echo "     python train.py --task configs/tasks/zh2en_large.yaml"
echo ""
echo "  3. 列出所有任务："
echo "     python train.py --list-tasks"
echo ""
echo "  4. 推理："
echo "     python scripts/inference.py \\"
echo "         --checkpoint checkpoints/best_model.pt \\"
echo "         --vocab vocab/zh2en_vocab.json \\"
echo "         --text \"你好\""
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "💡 在SLURM集群上："
echo ""
echo "  交互式训练（测试 - 推荐）："
echo "    srun -G 1 -N 1 bash scripts/run_train_slurm.sh python train.py --task configs/tasks/zh2en_large.yaml"
echo ""
echo "  或者手动激活环境："
echo "    srun -G 1 -N 1 bash -c 'source venv/bin/activate && python train.py --task configs/tasks/zh2en_large.yaml'"
echo ""
echo "  提交训练作业（生产）："
echo "    sbatch scripts/train_zh2en_large.sh"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

