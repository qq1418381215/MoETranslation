#!/bin/bash
#
# 测试模型推理效果
#

# 激活环境
source /etc/profile.d/modules.sh
module purge
module add miniconda3
module add cuda-12.1
source venv/bin/activate

# 测试日语→英语
echo "======================================"
echo "测试 日语 → 英语"
echo "======================================"
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --vocab vocab/shared_vocab.json \
    --text "こんにちは世界" \
    --task-id 0

echo ""
echo "======================================"
echo "测试 中文 → 英语"
echo "======================================"
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --vocab vocab/shared_vocab.json \
    --text "你好世界" \
    --task-id 1

echo ""
echo "======================================"
echo "更多测试样例"
echo "======================================"

# 日语样例
echo ""
echo "日语: ありがとうございます"
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --vocab vocab/shared_vocab.json \
    --text "ありがとうございます" \
    --task-id 0

echo ""
echo "中文: 机器学习很有趣"
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --vocab vocab/shared_vocab.json \
    --text "机器学习很有趣" \
    --task-id 1

