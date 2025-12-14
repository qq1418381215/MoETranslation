#!/bin/bash
#
# 在测试集上评估模型
#

# 激活环境
source /etc/profile.d/modules.sh
module purge
module add miniconda3
module add cuda-12.1
source venv/bin/activate

# 运行评估
python scripts/evaluate_on_testset.py \
    --checkpoint checkpoints/best_model.pt \
    --test-data cache/small_test \
    --num-samples 30 \
    --output-file test_results.txt

echo ""
echo "完整结果已保存到: test_results.txt"

