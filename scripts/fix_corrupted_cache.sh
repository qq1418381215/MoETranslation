#!/bin/bash
#
# 修复损坏的缓存文件
#

set -e

CACHE_DIR="cache/zh2en_large"

echo "=========================================="
echo "修复损坏的缓存文件"
echo "=========================================="
echo ""

# 检查缓存目录
if [ ! -d "$CACHE_DIR" ]; then
    echo "❌ 缓存目录不存在: $CACHE_DIR"
    exit 1
fi

# 列出损坏的文件
echo "检查缓存文件..."
CORRUPTED_FILES=()

for file in "$CACHE_DIR"/*.pkl; do
    if [ -f "$file" ]; then
        echo -n "检查: $(basename $file) ... "
        python3 -c "
import pickle
import sys
try:
    with open('$file', 'rb') as f:
        pickle.load(f)
    print('✅ 正常')
except EOFError:
    print('❌ 损坏')
    sys.exit(1)
except Exception as e:
    print(f'❌ 错误: {e}')
    sys.exit(1)
" 2>&1 || CORRUPTED_FILES+=("$file")
    fi
done

echo ""

# 如果有损坏的文件
if [ ${#CORRUPTED_FILES[@]} -eq 0 ]; then
    echo "✅ 所有缓存文件正常"
    exit 0
fi

echo "发现 ${#CORRUPTED_FILES[@]} 个损坏的文件:"
for file in "${CORRUPTED_FILES[@]}"; do
    echo "  - $file"
done

echo ""
echo "是否删除损坏的文件并重新生成？ (y/n)"
read -r response

if [[ "$response" =~ ^[Yy]$ ]]; then
    echo ""
    echo "删除损坏的文件..."
    for file in "${CORRUPTED_FILES[@]}"; do
        rm -v "$file"
        # 同时删除相关的元数据文件
        rm -f "${file%.pkl}.meta.json"
        rm -f "${file%.pkl}.index.pkl"
    done
    
    echo ""
    echo "✅ 损坏的文件已删除"
    echo ""
    echo "下一步: 运行数据预处理"
    echo "  bash prepare_zh2en.sh"
else
    echo "取消操作"
    exit 0
fi

