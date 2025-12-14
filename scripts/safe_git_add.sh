#!/bin/bash
#
# 安全地添加文件到Git，排除大文件和不需要的文件
#

set -e

echo "=========================================="
echo "安全地添加文件到Git"
echo "=========================================="
echo ""

cd "$(dirname "$0")/.."

# 检查.gitignore
if [ ! -f ".gitignore" ]; then
    echo "❌ .gitignore 不存在"
    exit 1
fi

echo "1. 检查.gitignore配置..."
if grep -q "dataset/" .gitignore && grep -q "checkpoints/" .gitignore && grep -q "cache/" .gitignore; then
    echo "   ✅ .gitignore 配置正确"
else
    echo "   ⚠️  .gitignore 可能不完整"
fi
echo ""

# 先添加.gitignore本身
echo "2. 添加.gitignore..."
git add .gitignore
echo "   ✅ .gitignore 已添加"
echo ""

# 添加核心代码文件（排除大目录）
echo "3. 添加核心代码文件..."
git add core/ data/ framework/ utils/ configs/ scripts/ tests/ 2>&1 | head -20
echo "   ✅ 核心代码已添加"
echo ""

# 添加文档和配置文件
echo "4. 添加文档和配置文件..."
git add *.md *.txt *.sh *.yaml LICENSE requirements.txt train.py setup.sh 2>&1 | head -20
echo "   ✅ 文档和配置已添加"
echo ""

# 检查状态
echo "5. 检查暂存区状态..."
echo ""
git status --short | head -30
echo ""

# 检查是否有不应该添加的大文件
echo "6. 检查是否有大文件被添加..."
large_files=$(git ls-files --cached | xargs -I {} sh -c 'test -f {} && du -h {}' 2>/dev/null | awk '$1 ~ /[0-9]+[MG]/ {print}' | head -10)
if [ -n "$large_files" ]; then
    echo "   ⚠️  发现大文件："
    echo "$large_files"
    echo ""
    echo "   如果这些文件不应该被添加，请运行："
    echo "   git reset HEAD <文件路径>"
else
    echo "   ✅ 没有发现异常的大文件"
fi
echo ""

echo "=========================================="
echo "完成！"
echo "=========================================="
echo ""
echo "下一步："
echo "  git commit -m 'Initial commit'"
echo ""

