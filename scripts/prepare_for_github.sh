#!/bin/bash
#
# 准备代码上传到GitHub
# 运行此脚本以检查并准备代码
#

set -e

echo "=========================================="
echo "准备代码上传到GitHub"
echo "=========================================="
echo ""

# 检查是否在项目根目录
if [ ! -f "train.py" ]; then
    echo "❌ 错误: 请在项目根目录运行此脚本"
    exit 1
fi

# 1. 检查必要文件
echo "1. 检查必要文件..."
required_files=("README.md" "requirements.txt" ".gitignore" "LICENSE")
for file in "${required_files[@]}"; do
    if [ -f "$file" ]; then
        echo "   ✅ $file"
    else
        echo "   ❌ $file 不存在"
    fi
done
echo ""

# 2. 检查敏感信息
echo "2. 检查可能的敏感信息..."
echo "   ⚠️  请手动检查代码中是否包含密码、API密钥等敏感信息"
echo ""

# 3. 检查大文件
echo "3. 检查大文件（>10MB）..."
find . -type f -size +10M ! -path "./venv/*" ! -path "./.git/*" ! -path "./cache/*" ! -path "./checkpoints/*" ! -path "./dataset/*" 2>/dev/null | while read file; do
    size=$(du -h "$file" | cut -f1)
    echo "   ⚠️  大文件: $file ($size)"
done
echo ""

# 4. 检查.gitignore
echo "4. 检查.gitignore..."
if grep -q "venv/" .gitignore && grep -q "cache/" .gitignore && grep -q "checkpoints/" .gitignore; then
    echo "   ✅ .gitignore 看起来完整"
else
    echo "   ⚠️  .gitignore 可能需要更新"
fi
echo ""

# 5. 统计代码行数
echo "5. 代码统计..."
python_files=$(find . -name "*.py" ! -path "./venv/*" ! -path "./.git/*" 2>/dev/null | wc -l)
echo "   Python文件: $python_files"
echo ""

# 6. 检查git状态
echo "6. Git状态..."
if [ -d ".git" ]; then
    echo "   ✅ Git仓库已初始化"
    if [ -n "$(git status --porcelain 2>/dev/null)" ]; then
        echo "   ⚠️  有未提交的更改"
        git status --short | head -10
    else
        echo "   ✅ 工作区干净"
    fi
else
    echo "   ℹ️  Git仓库未初始化，运行: git init"
fi
echo ""

echo "=========================================="
echo "准备完成！"
echo "=========================================="
echo ""
echo "下一步："
echo "1. 检查上述输出，确保没有敏感信息"
echo "2. 运行: git init (如果还没初始化)"
echo "3. 运行: git add ."
echo "4. 运行: git commit -m 'Initial commit'"
echo "5. 在GitHub上创建仓库"
echo "6. 运行: git remote add origin <your-repo-url>"
echo "7. 运行: git push -u origin main"
echo ""
echo "详细步骤请查看: GITHUB_UPLOAD_GUIDE.md"
