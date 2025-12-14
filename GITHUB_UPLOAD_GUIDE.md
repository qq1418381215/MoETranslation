# GitHub 上传指南

## 📋 上传前检查清单

### ✅ 1. 完善 .gitignore
确保以下内容已添加到 `.gitignore`：
- ✅ 虚拟环境 (`venv/`)
- ✅ 缓存文件 (`cache/`, `*.pkl`)
- ✅ 检查点 (`checkpoints/*.pt`)
- ✅ 日志文件 (`logs/*.log`)
- ✅ 数据集 (`dataset/`)
- ✅ 大文件 (`vocab/*.json` 如果太大)
- ✅ Python缓存 (`__pycache__/`)

### ✅ 2. 准备必要文件
- ✅ README.md (已存在)
- ✅ requirements.txt (已存在)
- ✅ LICENSE (需要创建)
- ✅ .gitignore (已存在)

### ✅ 3. 清理敏感信息
检查并移除：
- ❌ API密钥
- ❌ 个人路径信息
- ❌ 服务器特定配置

## 🚀 上传步骤

### 步骤 1: 初始化 Git 仓库

```bash
cd /home/s202507030/project/MoETranslation

# 初始化git仓库
git init

# 配置用户信息（如果还没配置）
git config user.name "LYC"
git config user.email "1418381215@qq.com"
```

### 步骤 2: 添加文件到暂存区

```bash
# 添加所有文件（.gitignore会自动排除不需要的文件）
git add .

# 检查将要提交的文件
git status
```

### 步骤 3: 创建初始提交

```bash
# 创建初始提交
git commit -m "Initial commit: MoE Translation framework

- 模块化、可热插拔的翻译系统
- 支持MoE专家路由
- 完整的训练和评估流程
- SLURM集群支持
- 详细的文档和测试代码"
```

### 步骤 4: 在 GitHub 上创建仓库

1. 登录 GitHub
2. 点击右上角 "+" → "New repository"
3. 填写仓库信息：
   - **Repository name**: `MoETranslation`
   - **Description**: `模块化、可热插拔的多任务机器翻译系统`
   - **Visibility**: Public 或 Private（根据你的选择）
   - **不要**勾选 "Initialize with README"（我们已经有了）
4. 点击 "Create repository"

### 步骤 5: 连接本地仓库到 GitHub

```bash
# 添加远程仓库（替换 YOUR_USERNAME 为你的GitHub用户名）
git remote add origin https://github.com/YOUR_USERNAME/MoETranslation.git

# 或者使用SSH（推荐，如果已配置SSH密钥）
git remote add origin git@github.com:YOUR_USERNAME/MoETranslation.git

# 验证远程仓库
git remote -v
```

### 步骤 6: 推送代码到 GitHub

```bash
# 重命名主分支为main（如果GitHub使用main）
git branch -M main

# 推送代码
git push -u origin main
```

## 📝 后续维护

### 日常提交流程

```bash
# 1. 查看更改
git status

# 2. 添加更改的文件
git add <文件或目录>

# 3. 提交更改
git commit -m "描述你的更改"

# 4. 推送到GitHub
git push
```

### 提交信息规范

使用清晰的提交信息：

```bash
# 好的提交信息示例
git commit -m "feat: 添加验证集翻译结果保存功能"
git commit -m "fix: 修复ReduceLROnPlateau调度器问题"
git commit -m "docs: 更新README添加使用示例"
git commit -m "test: 添加组件测试代码"
```

### 创建标签（可选）

```bash
# 创建版本标签
git tag -a v1.0.0 -m "初始版本发布"
git push origin v1.0.0
```

## 🔒 安全注意事项

### 不要提交的内容

- ❌ 个人API密钥
- ❌ 密码和敏感配置
- ❌ 大型数据集文件
- ❌ 模型检查点（除非是示例）
- ❌ 日志文件
- ❌ 临时文件

### 如果意外提交了敏感信息

```bash
# 使用 git-filter-repo 或 BFG Repo-Cleaner 清理历史
# 或者重新创建仓库（如果还没有重要提交）
```

## 📦 仓库结构建议

```
MoETranslation/
├── .github/              # GitHub Actions工作流（可选）
│   └── workflows/
├── .gitignore            # Git忽略文件
├── LICENSE               # 许可证
├── README.md             # 项目说明
├── requirements.txt      # Python依赖
├── setup.sh              # 环境安装脚本
├── train.py              # 训练入口
├── core/                 # 核心代码
├── data/                 # 数据处理
├── framework/            # 框架代码
├── configs/              # 配置文件
├── scripts/              # 脚本
├── tests/                # 测试代码
├── docs/                 # 文档
└── README.md             # 主文档
```

## 🎯 推荐的 GitHub 仓库设置

### 仓库描述
```
模块化、可热插拔的多任务机器翻译系统 | Modular, hot-pluggable multi-task machine translation system
```

### Topics（标签）
- `machine-translation`
- `transformer`
- `moe`
- `pytorch`
- `nlp`
- `neural-machine-translation`

### 仓库设置
- ✅ Issues: 启用（用于bug报告和功能请求）
- ✅ Projects: 可选
- ✅ Wiki: 可选
- ✅ Discussions: 可选

## 📚 有用的 Git 命令

```bash
# 查看提交历史
git log --oneline

# 查看文件更改
git diff

# 撤销暂存的文件
git reset HEAD <文件>

# 创建新分支
git checkout -b feature/new-feature

# 合并分支
git merge feature/new-feature

# 查看远程仓库信息
git remote show origin
```

## 🆘 常见问题

### Q: 如何更新 .gitignore 后移除已跟踪的文件？

```bash
# 移除已跟踪但应该被忽略的文件
git rm -r --cached cache/
git rm -r --cached checkpoints/
git commit -m "chore: 更新.gitignore，移除不应跟踪的文件"
```

### Q: 如何添加大文件？

对于大文件（>100MB），考虑使用：
- Git LFS (Large File Storage)
- 或者放在外部存储，在README中提供下载链接

### Q: 如何回退到之前的提交？

```bash
# 查看提交历史
git log --oneline

# 回退到指定提交（保留更改）
git reset --soft <commit-hash>

# 回退到指定提交（丢弃更改）
git reset --hard <commit-hash>
```

## ✅ 完成检查

上传前确认：
- [ ] .gitignore 已完善
- [ ] 没有敏感信息
- [ ] README.md 完整
- [ ] LICENSE 已添加
- [ ] 代码已测试
- [ ] 文档已更新

