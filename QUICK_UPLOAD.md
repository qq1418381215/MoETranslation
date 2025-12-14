# 🚀 快速上传到 GitHub

## 一键上传命令（复制粘贴执行）

```bash
cd /home/s202507030/project/MoETranslation

# 1. 初始化Git仓库
git init

# 2. 配置用户信息（如果还没配置）
git config user.name "Your Name"
git config user.email "your.email@example.com"

# 3. 添加所有文件
git add .

# 4. 创建初始提交
git commit -m "Initial commit: MoE Translation framework

- 模块化、可热插拔的翻译系统
- 支持MoE专家路由和RoPE位置编码
- 完整的训练、评估和推理流程
- SLURM集群支持
- 详细的文档和测试代码"

# 5. 在GitHub上创建仓库后，添加远程仓库
# 替换 YOUR_USERNAME 为你的GitHub用户名
git remote add origin https://github.com/YOUR_USERNAME/MoETranslation.git

# 6. 重命名分支为main
git branch -M main

# 7. 推送代码
git push -u origin main
```

## 📝 详细步骤

### 步骤 1: 在 GitHub 上创建仓库

1. 登录 [GitHub](https://github.com)
2. 点击右上角 **"+"** → **"New repository"**
3. 填写信息：
   - **Repository name**: `MoETranslation`
   - **Description**: `模块化、可热插拔的多任务机器翻译系统`
   - **Visibility**: 选择 Public 或 Private
   - **不要**勾选任何初始化选项（README、.gitignore、LICENSE）
4. 点击 **"Create repository"**

### 步骤 2: 执行上传命令

复制上面的命令，在终端中执行。

### 步骤 3: 验证上传

访问 `https://github.com/YOUR_USERNAME/MoETranslation` 查看你的代码。

## ⚠️ 注意事项

1. **敏感信息**: 确保代码中没有密码、API密钥等敏感信息
2. **大文件**: `.gitignore` 已配置排除大文件（cache、checkpoints、dataset等）
3. **用户信息**: 记得替换命令中的 `YOUR_USERNAME` 和用户信息

## 📚 更多信息

详细的上传指南请查看: [GITHUB_UPLOAD_GUIDE.md](GITHUB_UPLOAD_GUIDE.md)

