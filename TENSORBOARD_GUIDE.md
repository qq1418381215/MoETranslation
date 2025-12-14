# TensorBoard 使用指南

## 📊 什么是 TensorBoard？

TensorBoard 是一个可视化工具，可以实时查看：
- 📈 Loss曲线
- 📉 学习率变化
- 🎯 各项指标趋势
- 📊 模型性能

## 🚀 快速开始

### 方式1：自动脚本（推荐）

```bash
# 启动TensorBoard
bash scripts/start_tensorboard.sh

# 或指定端口
bash scripts/start_tensorboard.sh 6007
```

### 方式2：手动启动

```bash
source venv/bin/activate
tensorboard --logdir=runs/ --port=6006 --bind_all
```

## 🌐 访问 TensorBoard

### 场景1：本地机器

如果你直接在服务器上：
```
http://localhost:6006
```

### 场景2：SSH远程连接（最常见）

#### 步骤1：在服务器启动TensorBoard
```bash
bash scripts/start_tensorboard.sh
# 看到: TensorBoard 2.x at http://admin:6006/
```

#### 步骤2：在本地机器建立端口转发
打开**新的本地终端**（不是SSH终端），运行：
```bash
ssh -L 6006:localhost:6006 s202507030@<服务器地址>
```

保持这个连接打开！

#### 步骤3：在本地浏览器访问
```
http://localhost:6006
```

### 场景3：直接访问服务器IP

如果服务器有公网IP或在同一局域网：
```
http://<服务器IP>:6006
```

## 📊 TensorBoard 界面

### SCALARS（标量）

查看训练指标：
- **Train/Loss** - 总损失
- **Train/TransLoss** - 翻译损失
- **Train/AuxLoss** - 辅助损失（MoE负载均衡）
- **Train/LearningRate** - 学习率

### 功能

- 📈 **曲线对比** - 比较不同实验
- 🔍 **平滑曲线** - 调整平滑度
- 📥 **下载数据** - 导出CSV
- 🔄 **实时更新** - 自动刷新

## 🎯 查看当前训练

你的训练（作业2761）正在运行，可以实时查看：

```bash
# 1. 启动TensorBoard
bash scripts/start_tensorboard.sh

# 2. 本地端口转发（在本地机器）
ssh -L 6006:localhost:6006 s202507030@<服务器地址>

# 3. 访问
http://localhost:6006
```

## 📈 当前训练进度

从日志 `logs/train_2761.log` 可以看到：

```
Batch [7840/31250] (约25%完成)
Loss: 6.6461 (从初始的10.x降到6.6x)
Trans: 6.5251
Aux: 0.1210
LR: 1.05e-05
```

**Loss正在稳定下降！** ✅

## 🔧 常用命令

```bash
# 启动TensorBoard（默认端口6006）
bash scripts/start_tensorboard.sh

# 使用不同端口
bash scripts/start_tensorboard.sh 6007

# 后台运行
nohup bash scripts/start_tensorboard.sh > tensorboard.log 2>&1 &

# 停止TensorBoard
pkill -f tensorboard

# 查看是否在运行
ps aux | grep tensorboard
```

## 📝 多次实验对比

TensorBoard 支持对比多次训练：

```bash
# 第1次训练
runs/Dec11_13-30-45_compute2/

# 第2次训练
runs/Dec11_14-15-30_compute2/

# TensorBoard会自动显示所有实验的曲线
```

可以对比：
- 不同超参数的效果
- 不同模型架构的性能
- 训练过程的差异

## ⚙️ 自定义配置

修改训练脚本中的TensorBoard设置：

```python
trainer = Trainer(
    model=model,
    optimizer=optimizer,
    criterion=criterion,
    device=device,
    use_tensorboard=True,        # 启用/禁用
    tensorboard_dir='runs'        # 日志目录
)
```

## 🆘 常见问题

**Q: TensorBoard显示空白？**  
A: 等待几秒让训练开始记录数据，然后刷新页面。

**Q: 无法访问6006端口？**  
A: 使用SSH端口转发（见上面"场景2"）。

**Q: 如何查看历史训练？**  
A: TensorBoard会显示runs/目录下所有的训练记录。

**Q: 如何清理旧日志？**  
A: 删除runs/中不需要的子目录即可。

**Q: 可以同时查看多次训练吗？**  
A: 可以！TensorBoard会自动显示所有实验。

## 📖 更多信息

TensorBoard官方文档：
https://www.tensorflow.org/tensorboard

---

**现在就启动TensorBoard查看训练进度吧！** 📊


