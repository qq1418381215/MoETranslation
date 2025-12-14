# MoE Translation Framework 使用指南

**版本**: 2.0  
**更新日期**: 2025-12-12

---

## 🎯 概述

这是一个**可扩展、热插拔**的机器翻译训练框架，支持：

- ✅ 多种任务配置（单语言对、多语言对）
- ✅ 多种模型架构（标准Transformer、MoE Transformer）
- ✅ 自动数据清洗和质量分析
- ✅ 统一的训练接口
- ✅ 灵活的组件替换

---

## 📁 项目结构

```
MoETranslation/
├── configs/
│   └── tasks/               # 任务配置文件（热插拔）
│       ├── zh2en_large.yaml      # 中文→英文（大模型）
│       └── multilang_moe.yaml    # 多语言MoE
│
├── framework/
│   └── task_manager.py      # 任务管理器（核心框架）
│
├── core/                    # 核心组件（保留）
│   ├── models/             # 模型定义
│   ├── modules/            # 可插拔模块
│   └── training/           # 训练组件
│
├── data/                    # 数据处理
│   ├── tokenizer.py        # 分词器
│   ├── dataset.py          # 数据集
│   └── preprocessor.py     # 预处理
│
├── scripts/                 # 工具脚本
│   ├── analyze_data.py     # 数据分析
│   ├── clean_data.py       # 数据清洗
│   └── preprocess_data.py  # 数据预处理
│
├── dataset/                 # 原始数据
│   ├── cleaned/            # 清洗后的数据
│   └── opus100_*/          # 原始数据集
│
├── train.py                 # 🌟 统一训练入口
└── README.md
```

---

## 🚀 快速开始

### 1. 数据准备（中文→英文）

```bash
# 步骤1: 分析数据质量
python scripts/analyze_data.py \
    --src-file dataset/opus100_en_zh/train.zh \
    --tgt-file dataset/opus100_en_zh/train.en \
    --output data_analysis_zh2en.json

# 步骤2: 清洗数据
python scripts/clean_data.py \
    --src-file dataset/opus100_en_zh/train.zh \
    --tgt-file dataset/opus100_en_zh/train.en \
    --output-dir dataset/cleaned/zh2en \
    --min-length 10 \
    --max-length 200

# 步骤3: 构建词汇表
python -c "
from data.tokenizer import SimpleTokenizer
tokenizer = SimpleTokenizer()
tokenizer.build_vocab(
    ['dataset/cleaned/zh2en/train.zh', 'dataset/cleaned/zh2en/train.en'],
    max_vocab_size=50000,
    min_freq=2
)
tokenizer.save_vocab('vocab/zh2en_vocab.json')
"

# 步骤4: 预处理数据（带验证集）
python scripts/preprocess_with_validation.py \
    --dataset-dir dataset/cleaned/zh2en \
    --output-dir cache/zh2en_large \
    --vocab-file vocab/zh2en_vocab.json \
    --val-ratio 0.1
```

### 2. 选择任务配置

```bash
# 查看所有可用任务
python train.py --list-tasks
```

输出示例：
```
可用任务:
================================================================================

1. zh2en_large
   描述: 中文到英文翻译 - 大模型
   配置: configs/tasks/zh2en_large.yaml

2. multilang_moe
   描述: 多语言到英文翻译 - MoE版本
   配置: configs/tasks/multilang_moe.yaml
```

### 3. 开始训练

```bash
# 训练中文→英文（推荐）
python train.py --task configs/tasks/zh2en_large.yaml

# 或使用SLURM提交
sbatch scripts/train_zh2en_large.sh
```

---

## 📝 任务配置详解

### 中文→英文（大模型）

**配置文件**: `configs/tasks/zh2en_large.yaml`

**特点**:
- 专注单一语言对
- 使用更大的模型（512维）
- 6层编码器 + 6层解码器
- 参数量约为原来的4-5倍

**适用场景**:
- 需要高质量翻译
- 单一语言对任务
- GPU资源充足

**主要参数**:
```yaml
model:
  d_model: 512          # 模型维度（原256）
  num_encoder_layers: 6 # 编码器层数（原3）
  num_decoder_layers: 6 # 解码器层数（原3）
  d_ff: 2048           # 前馈网络维度（原1024）
  
data:
  train_src: dataset/cleaned/zh2en/train.zh
  train_tgt: dataset/cleaned/zh2en/train.en
  batch_size: 32       # 可能需要根据GPU调整
```

### 多语言MoE

**配置文件**: `configs/tasks/multilang_moe.yaml`

**特点**:
- 支持多个语言对
- 使用MoE架构
- 不同语言激活不同专家

**适用场景**:
- 多语言翻译任务
- 需要语言间知识共享
- 研究MoE架构

---

## 🔧 自定义任务配置

### 创建新任务

1. 复制现有配置：
```bash
cp configs/tasks/zh2en_large.yaml configs/tasks/my_task.yaml
```

2. 修改配置：
```yaml
task:
  name: my_task
  description: "我的自定义任务"
  source_language: fr  # 法语
  target_language: en
  task_type: translation

data:
  train_src: dataset/my_data/train.fr
  train_tgt: dataset/my_data/train.en
  cache_dir: cache/my_task
  
model:
  d_model: 256  # 根据需要调整
  # ... 其他参数
```

3. 训练：
```bash
python train.py --task configs/tasks/my_task.yaml
```

### 配置文件结构

```yaml
# 任务信息
task:
  name: 任务名称
  description: 描述
  source_language: 源语言
  target_language: 目标语言
  task_type: translation

# 数据配置
data:
  train_src: 训练数据（源）
  train_tgt: 训练数据（目标）
  max_length: 最大长度
  batch_size: 批次大小
  train_split: 训练集比例
  val_split: 验证集比例

# 模型配置
model:
  type: transformer 或 moe_transformer
  d_model: 模型维度
  num_encoder_layers: 编码器层数
  num_decoder_layers: 解码器层数
  num_heads: 注意力头数
  d_ff: 前馈网络维度

# 优化器
optimizer:
  type: adamw
  lr: 学习率

# 学习率调度
scheduler:
  type: ReduceLROnPlateau

# 训练参数
training:
  num_epochs: 训练轮数
  early_stopping:
    enabled: true
    patience: 5
```

---

## 🛠️ 数据处理工具

### 数据分析

```bash
python scripts/analyze_data.py \
    --src-file [源文件] \
    --tgt-file [目标文件] \
    --output [报告文件]
```

**输出**:
- 数据质量评分
- 长度分布统计
- 对齐问题分析
- 清洗建议

### 数据清洗

```bash
python scripts/clean_data.py \
    --src-file [源文件] \
    --tgt-file [目标文件] \
    --output-dir [输出目录] \
    --min-length 10 \
    --max-length 200 \
    --max-ratio 5.0 \
    --min-ratio 0.2
```

**清洗规则**:
- 移除空行
- 移除过短/过长的句子
- 移除长度严重不匹配的句对
- 移除音乐符号等特殊标记

---

## 📊 训练监控

### TensorBoard

```bash
# 启动TensorBoard
bash scripts/start_tensorboard.sh

# 本地访问（需要SSH端口转发）
ssh -L 6006:localhost:6006 user@server

# 浏览器访问
http://localhost:6006
```

### 日志查看

```bash
# 实时查看训练日志
tail -f logs/train_*.log

# 查看训练进度
grep "Epoch.*完成" logs/train_*.log
```

---

## 🎯 最佳实践

### 1. 数据准备

- ✅ 始终先分析数据质量
- ✅ 清洗数据以提高质量
- ✅ 使用验证集监控训练
- ✅ 预处理数据以加速训练

### 2. 模型选择

**单一语言对**:
- 使用标准Transformer
- 更大的模型尺寸
- 更多的训练数据

**多语言对**:
- 使用MoE Transformer
- 共享词汇表
- 平衡采样策略

### 3. 训练配置

**小数据集** (<50万对):
- d_model: 256-512
- layers: 3-6
- batch_size: 32-64

**大数据集** (>50万对):
- d_model: 512-1024
- layers: 6-12
- batch_size: 根据GPU调整

### 4. 超参数调整

**学习率**:
- 初始值: 0.0001
- 调度器: ReduceLROnPlateau
- patience: 3-5 epochs

**Early Stopping**:
- patience: 5 epochs
- min_delta: 0.001
- warmup_epochs: 3

---

## 🔄 从旧代码迁移

### 旧训练方式

```bash
# 旧方式（已弃用但保留）
python scripts/train_with_cache.py \
    --cache-dir cache/preprocessed \
    --languages ja zh
```

### 新训练方式

```bash
# 新方式（推荐）
python train.py --task configs/tasks/multilang_moe.yaml
```

### 迁移步骤

1. 创建任务配置文件
2. 指定数据路径和模型参数
3. 使用新的训练入口

---

## 🐛 常见问题

### Q: 如何添加新的语言对？

**A**: 创建新的任务配置文件：

```yaml
# configs/tasks/fr2en.yaml
task:
  name: fr2en
  source_language: fr
  target_language: en

data:
  train_src: dataset/my_data/train.fr
  train_tgt: dataset/my_data/train.en
  cache_dir: cache/fr2en

# ... 其他配置同zh2en_large.yaml
```

### Q: 如何调整模型大小？

**A**: 修改任务配置文件中的model部分：

```yaml
model:
  d_model: 256  # 更小的模型
  num_encoder_layers: 3
  num_decoder_layers: 3
  d_ff: 1024
```

### Q: 数据清洗后质量仍不好？

**A**: 调整清洗参数：

```bash
python scripts/clean_data.py \
    --min-length 15 \     # 提高最小长度
    --max-length 150 \    # 降低最大长度
    --max-ratio 3.0 \     # 更严格的长度比例
    --min-ratio 0.3
```

### Q: 如何使用自己的数据？

**A**: 
1. 准备平行语料（源语言和目标语言文本文件）
2. 分析和清洗数据
3. 创建任务配置
4. 训练

---

## 📚 相关文档

- `README.md` - 项目总览
- `TRAINING_WORKFLOW.md` - 完整训练流程
- `TRAINING_ANALYSIS.md` - 训练分析报告
- `IMPROVEMENTS_SUMMARY.md` - 改进总结
- `TENSORBOARD_GUIDE.md` - TensorBoard指南

---

## 🎓 框架设计理念

### 可扩展性

- 新任务：添加配置文件即可
- 新模型：继承基类并注册
- 新数据：实现数据加载器

### 热插拔

- 任务配置可热插拔
- 模型组件可热插拔
- 训练策略可热插拔

### 统一接口

- 所有任务使用相同的训练入口
- 所有组件使用相同的接口
- 所有配置使用相同的格式

---

**最后更新**: 2025-12-12  
**框架版本**: 2.0  
**状态**: ✅ 生产就绪

