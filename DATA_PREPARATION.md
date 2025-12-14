# 数据准备指南

## 📊 当前状态

**当前训练使用的是虚拟数据（dummy data）**，仅用于演示和测试。

从 `scripts/train.py` 的 `create_dummy_data()` 函数可以看到：
```python
ja_texts = ["こんにちは 世界", "今日 は いい 天気 です", ...] * 100
```

## 🔄 使用真实数据的步骤

### 方式1：使用现有数据集

如果你有平行语料（源语言和目标语言对应的句子）：

#### 1. 准备数据文件

```
dataset/raw/
├── train.ja    # 日语源文件（每行一个句子）
└── train.zh    # 中文目标文件（每行一个句子）
```

示例格式：
```
# train.ja
こんにちは 世界
今日 は いい 天気 です
私 は 学生 です

# train.zh
你好 世界
今天 天气 很 好
我 是 学生
```

#### 2. 运行数据预处理

```bash
python scripts/prepare_data.py \
    --src-file dataset/raw/train.ja \
    --tgt-file dataset/raw/train.zh \
    --output-dir dataset/processed \
    --vocab-size 10000 \
    --max-len 128
```

这会生成：
- `dataset/processed/train.src` - 清洗后的源文件
- `dataset/processed/train.tgt` - 清洗后的目标文件
- `dataset/processed/vocab.json` - 词汇表
- `dataset/processed/stats.json` - 统计信息

#### 3. 修改训练脚本使用真实数据

修改 `scripts/train.py`，替换 `create_dummy_data()` 为加载真实数据。

### 方式2：使用公开数据集

#### IWSLT 数据集（日英翻译）

```bash
# 下载数据
wget https://wit3.fbk.eu/archive/2017-01-trnted/texts/ja/en/ja-en.tgz
tar -xzf ja-en.tgz

# 预处理
python scripts/prepare_data.py \
    --src-file ja-en/train.tags.ja-en.ja \
    --tgt-file ja-en/train.tags.ja-en.en \
    --output-dir dataset/iwslt_ja_en
```

#### WMT 数据集（中英翻译）

```bash
# 下载数据
wget http://data.statmt.org/wmt20/translation-task/zh-en/...

# 预处理
python scripts/prepare_data.py \
    --src-file wmt/train.zh \
    --tgt-file wmt/train.en \
    --output-dir dataset/wmt_zh_en
```

## 🎯 当前训练状态

从日志 `logs/train_2756.log` 可以看到：

✅ **训练正在GPU上运行**
- GPU: NVIDIA L40S (44.5 GB)
- 词汇表大小: 47 (虚拟数据)
- 模型参数: 15M
- 训练速度: ~10 it/s
- Loss正在下降

## 📝 数据预处理功能

`scripts/prepare_data.py` 提供：

1. **数据清洗**
   - 去除过长/过短的句子
   - 去除特殊字符
   - 统一格式

2. **词汇表构建**
   - 自动统计词频
   - 保留高频词
   - 添加特殊标记（BOS, EOS, PAD, UNK）

3. **数据验证**
   - 检查源文件和目标文件行数
   - 显示数据示例
   - 保存统计信息

## 🚀 快速开始（使用虚拟数据）

当前训练脚本已经可以直接运行，使用内置的虚拟数据：

```bash
# 提交训练作业
sbatch scripts/train_job.sh

# 查看训练日志
tail -f logs/train_*.log
```

## 📖 使用真实数据的完整流程

```bash
# 1. 准备原始数据
mkdir -p dataset/raw
# 将数据放到 dataset/raw/

# 2. 数据预处理（在登录节点运行，不需要GPU）
python scripts/prepare_data.py \
    --src-file dataset/raw/train.src \
    --tgt-file dataset/raw/train.tgt \
    --output-dir dataset/processed

# 3. 修改训练脚本加载预处理的数据

# 4. 提交训练作业
sbatch scripts/train_job.sh
```

## ❓ 常见问题

**Q: 必须先预处理数据吗？**  
A: 不是必须的。当前使用虚拟数据可以直接训练。只有使用真实数据时才需要预处理。

**Q: 数据预处理需要GPU吗？**  
A: 不需要。数据预处理可以在登录节点运行，只有训练才需要GPU。

**Q: 可以边训练边预处理吗？**  
A: 可以。数据预处理和训练是独立的，可以并行进行。

**Q: 当前训练能用吗？**  
A: 可以！当前训练使用虚拟数据，适合测试模型架构和训练流程。


