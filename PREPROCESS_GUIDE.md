# 数据预处理指南

## 📊 数据集概览

你的 `dataset/` 目录下有两个完整的OPUS100数据集：

### 日英翻译 (ja→en)
```
dataset/opus100_en_ja/
├── train.ja (1,000,000 条) - 42 MB
├── train.en (1,000,000 条) - 37 MB
├── validation.ja (1,000 条)
├── validation.en (1,000 条)
├── test.ja (1,000 条)
└── test.en (1,000 条)
```

### 中英翻译 (zh→en)
```
dataset/opus100_en_zh/
├── train.zh (1,000,000 条) - 85 MB
├── train.en (1,000,000 条) - 101 MB
├── validation.zh (1,000 条)
├── validation.en (1,000 条)
├── test.zh (1,000 条)
└── test.en (1,000 条)
```

**总计**: 200万条训练数据 + 2千条验证数据 + 2千条测试数据

## 🚀 快速开始

### 方式1：处理所有数据（推荐）

```bash
python scripts/preprocess_data.py --all
```

这会：
1. ✅ 构建共享词汇表（日语+中语+英语）
2. ✅ 预处理所有训练/验证/测试数据
3. ✅ 缓存到 `cache/preprocessed/`
4. ✅ 自动测试数据加载

预计耗时：10-30分钟（取决于CPU）  
缓存大小：约2-5 GB

### 方式2：只处理训练数据

```bash
python scripts/preprocess_data.py \
    --splits train \
    --languages ja zh
```

### 方式3：自定义参数

```bash
python scripts/preprocess_data.py \
    --data-dir dataset \
    --output-dir cache/preprocessed \
    --vocab-size 50000 \
    --max-len 128 \
    --sample-size 100000
```

## 📋 预处理步骤

脚本会自动完成以下步骤：

### 步骤1：构建共享词汇表
- 从所有语言采样文本（默认10万条/语言）
- 统计词频，保留高频词
- 添加特殊token：`<pad>`, `<bos>`, `<eos>`, `<unk>`
- 添加语言token：`<ja>`, `<zh>`, `<en>`
- 保存到 `vocab/shared_vocab.json`

### 步骤2：预处理数据
对每个语言对的每个划分：
- 读取原始文本
- 添加语言标识（如 `<ja> こんにちは世界`）
- Tokenize（转为ID序列）
- 截断到最大长度
- 创建decoder输入/输出
- 保存到pickle缓存文件

### 步骤3：生成索引
- `cache_index.json` - 所有缓存文件路径
- `statistics.json` - 每个数据集的统计信息
- `*.meta.json` - 每个缓存文件的元数据

### 步骤4：测试加载
- 加载预处理的数据集
- 验证数据完整性
- 显示样本示例

## 📁 输出文件结构

```
cache/preprocessed/
├── ja2en_train.pkl (约1-2 GB)
├── ja2en_train.meta.json
├── ja2en_validation.pkl
├── ja2en_validation.meta.json
├── ja2en_test.pkl
├── ja2en_test.meta.json
├── zh2en_train.pkl (约1-2 GB)
├── zh2en_train.meta.json
├── zh2en_validation.pkl
├── zh2en_validation.meta.json
├── zh2en_test.pkl
├── zh2en_test.meta.json
├── cache_index.json
└── statistics.json

vocab/
└── shared_vocab.json (约2-5 MB)
```

## 🎯 使用预处理的数据训练

修改训练脚本使用缓存数据：

```python
from data.preprocessor import load_preprocessed_datasets

# 加载预处理的训练数据
train_dataset = load_preprocessed_datasets(
    cache_dir='cache/preprocessed',
    split='train',
    languages=['ja', 'zh'],
    sampling_strategy='proportional'
)

# 加载验证数据
val_dataset = load_preprocessed_datasets(
    cache_dir='cache/preprocessed',
    split='validation',
    languages=['ja', 'zh']
)

# 创建DataLoader
train_loader = DataLoader(train_dataset, batch_size=32, ...)
```

## ⚡ 性能对比

| 方式 | 速度 | 内存占用 | 优点 | 缺点 |
|------|------|----------|------|------|
| **预处理+缓存** | 快 (10-100倍) | 高 (2-5 GB) | 训练快，一次处理 | 需要磁盘空间 |
| **实时处理** | 慢 | 低 | 灵活，省空间 | 训练慢，重复计算 |

### 训练速度提升示例

使用100万条数据训练：
- **实时处理**: 每个epoch约30-60分钟（CPU瓶颈）
- **预处理缓存**: 每个epoch约5-10分钟（GPU瓶颈）

**提速5-10倍！**

## 🔧 常用命令

```bash
# 完整预处理（推荐）
python scripts/preprocess_data.py --all

# 只处理训练数据（节省时间）
python scripts/preprocess_data.py --splits train

# 使用已有词汇表
python scripts/preprocess_data.py --skip-vocab

# 测试数据加载
python scripts/preprocess_data.py --test-only

# 自定义词汇表大小
python scripts/preprocess_data.py --vocab-size 30000

# 自定义最大序列长度
python scripts/preprocess_data.py --max-len 256
```

## 📊 统计信息示例

预处理完成后会显示：

```
数据集汇总
============================================================
  ja2en_train         : 1,000,000 样本
  ja2en_validation    :     1,000 样本
  ja2en_test          :     1,000 样本
  zh2en_train         : 1,000,000 样本
  zh2en_validation    :     1,000 样本
  zh2en_test          :     1,000 样本
  总计                : 2,006,000 样本

缓存大小: 3.45 GB
```

## ⚠️ 注意事项

1. **磁盘空间**: 确保有至少 **5 GB** 可用空间
2. **内存**: 预处理需要约 **4-8 GB** 内存
3. **时间**: 首次预处理需要 **10-30分钟**
4. **CPU使用**: 预处理主要使用CPU，可以在登录节点运行

## 🎓 最佳实践

1. **首次使用**: 运行完整预处理
   ```bash
   python scripts/preprocess_data.py --all
   ```

2. **快速测试**: 只处理部分数据
   ```bash
   python scripts/preprocess_data.py --splits train --sample-size 10000
   ```

3. **定期检查**: 测试数据加载
   ```bash
   python scripts/preprocess_data.py --test-only
   ```

4. **调整参数**: 根据显存调整 `max_len`
   - 16GB 显存: `--max-len 128` (默认)
   - 32GB 显存: `--max-len 256`
   - 48GB 显存: `--max-len 512`

## 🚀 下一步

预处理完成后：

```bash
# 查看缓存文件
ls -lh cache/preprocessed/

# 查看统计信息
cat cache/preprocessed/statistics.json

# 开始训练（使用预处理数据）
python scripts/train.py --use-cache --cache-dir cache/preprocessed
```

## ❓ 常见问题

**Q: 预处理会覆盖原始数据吗？**  
A: 不会。预处理生成新的缓存文件，原始数据保持不变。

**Q: 可以只预处理一种语言吗？**  
A: 可以。使用 `--languages ja` 只处理日语。

**Q: 缓存文件太大怎么办？**  
A: 可以只保留训练数据，删除验证和测试的缓存。

**Q: 如何更新预处理数据？**  
A: 直接重新运行预处理脚本，会覆盖旧的缓存。

**Q: 预处理需要GPU吗？**  
A: 不需要。预处理只用CPU，可以在登录节点运行。


