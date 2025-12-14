# MoE Translation - 项目技术参考文档

**版本**: 2.0  
**更新日期**: 2025-12-12  
**用途**: 框架开发参考、代码规范、API文档

---

## 📋 目录

1. [项目架构](#项目架构)
2. [目录结构](#目录结构)
3. [核心类与接口](#核心类与接口)
4. [数据流](#数据流)
5. [配置系统](#配置系统)
6. [API参考](#api参考)
7. [代码规范](#代码规范)
8. [常见问题](#常见问题)

---

## 项目架构

### 整体架构图

```
┌─────────────────────────────────────────────────────────┐
│                    统一训练入口                          │
│                    train.py                             │
└──────────────────┬──────────────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────────────┐
│              任务管理器 (TaskManager)                    │
│           framework/task_manager.py                      │
│  - 加载任务配置                                          │
│  - 自动设置组件                                          │
│  - 统一训练接口                                          │
└──────┬──────────┬──────────┬──────────┬────────────────┘
       │          │          │          │
       ▼          ▼          ▼          ▼
   ┌──────┐  ┌──────┐  ┌──────┐  ┌──────┐
   │ 模型 │  │ 数据 │  │ 训练 │  │ 优化 │
   │      │  │      │  │      │  │      │
   └──────┘  └──────┘  └──────┘  └──────┘
```

### 分层结构

1. **应用层** (`train.py`)
   - 用户接口
   - 命令行解析
   - 任务选择

2. **框架层** (`framework/`)
   - 任务管理
   - 组件编排
   - 配置管理

3. **核心层** (`core/`)
   - 模型定义
   - 训练逻辑
   - 可插拔模块

4. **数据层** (`data/`)
   - 数据加载
   - 预处理
   - 分词器

5. **工具层** (`scripts/`, `utils/`)
   - 辅助脚本
   - 工具函数
   - 设备管理

---

## 目录结构

```
MoETranslation/
│
├── train.py                      # 统一训练入口 [ENTRY]
├── prepare_zh2en.sh              # 数据准备脚本
│
├── framework/                    # 框架层 [NEW v2.0]
│   ├── __init__.py
│   └── task_manager.py           # 任务管理器
│       ├── class TaskConfig      # 任务配置类
│       └── class TaskManager     # 任务管理器
│
├── configs/                      # 配置文件
│   ├── model_config.yaml         # 模型配置（旧）
│   ├── training_config.yaml      # 训练配置（旧）
│   └── tasks/                    # 任务配置（新） [HOT-PLUGGABLE]
│       ├── zh2en_large.yaml      # 中文→英文大模型
│       └── multilang_moe.yaml    # 多语言MoE
│
├── core/                         # 核心组件
│   ├── __init__.py
│   ├── models/                   # 模型定义
│   │   ├── __init__.py
│   │   ├── transformer.py        # Transformer模型
│   │   │   ├── class MoETransformer           # MoE Transformer
│   │   │   ├── class StandardTransformer      # 标准Transformer
│   │   │   └── class MultiLangMoETransformer  # 多语言MoE
│   │   ├── encoder.py            # 编码器
│   │   ├── decoder.py            # 解码器
│   │   ├── embeddings.py         # 嵌入层
│   │   └── attention.py          # 注意力机制
│   │
│   ├── modules/                  # 可插拔模块
│   │   ├── __init__.py
│   │   ├── attention/            # 注意力模块
│   │   │   ├── multi_head.py     # 多头注意力
│   │   │   └── flash.py          # Flash Attention
│   │   ├── position/             # 位置编码
│   │   │   ├── sinusoidal.py     # 正弦位置编码
│   │   │   └── rope.py           # 旋转位置编码
│   │   ├── feedforward/          # 前馈网络
│   │   │   ├── ffn.py            # 标准FFN
│   │   │   └── moe.py            # MoE FFN
│   │   ├── normalization/        # 归一化层
│   │   └── activation/           # 激活函数
│   │
│   └── training/                 # 训练组件
│       ├── __init__.py
│       ├── trainer.py            # 训练器
│       │   └── class Trainer     # 主训练器类
│       ├── loss.py               # 损失函数
│       │   ├── class LabelSmoothingLoss  # 标签平滑
│       │   └── class MoELoss             # MoE损失
│       └── early_stopping.py     # Early Stopping
│           ├── class EarlyStopping       # 基础版本
│           └── class EarlyStoppingWithWarmup  # 带Warmup
│
├── data/                         # 数据处理
│   ├── __init__.py
│   ├── tokenizer.py              # 分词器
│   │   └── class SimpleTokenizer # 简单分词器
│   ├── dataset.py                # 数据集
│   │   ├── class TranslationDataset      # 翻译数据集
│   │   └── class MultiTaskDataset        # 多任务数据集
│   └── preprocessor.py           # 预处理
│       ├── class PreprocessedDataset     # 预处理数据集
│       ├── class MultiPreprocessedDataset # 多任务预处理
│       ├── def preprocess_language_pair() # 预处理语言对
│       └── def load_preprocessed_datasets() # 加载预处理数据
│
├── scripts/                      # 工具脚本
│   ├── analyze_data.py           # 数据分析
│   ├── clean_data.py             # 数据清洗
│   ├── preprocess_data.py        # 数据预处理（旧）
│   ├── preprocess_with_validation.py  # 预处理（带验证集）
│   ├── create_small_dataset.py   # 创建测试集
│   ├── train_with_cache.py       # 训练脚本（旧）
│   ├── train_improved.py         # 改进的训练（旧）
│   ├── train_zh2en_large.sh      # SLURM作业脚本
│   ├── evaluate_on_testset.py    # 测试集评估
│   ├── test_inference.sh         # 推理测试
│   └── start_tensorboard.sh      # TensorBoard
│
├── utils/                        # 工具函数
│   ├── __init__.py
│   ├── config.py                 # 配置加载器
│   │   └── class Config          # 配置类
│   ├── device.py                 # 设备管理
│   │   └── def get_device()      # 获取设备
│   └── registry.py               # 注册器
│       └── class Registry        # 模块注册器
│
├── dataset/                      # 数据集
│   ├── opus100_en_ja/            # 日英数据（原始）
│   ├── opus100_en_zh/            # 中英数据（原始）
│   └── cleaned/                  # 清洗后数据
│       └── zh2en/                # 中文→英文
│           ├── train.zh          # 525,686行
│           └── train.en          # 525,686行
│
├── cache/                        # 缓存目录
│   ├── preprocessed/             # 预处理缓存（旧）
│   ├── preprocessed_with_val/    # 预处理缓存（带验证集）
│   ├── zh2en_large/              # 中文→英文缓存（新）
│   └── small_test/               # 测试数据
│
├── vocab/                        # 词汇表
│   ├── shared_vocab.json         # 共享词汇（旧）
│   └── zh2en_vocab.json          # 中文→英文词汇（新）
│
├── checkpoints/                  # 模型检查点
│   ├── best_model.pt             # 最佳模型
│   ├── checkpoint_epoch_*.pt     # 各epoch检查点
│   └── zh2en_large/              # 中文→英文模型
│
├── logs/                         # 日志
└── runs/                         # TensorBoard日志
```

---

## 核心类与接口

### 1. TaskManager (framework/task_manager.py)

**目的**: 统一的任务管理器，负责组件编排和训练流程

```python
class TaskManager:
    """任务管理器 - 核心框架类"""
    
    def __init__(self, config_path: str):
        """
        初始化任务管理器
        
        Args:
            config_path: 任务配置文件路径（YAML）
        """
        self.config = TaskConfig(config_path)
        self.task_name = self.config.task_name
        
        # 组件（由setup()初始化）
        self.tokenizer = None      # SimpleTokenizer
        self.model = None          # MoETransformer或其他
        self.optimizer = None      # torch.optim.AdamW
        self.scheduler = None      # ReduceLROnPlateau等
        self.criterion = None      # LabelSmoothingLoss
        self.trainer = None        # Trainer
        self.train_loader = None   # DataLoader
        self.val_loader = None     # DataLoader
        self.device = None         # torch.device
    
    def setup(self):
        """设置所有组件（按顺序）"""
        self._setup_device()       # 1. 设备
        self._setup_tokenizer()    # 2. 分词器
        self._setup_data()         # 3. 数据
        self._setup_model()        # 4. 模型
        self._setup_optimizer()    # 5. 优化器
        self._setup_scheduler()    # 6. 学习率调度
        self._setup_criterion()    # 7. 损失函数
        self._setup_trainer()      # 8. 训练器
    
    def train(self):
        """开始训练"""
        self.trainer.train(
            train_loader=self.train_loader,
            num_epochs=self.config.get('training.num_epochs', 50),
            eval_loader=self.val_loader
        )
    
    def evaluate(self):
        """评估模型"""
        return self.trainer.evaluate(self.val_loader)
```

**使用示例**:
```python
from framework.task_manager import TaskManager

manager = TaskManager('configs/tasks/zh2en_large.yaml')
manager.setup()
manager.train()
```

---

### 2. MoETransformer (core/models/transformer.py)

**目的**: MoE Transformer模型主类

```python
class MoETransformer(nn.Module):
    """
    MoE Transformer模型
    
    支持：
    - 标准Transformer (feedforward_config={'type': 'ffn'})
    - MoE Transformer (feedforward_config={'type': 'moe'})
    """
    
    def __init__(
        self,
        src_vocab_size: int,          # 源词汇表大小
        tgt_vocab_size: int,          # 目标词汇表大小
        d_model: int = 512,           # 模型维度
        num_encoder_layers: int = 6,  # 编码器层数
        num_decoder_layers: int = 6,  # 解码器层数
        num_heads: int = 8,           # 注意力头数
        d_ff: int = 2048,             # 前馈网络维度
        dropout: float = 0.1,         # Dropout率
        max_seq_len: int = 512,       # 最大序列长度
        pad_idx: int = 0,             # Padding索引
        position_encoding_config: Optional[dict] = None,  # 位置编码配置
        attention_config: Optional[dict] = None,          # 注意力配置
        encoder_feedforward_config: Optional[dict] = None, # 编码器FFN配置
        decoder_feedforward_config: Optional[dict] = None, # 解码器FFN配置
        norm_config: Optional[dict] = None,               # 归一化配置
        pre_norm: bool = True,        # Pre-LN vs Post-LN
        share_embeddings: bool = False,  # 是否共享嵌入
        tie_output_weights: bool = True, # 是否tie输出权重
        num_languages: int = 2        # 语言数量（多语言）
    ):
        """初始化MoE Transformer"""
    
    def forward(
        self,
        src: torch.Tensor,           # [batch, src_len]
        tgt: torch.Tensor,           # [batch, tgt_len]
        task_ids: Optional[torch.Tensor] = None,  # [batch]
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Returns:
            logits: [batch, tgt_len, vocab_size]
            aux_loss: MoE辅助损失（标量）
        """
    
    def generate(
        self,
        src: torch.Tensor,           # [batch, src_len]
        max_len: int = 100,          # 最大生成长度
        task_ids: Optional[torch.Tensor] = None,
        bos_idx: int = 1,
        eos_idx: int = 2,
        temperature: float = 1.0
    ) -> torch.Tensor:
        """
        自回归生成
        
        Returns:
            generated: [batch, gen_len]
        """
```

**关键点**:
- `src_vocab_size` 和 `tgt_vocab_size` 通常相同（共享词汇表）
- `encoder/decoder_feedforward_config` 控制是否使用MoE
- `task_ids` 仅在多任务/MoE模式下需要

---

### 3. Trainer (core/training/trainer.py)

**目的**: 训练循环管理

```python
class Trainer:
    """训练器 - 管理训练循环"""
    
    def __init__(
        self,
        model: nn.Module,                    # 模型
        optimizer: torch.optim.Optimizer,    # 优化器
        criterion: Callable,                 # 损失函数
        device: torch.device,                # 设备
        scheduler: Optional[Any] = None,     # 学习率调度器
        grad_clip: float = 1.0,              # 梯度裁剪
        log_interval: int = 100,             # 日志间隔
        save_dir: str = 'checkpoints',       # 保存目录
        max_checkpoints: int = 50,           # 最大检查点数
        use_tensorboard: bool = True,        # 使用TensorBoard
        tensorboard_dir: str = 'runs'        # TensorBoard目录
    ):
        """初始化训练器"""
    
    def train(
        self,
        train_loader: DataLoader,            # 训练数据
        num_epochs: int,                     # 训练轮数
        eval_loader: Optional[DataLoader] = None,  # 验证数据
        save_every: int = 1,                 # 保存间隔
        start_epoch: int = 0                 # 起始epoch
    ):
        """训练循环"""
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """
        训练一个epoch
        
        Returns:
            stats: {'loss': ..., 'trans_loss': ..., 'aux_loss': ...}
        """
    
    def evaluate(
        self,
        eval_loader: DataLoader
    ) -> Dict[str, float]:
        """
        评估模型
        
        Returns:
            stats: {'loss': ..., 'trans_loss': ..., 'aux_loss': ...}
        """
    
    def save_checkpoint(
        self,
        filename: str,
        keep_optimizer: bool = True
    ):
        """保存检查点"""
    
    def load_checkpoint(
        self,
        filename: str
    ):
        """加载检查点"""
```

**重要属性**:
```python
self.global_step = 0      # 全局步数
self.epoch = 0            # 当前epoch
self.best_loss = float('inf')  # 最佳loss
```

---

### 4. SimpleTokenizer 和 MultilingualTokenizer (data/tokenizer.py)

**目的**: 字符级分词器

**重要**: 项目中有两个分词器类
- `SimpleTokenizer` - 基础分词器
- `MultilingualTokenizer` - 多语言分词器（推荐）

```python
#### SimpleTokenizer - 基础分词器

```python
class SimpleTokenizer:
    """
    基础分词器 - 字符级分词
    
    特殊tokens:
        PAD: <pad> (idx=0)
        BOS: <bos> (idx=1)
        EOS: <eos> (idx=2)
        UNK: <unk> (idx=3)
    """
    
    def __init__(
        self,
        vocab_file: Optional[str] = None,   # 词汇表文件（可选）
        max_vocab_size: int = 50000,        # 最大词汇量
        min_freq: int = 2,                  # 最小词频
        include_lang_tokens: bool = False   # 是否包含语言token
    ):
        """初始化分词器"""
    
    # 属性（只读）
    @property
    def vocab_size(self) -> int:
        """词汇表大小（注意：不是len(tokenizer)）"""
        return len(self.token2idx)
    
    @property
    def pad_idx(self) -> int:
        return self.token2idx[self.PAD_TOKEN]
    
    @property
    def bos_idx(self) -> int:
        return self.token2idx[self.BOS_TOKEN]
    
    @property
    def eos_idx(self) -> int:
        return self.token2idx[self.EOS_TOKEN]
    
    @property
    def unk_idx(self) -> int:
        return self.token2idx[self.UNK_TOKEN]
    
    # 方法
    def tokenize(self, text: str) -> List[str]:
        """分词（字符级+空格分词）"""
    
    def build_vocab(self, texts: List[str]):
        """从文本列表构建词汇表（内存）"""
    
    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False
    ) -> List[int]:
        """编码文本为ID列表"""
    
    def decode(
        self,
        ids: List[int],
        skip_special_tokens: bool = True
    ) -> str:
        """解码ID列表为文本"""
    
    def save_vocab(self, filepath: str):
        """保存词汇表到JSON文件"""
    
    def load_vocab(self, filepath: str):
        """从JSON文件加载词汇表"""
```

#### MultilingualTokenizer - 多语言分词器

```python
class MultilingualTokenizer:
    """
    多语言分词器 - 包装SimpleTokenizer，添加便捷方法
    
    推荐用于大数据集的词汇表构建
    """
    
    def __init__(
        self,
        vocab_file: Optional[str] = None,
        max_vocab_size: int = 50000,
        min_freq: int = 1
    ):
        """初始化（内部使用SimpleTokenizer）"""
        self.base_tokenizer = SimpleTokenizer(...)
    
    def build_vocab_from_files(
        self,
        file_paths: List[str],              # 文件路径列表
        languages: Optional[List[str]] = None  # 语言代码
    ):
        """从文件构建词汇表（推荐方法）"""
    
    # 其他方法代理到base_tokenizer
    @property
    def vocab_size(self) -> int:
        return self.base_tokenizer.vocab_size
    
    def encode(self, text: str, ...) -> List[int]:
        return self.base_tokenizer.encode(...)
    
    def decode(self, ids: List[int], ...) -> str:
        return self.base_tokenizer.decode(...)
    
    def save_vocab(self, filepath: str):
        self.base_tokenizer.save_vocab(filepath)
    
    def load_vocab(self, filepath: str):
        self.base_tokenizer.load_vocab(filepath)
```

**重要提示**:
- ❌ **不要使用** `len(tokenizer)` - 会报错
- ✅ **正确用法** `tokenizer.vocab_size` - 属性访问
- ✅ 构建词汇表用 `MultilingualTokenizer.build_vocab_from_files()`
- ✅ 加载词汇表用 `SimpleTokenizer(vocab_file='...')` 或 `tokenizer.load_vocab('...')`
```

**使用示例**:
```python
# 方式1: 从文件构建词汇表（推荐 - 用于大数据集）
from data.tokenizer import MultilingualTokenizer

tokenizer = MultilingualTokenizer(max_vocab_size=50000, min_freq=2)
tokenizer.build_vocab_from_files(
    file_paths=['data1.txt', 'data2.txt'],
    languages=['zh', 'en']
)
tokenizer.save_vocab('vocab.json')

# 方式2: 从文本列表构建（适用于小数据集）
from data.tokenizer import SimpleTokenizer

texts = ["Hello world", "你好世界"]
tokenizer = SimpleTokenizer(max_vocab_size=50000, min_freq=2)
tokenizer.build_vocab(texts)
tokenizer.save_vocab('vocab.json')

# 方式3: 直接加载已有词汇表（训练和推理时）
tokenizer = SimpleTokenizer(vocab_file='vocab.json')
# 或
tokenizer = SimpleTokenizer()
tokenizer.load_vocab('vocab.json')

# 编码和解码
ids = tokenizer.encode("Hello world", add_bos=True, add_eos=True)
text = tokenizer.decode(ids, skip_special_tokens=True)
```

---

### 5. PreprocessedDataset (data/preprocessor.py)

**目的**: 加载预处理后的数据

```python
class PreprocessedDataset(Dataset):
    """预处理后的数据集"""
    
    def __init__(
        self,
        cache_file: str,          # 缓存文件路径 (.pkl)
        lazy_load: bool = False   # 是否懒加载
    ):
        """初始化数据集"""
    
    def __len__(self) -> int:
        """数据集大小"""
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        获取一个样本
        
        Returns:
            {
                'src': torch.Tensor,         # [src_len]
                'tgt_input': torch.Tensor,   # [tgt_len-1]
                'tgt_output': torch.Tensor,  # [tgt_len-1]
                'src_len': int,
                'tgt_len': int,
                'task_id': torch.Tensor,     # 标量
                'src_lang': str,
                'tgt_lang': str
            }
        """
```

**函数: preprocess_language_pair**

```python
def preprocess_language_pair(
    src_file: str,                # 源语言文件
    tgt_file: str,                # 目标语言文件
    src_tokenizer: SimpleTokenizer,
    tgt_tokenizer: SimpleTokenizer,
    output_file: str,             # 输出文件
    src_lang: str = 'ja',
    tgt_lang: str = 'en',
    max_len: int = 128,
    add_lang_token: bool = True,
    show_progress: bool = True,
    val_ratio: float = 0.0,       # 验证集比例 [NEW]
    output_dir: str = None        # 输出目录 [NEW]
) -> Union[str, Tuple[str, str]]:
    """
    预处理语言对
    
    如果 val_ratio > 0，返回 (train_file, val_file)
    否则返回 output_file
    """
```

---

### 6. LabelSmoothingLoss (core/training/loss.py)

```python
class LabelSmoothingLoss(nn.Module):
    """标签平滑损失"""
    
    def __init__(
        self,
        num_classes: int,         # 类别数（词汇表大小）
        smoothing: float = 0.1,   # 平滑系数
        ignore_index: int = 0     # 忽略索引（pad）
    ):
        """初始化"""
    
    def forward(
        self,
        logits: torch.Tensor,     # [batch, seq_len, num_classes]
        targets: torch.Tensor     # [batch, seq_len]
    ) -> torch.Tensor:
        """
        计算损失
        
        Returns:
            loss: 标量
        """
```

---

### 7. EarlyStoppingWithWarmup (core/training/early_stopping.py)

```python
class EarlyStoppingWithWarmup:
    """带Warmup的Early Stopping"""
    
    def __init__(
        self,
        patience: int = 5,        # 容忍轮数
        min_delta: float = 0.0,   # 最小改善幅度
        mode: str = 'min',        # 'min' 或 'max'
        verbose: bool = True,
        warmup_epochs: int = 5    # Warmup轮数
    ):
        """初始化"""
    
    def __call__(
        self,
        score: float,             # 当前指标
        epoch: int = None         # 当前epoch
    ) -> bool:
        """
        检查是否应该停止
        
        Returns:
            should_stop: bool
        """
```

---

## 数据流

### 训练数据流

```
原始数据 (dataset/cleaned/zh2en/train.zh + train.en)
    ↓
[preprocess_language_pair]  # scripts/preprocess_with_validation.py
    ↓
预处理缓存 (cache/zh2en_large/zh2en_train.pkl + zh2en_validation.pkl)
    ↓
[PreprocessedDataset]  # data/preprocessor.py
    ↓
[DataLoader + collate_fn]
    ↓
[Trainer.train_epoch]  # core/training/trainer.py
    ↓
[MoETransformer.forward]  # core/models/transformer.py
    ↓
logits, aux_loss
    ↓
[LabelSmoothingLoss + MoELoss]  # core/training/loss.py
    ↓
total_loss
    ↓
[optimizer.step]
```

### 推理数据流

```
输入文本 ("你好世界")
    ↓
[tokenizer.encode]  # data/tokenizer.py
    ↓
token_ids: [1, 103, 245, ..., 2]  # 包含bos, eos
    ↓
torch.tensor [1, src_len]
    ↓
[model.generate]  # core/models/transformer.py
    ↓
output_ids: [1, 51, 73, ..., 2]
    ↓
[tokenizer.decode]
    ↓
输出文本 ("Hello world")
```

---

## 配置系统

### 任务配置文件结构

**路径**: `configs/tasks/zh2en_large.yaml`

```yaml
# 任务元信息
task:
  name: zh2en_large                    # 任务名称
  description: "中文到英文翻译 - 大模型"
  source_language: zh                  # 源语言
  target_language: en                  # 目标语言
  task_type: translation               # 任务类型

# 数据配置
data:
  train_src: dataset/cleaned/zh2en/train.zh
  train_tgt: dataset/cleaned/zh2en/train.en
  max_length: 128                      # 最大序列长度
  batch_size: 32                       # 批次大小
  train_split: 0.9                     # 训练集比例
  val_split: 0.1                       # 验证集比例
  cache_dir: cache/zh2en_large         # 缓存目录

# 词汇表配置
vocab:
  vocab_path: vocab/zh2en_vocab.json   # 词汇表路径
  max_vocab_size: 50000
  min_freq: 2

# 模型配置
model:
  type: transformer                    # 模型类型
  d_model: 512                         # 模型维度
  num_encoder_layers: 6                # 编码器层数
  num_decoder_layers: 6                # 解码器层数
  num_heads: 8                         # 注意力头数
  d_ff: 2048                           # FFN维度
  dropout: 0.1
  max_seq_len: 512
  pre_norm: true
  share_embeddings: false
  tie_output_weights: true

# 优化器配置
optimizer:
  type: adamw
  lr: 0.0001
  betas: [0.9, 0.98]
  eps: 1.0e-9
  weight_decay: 0.01

# 学习率调度
scheduler:
  type: ReduceLROnPlateau
  reduce_lr:
    mode: min
    factor: 0.5
    patience: 3
    min_lr: 1.0e-6

# 损失函数
loss:
  type: label_smoothing
  label_smoothing: 0.1

# 训练参数
training:
  num_epochs: 50
  grad_clip: 1.0
  log_interval: 100
  save_dir: checkpoints/zh2en_large
  max_checkpoints: 50
  
  # Early Stopping
  early_stopping:
    enabled: true
    patience: 5
    min_delta: 0.001
    warmup_epochs: 3
  
  # TensorBoard
  use_tensorboard: true
  tensorboard_dir: runs/zh2en_large
  
  # 设备
  device: cuda
```

### 配置访问方式

```python
from framework.task_manager import TaskConfig

config = TaskConfig('configs/tasks/zh2en_large.yaml')

# 访问嵌套配置
d_model = config.get('model.d_model', 512)
lr = config.get('optimizer.lr', 0.0001)

# 字典式访问
task_name = config['task']['name']
```

---

## API参考

### 完整训练流程 API

```python
# 方式1: 使用TaskManager（推荐）
from framework.task_manager import TaskManager

manager = TaskManager('configs/tasks/zh2en_large.yaml')
manager.setup()
manager.train()

# 方式2: 手动组装（旧方式，仍支持）
import torch
from torch.utils.data import DataLoader
from data.tokenizer import SimpleTokenizer
from data.preprocessor import load_preprocessed_datasets
from core.models.transformer import MoETransformer
from core.training.trainer import Trainer
from core.training.loss import LabelSmoothingLoss
from utils.device import get_device

# 1. 设备
device = get_device('cuda', verbose=True)

# 2. 分词器
tokenizer = SimpleTokenizer()
tokenizer.load_vocab('vocab/zh2en_vocab.json')

# 3. 数据
dataset = load_preprocessed_datasets(
    cache_dir='cache/zh2en_large',
    split='train',
    languages=['zh']
)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

# 4. 模型
model = MoETransformer(
    src_vocab_size=tokenizer.vocab_size,
    tgt_vocab_size=tokenizer.vocab_size,
    d_model=512,
    num_encoder_layers=6,
    num_decoder_layers=6,
    num_heads=8,
    d_ff=2048,
    pad_idx=tokenizer.pad_idx
).to(device)

# 5. 优化器
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)

# 6. 损失
criterion = LabelSmoothingLoss(
    num_classes=tokenizer.vocab_size,
    smoothing=0.1,
    ignore_index=tokenizer.pad_idx
)

# 7. 训练器
trainer = Trainer(
    model=model,
    optimizer=optimizer,
    criterion=lambda logits, targets, aux: (criterion(logits, targets), criterion(logits, targets), 0),
    device=device
)

# 8. 训练
trainer.train(train_loader=loader, num_epochs=50)
```

### 推理 API

```python
import torch
from data.tokenizer import SimpleTokenizer
from core.models.transformer import MoETransformer

# 加载模型
device = torch.device('cuda')
tokenizer = SimpleTokenizer()
tokenizer.load_vocab('vocab/zh2en_vocab.json')

model = MoETransformer(
    src_vocab_size=tokenizer.vocab_size,
    tgt_vocab_size=tokenizer.vocab_size,
    # ... 其他参数
).to(device)

checkpoint = torch.load('checkpoints/best_model.pt', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 推理
def translate(text: str) -> str:
    # 编码
    ids = tokenizer.encode(text, add_bos=True, add_eos=True)
    src = torch.tensor([ids], dtype=torch.long).to(device)
    
    # 生成
    with torch.no_grad():
        output = model.generate(
            src,
            max_len=100,
            bos_idx=tokenizer.bos_idx,
            eos_idx=tokenizer.eos_idx
        )
    
    # 解码
    output_ids = output[0].cpu().tolist()
    return tokenizer.decode(output_ids, skip_special_tokens=True)

# 使用
result = translate("你好世界")
print(result)  # "Hello world"
```

---

## 代码规范

### 命名规范

1. **类名**: PascalCase
   - `MoETransformer`, `TaskManager`, `SimpleTokenizer`

2. **函数名**: snake_case
   - `get_device()`, `load_vocab()`, `preprocess_language_pair()`

3. **变量名**: snake_case
   - `src_vocab_size`, `train_loader`, `num_epochs`

4. **常量**: UPPER_SNAKE_CASE
   - `PAD_TOKEN`, `BOS_TOKEN`, `TASK_ID_MAP`

5. **私有方法**: 前缀 `_`
   - `_setup_device()`, `_create_model()`

### 类型注解

```python
# 必须使用类型注解
def preprocess_data(
    src_file: str,
    tgt_file: str,
    max_len: int = 128
) -> Tuple[List[int], List[int]]:
    """预处理数据"""
    pass

# 类属性也要注解
class Trainer:
    model: nn.Module
    optimizer: torch.optim.Optimizer
    device: torch.device
```

### 文档字符串

```python
def function_name(
    param1: Type1,
    param2: Type2
) -> ReturnType:
    """
    简短描述（一行）
    
    详细描述（可选，多行）
    
    Args:
        param1: 参数1的描述
        param2: 参数2的描述
    
    Returns:
        返回值的描述
    
    Raises:
        ExceptionType: 异常情况描述
    
    Example:
        >>> result = function_name(val1, val2)
        >>> print(result)
    """
```

### 导入顺序

```python
# 1. 标准库
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

# 2. 第三方库
import torch
import torch.nn as nn
import yaml
from tqdm import tqdm

# 3. 本地模块
from data.tokenizer import SimpleTokenizer
from core.models.transformer import MoETransformer
from utils.device import get_device
```

---

## 常见问题

### Q1: ModuleNotFoundError: No module named 'yaml'

**问题**: 
```python
ModuleNotFoundError: No module named 'yaml'
```

**原因**: 缺少 PyYAML 依赖，或虚拟环境未正确激活

**解决**:
```bash
# 方式1: 激活虚拟环境并安装依赖
source venv/bin/activate
pip install -r requirements.txt

# 方式2: 使用setup.sh自动安装
bash setup.sh

# 方式3: 在SLURM集群上，确保脚本中激活了虚拟环境
# 检查 scripts/train_zh2en_large.sh 中是否有：
# source venv/bin/activate
```

**预防**: 
- 运行 `prepare_zh2en.sh` 时会自动检查并安装缺失的依赖
- 使用 `sbatch scripts/train_zh2en_large.sh` 提交作业时，脚本会自动激活环境

---

### Q2: 模型初始化参数不匹配

**问题**: 
```python
TypeError: MoETransformer.__init__() got an unexpected keyword argument 'vocab_size'
```

**原因**: `MoETransformer` 需要 `src_vocab_size` 和 `tgt_vocab_size`，不是 `vocab_size`

**解决**:
```python
# ❌ 错误
model = MoETransformer(vocab_size=50000, ...)

# ✅ 正确
model = MoETransformer(
    src_vocab_size=50000,
    tgt_vocab_size=50000,  # 通常相同
    ...
)
```

### Q3: 加载检查点时模型结构不匹配

**问题**:
```python
RuntimeError: Error(s) in loading state_dict: Missing key(s)...
```

**原因**: 模型初始化参数与保存时不一致

**解决**: 确保使用相同的模型配置
```python
# 保存配置（训练时）
config = {
    'd_model': 512,
    'num_encoder_layers': 6,
    # ... 所有参数
}
torch.save({'model_state_dict': model.state_dict(), 'config': config}, 'model.pt')

# 加载配置（推理时）
checkpoint = torch.load('model.pt')
config = checkpoint['config']
model = MoETransformer(**config)
model.load_state_dict(checkpoint['model_state_dict'])
```

### Q4: DataLoader collate_fn 错误

**问题**: batch中的tensor长度不一致

**解决**: 使用padding
```python
def collate_fn(batch, pad_idx):
    """整理batch数据"""
    src = torch.nn.utils.rnn.pad_sequence(
        [item['src'] for item in batch],
        batch_first=True,
        padding_value=pad_idx
    )
    # ... 其他字段
    return {'src': src, ...}

loader = DataLoader(
    dataset,
    batch_size=32,
    collate_fn=lambda batch: collate_fn(batch, tokenizer.pad_idx)
)
```

### Q5: 训练时显存溢出

**解决方案**:
1. 减小batch_size
2. 减小max_length
3. 使用梯度累积
4. 使用混合精度训练（AMP）

```python
# 梯度累积
accumulation_steps = 4
for i, batch in enumerate(loader):
    loss = model(batch)
    loss = loss / accumulation_steps
    loss.backward()
    
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

### Q6: 词汇表不存在

**问题**: 
```python
FileNotFoundError: 词汇表文件不存在: vocab/zh2en_vocab.json
```

**解决**: 先构建词汇表
```python
from data.tokenizer import MultilingualTokenizer

# 使用MultilingualTokenizer（有build_vocab_from_files方法）
tokenizer = MultilingualTokenizer(max_vocab_size=50000, min_freq=2)
tokenizer.build_vocab_from_files(
    file_paths=[
        'dataset/cleaned/zh2en/train.zh', 
        'dataset/cleaned/zh2en/train.en'
    ],
    languages=['zh', 'en']
)
tokenizer.save_vocab('vocab/zh2en_vocab.json')
```

---

## 开发检查清单

### 添加新任务

- [ ] 创建任务配置文件 `configs/tasks/my_task.yaml`
- [ ] 准备数据（清洗、预处理）
- [ ] 构建词汇表
- [ ] 更新配置中的路径
- [ ] 测试数据加载
- [ ] 小数据集测试训练
- [ ] 完整训练

### 添加新模型

- [ ] 继承基类或创建新类
- [ ] 实现 `__init__`, `forward`, `generate`
- [ ] 添加到注册器（如果使用）
- [ ] 编写单元测试
- [ ] 更新配置支持
- [ ] 更新文档

### 添加新模块

- [ ] 放在合适的目录 (`core/modules/`)
- [ ] 实现标准接口
- [ ] 注册到 REGISTRY（如果需要）
- [ ] 编写文档字符串
- [ ] 添加使用示例
- [ ] 更新本文档

---

## 版本历史

### v2.0 (2025-12-12)
- ✅ 重构为可扩展框架
- ✅ 添加TaskManager
- ✅ 实现热插拔任务配置
- ✅ 数据清洗和质量分析
- ✅ 支持验证集和Early Stopping
- ✅ 更大的模型配置

### v1.0 (2025-12-11)
- ✅ 基础MoE Transformer
- ✅ 多语言翻译支持
- ✅ 基础训练流程

---

## 附录

### A. 环境准备

**首次使用前，请确保已安装所有依赖：**

```bash
# 方式1: 使用setup.sh（推荐）
bash setup.sh

# 方式2: 手动安装
source venv/bin/activate
pip install -r requirements.txt
```

**关键依赖：**
- `torch>=2.0.0` - PyTorch（需要CUDA支持）
- `pyyaml>=6.0` - YAML配置文件解析
- `tqdm>=4.65.0` - 进度条
- `numpy>=1.24.0` - 数值计算
- `tensorboard>=2.14.0` - 训练可视化

**验证安装：**
```bash
python -c "import yaml, torch, tqdm; print('✅ 依赖检查通过')"
```

**在SLURM集群上运行时：**
- 确保虚拟环境已激活：`source venv/bin/activate`
- 如果遇到 `ModuleNotFoundError`，运行 `pip install -r requirements.txt`
- `prepare_zh2en.sh` 脚本会自动检查并安装缺失的依赖

---

### B. 快速参考卡片

```bash
# 1. 数据准备
bash prepare_zh2en.sh

# 2. 训练
python train.py --task configs/tasks/zh2en_large.yaml

# 3. 列出所有任务
python train.py --list-tasks

# 4. 推理
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --vocab vocab/zh2en_vocab.json \
    --text "你好"
```

**在SLURM集群上：**

```bash
# 交互式训练（测试）
srun -G 1 -N 1 python train.py --task configs/tasks/zh2en_large.yaml

# 提交训练作业（生产）
sbatch scripts/train_zh2en_large.sh
```

### C. 关键文件快速索引

| 功能 | 文件路径 |
|------|----------|
| 统一训练入口 | `train.py` |
| 任务管理器 | `framework/task_manager.py` |
| 模型定义 | `core/models/transformer.py` |
| 训练器 | `core/training/trainer.py` |
| 分词器 | `data/tokenizer.py` |
| 数据预处理 | `data/preprocessor.py` |
| 任务配置 | `configs/tasks/*.yaml` |

### D. 性能参考

| 配置 | 参数量 | 显存 | 速度 (batch=32) |
|------|--------|------|-----------------|
| Small (d_model=256, 3层) | ~10M | ~4GB | ~1.5 it/s |
| Medium (d_model=512, 6层) | ~40M | ~8GB | ~0.8 it/s |
| Large (d_model=1024, 12层) | ~150M | ~16GB | ~0.3 it/s |

---

**文档维护**: 请在修改代码时同步更新此文档  
**联系方式**: 如有疑问，请查看 `FRAMEWORK_GUIDE.md` 或提Issue

