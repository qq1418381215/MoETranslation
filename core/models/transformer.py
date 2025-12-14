"""完整的MoE Transformer翻译模型 - 支持多语言到英文翻译"""
import torch
import torch.nn as nn
from typing import Optional, Tuple, List, Dict
from utils.registry import REGISTRY


@REGISTRY.register_module('moe_transformer')
class MoETransformer(nn.Module):
    """
    基于MoE的Transformer翻译模型
    
    支持多语言翻译到英文，使用MoE让不同语言有专门的专家。
    
    特性：
    - 多语言共享编码器：日语、中文等语言共享同一个编码器
    - 语言标识：通过language token区分不同源语言
    - MoE专家路由：不同语言可以激活不同的专家
    - 热插拔支持：可动态添加新语言
    
    Args:
        src_vocab_size: 源语言词汇表大小（共享）
        tgt_vocab_size: 目标语言词汇表大小
        d_model: 模型维度
        num_encoder_layers: Encoder层数
        num_decoder_layers: Decoder层数
        num_heads: 注意力头数
        d_ff: 前馈网络维度
        dropout: dropout率
        max_seq_len: 最大序列长度
        pad_idx: padding索引
        position_encoding_config: 位置编码配置
        attention_config: 注意力配置
        encoder_feedforward_config: Encoder前馈网络配置
        decoder_feedforward_config: Decoder前馈网络配置
        norm_config: 归一化配置
        pre_norm: 是否使用Pre-LN
        share_embeddings: 是否共享源和目标的embedding
        tie_output_weights: 是否tie embedding和输出层的权重
        num_languages: 支持的源语言数量（用于MoE任务路由）
    """
    
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        num_heads: int = 8,
        d_ff: int = 2048,
        dropout: float = 0.1,
        max_seq_len: int = 512,
        pad_idx: int = 0,
        position_encoding_config: Optional[dict] = None,
        attention_config: Optional[dict] = None,
        encoder_feedforward_config: Optional[dict] = None,
        decoder_feedforward_config: Optional[dict] = None,
        norm_config: Optional[dict] = None,
        pre_norm: bool = True,
        share_embeddings: bool = False,
        tie_output_weights: bool = True,
        num_languages: int = 2
    ):
        super().__init__()
        
        self.d_model = d_model
        self.pad_idx = pad_idx
        self.num_languages = num_languages
        
        # 导入模块
        from .embeddings import TokenEmbedding
        from .encoder import TransformerEncoder
        from .decoder import TransformerDecoder
        from ..modules.position import SinusoidalPositionEncoding
        
        # Token Embeddings - 源语言使用共享的embedding
        self.src_embedding = TokenEmbedding(src_vocab_size, d_model, pad_idx)
        
        if share_embeddings:
            self.tgt_embedding = self.src_embedding
        else:
            self.tgt_embedding = TokenEmbedding(tgt_vocab_size, d_model, pad_idx)
        
        # Position Encoding (如果不使用RoPE，这里添加位置编码)
        use_rope = attention_config and attention_config.get('use_rope', True)
        if not use_rope:
            position_encoding_config = position_encoding_config or {'type': 'sinusoidal'}
            self.pos_encoder = REGISTRY.build(
                position_encoding_config,
                d_model=d_model,
                max_seq_len=max_seq_len,
                dropout=dropout
            )
        else:
            self.pos_encoder = None
        
        # 语言embedding（可选，用于增强语言区分）
        self.language_embedding = nn.Embedding(num_languages, d_model)
        nn.init.normal_(self.language_embedding.weight, std=0.02)
        
        # Encoder - 共享的多语言编码器
        self.encoder = TransformerEncoder(
            num_layers=num_encoder_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout,
            attention_config=attention_config,
            feedforward_config=encoder_feedforward_config,
            norm_config=norm_config,
            pre_norm=pre_norm
        )
        
        # Decoder - 英语解码器
        self.decoder = TransformerDecoder(
            num_layers=num_decoder_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout,
            attention_config=attention_config,
            feedforward_config=decoder_feedforward_config,
            norm_config=norm_config,
            pre_norm=pre_norm
        )
        
        # Output projection
        self.output_projection = nn.Linear(d_model, tgt_vocab_size)
        
        # Tie weights
        if tie_output_weights:
            self.output_projection.weight = self.tgt_embedding.embedding.weight
        
        self._init_parameters()
    
    def _init_parameters(self):
        """初始化参数"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def _create_padding_mask(self, seq: torch.Tensor) -> torch.Tensor:
        """
        创建padding mask
        
        Args:
            seq: [batch_size, seq_len]
        
        Returns:
            mask: [batch_size, 1, 1, seq_len]
        """
        mask = (seq != self.pad_idx).unsqueeze(1).unsqueeze(2)
        return mask
    
    def _create_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        创建causal mask（下三角）
        
        Args:
            seq_len: 序列长度
            device: 设备
        
        Returns:
            mask: [1, 1, seq_len, seq_len]
        """
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        mask = (mask == 0).unsqueeze(0).unsqueeze(0)
        return mask
    
    def encode(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None,
        add_lang_embedding: bool = True
    ) -> Tuple[torch.Tensor, float]:
        """
        编码源序列
        
        Args:
            src: 源序列 [batch_size, src_len]
            src_mask: 源序列mask [batch_size, 1, 1, src_len]
            task_ids: 任务/语言ID [batch_size]
            add_lang_embedding: 是否添加语言embedding
        
        Returns:
            encoder_output: [batch_size, src_len, d_model]
            aux_loss: 辅助损失
        """
        # Embedding
        x = self.src_embedding(src)
        
        # 添加语言embedding（如果提供了task_ids）
        if add_lang_embedding and task_ids is not None:
            lang_emb = self.language_embedding(task_ids)  # [batch_size, d_model]
            x = x + lang_emb.unsqueeze(1)  # broadcast到所有位置
        
        # Position encoding (如果不使用RoPE)
        if self.pos_encoder is not None:
            x = self.pos_encoder(x)
        
        # 创建mask
        if src_mask is None:
            src_mask = self._create_padding_mask(src)
        
        # Encode
        encoder_output, aux_loss = self.encoder(x, src_mask, task_ids)
        
        return encoder_output, aux_loss
    
    def decode(
        self,
        tgt: torch.Tensor,
        encoder_output: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, float]:
        """
        解码目标序列
        
        Args:
            tgt: 目标序列 [batch_size, tgt_len]
            encoder_output: encoder输出 [batch_size, src_len, d_model]
            tgt_mask: 目标mask [batch_size, 1, tgt_len, tgt_len]
            memory_mask: encoder的padding mask [batch_size, 1, 1, src_len]
            task_ids: 任务ID [batch_size]
        
        Returns:
            decoder_output: [batch_size, tgt_len, d_model]
            aux_loss: 辅助损失
        """
        # Embedding
        x = self.tgt_embedding(tgt)
        
        # Position encoding
        if self.pos_encoder is not None:
            x = self.pos_encoder(x)
        
        # 创建causal mask
        if tgt_mask is None:
            tgt_len = tgt.size(1)
            causal_mask = self._create_causal_mask(tgt_len, tgt.device)
            padding_mask = self._create_padding_mask(tgt)
            tgt_mask = causal_mask & padding_mask
        
        # Decode
        decoder_output, aux_loss = self.decoder(
            x, encoder_output, tgt_mask, memory_mask, task_ids
        )
        
        return decoder_output, aux_loss
    
    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        task_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, float]:
        """
        前向传播
        
        Args:
            src: 源序列 [batch_size, src_len]
            tgt: 目标序列 [batch_size, tgt_len]
            task_ids: 任务/语言ID [batch_size]
        
        Returns:
            logits: 输出logits [batch_size, tgt_len, tgt_vocab_size]
            total_aux_loss: 总辅助损失
        """
        # Encode
        src_mask = self._create_padding_mask(src)
        encoder_output, encoder_aux_loss = self.encode(src, src_mask, task_ids)
        
        # Decode
        decoder_output, decoder_aux_loss = self.decode(
            tgt, encoder_output, memory_mask=src_mask, task_ids=task_ids
        )
        
        # Project to vocabulary
        logits = self.output_projection(decoder_output)
        
        # 总辅助损失
        total_aux_loss = encoder_aux_loss + decoder_aux_loss
        
        return logits, total_aux_loss
    
    @torch.no_grad()
    def generate(
        self,
        src: torch.Tensor,
        max_len: int = 100,
        task_ids: Optional[torch.Tensor] = None,
        bos_idx: int = 1,
        eos_idx: int = 2,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None
    ) -> torch.Tensor:
        """
        贪婪解码生成翻译
        
        Args:
            src: 源序列 [batch_size, src_len]
            max_len: 最大生成长度
            task_ids: 任务/语言ID [batch_size]
            bos_idx: 开始符号索引
            eos_idx: 结束符号索引
            temperature: 采样温度
            top_k: Top-K采样
            top_p: Nucleus采样
        
        Returns:
            生成的序列 [batch_size, gen_len]
        """
        self.eval()
        device = src.device
        batch_size = src.size(0)
        
        # Encode
        src_mask = self._create_padding_mask(src)
        encoder_output, _ = self.encode(src, src_mask, task_ids)
        
        # 初始化decoder输入
        tgt = torch.full((batch_size, 1), bos_idx, dtype=torch.long, device=device)
        
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        
        for _ in range(max_len):
            # Decode
            decoder_output, _ = self.decode(
                tgt, encoder_output, memory_mask=src_mask, task_ids=task_ids
            )
            
            # 获取最后一个token的logits
            logits = self.output_projection(decoder_output[:, -1, :])
            logits = logits / temperature
            
            # 采样策略
            if top_k is not None:
                indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
                logits[indices_to_remove] = float('-inf')
            
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                logits[indices_to_remove] = float('-inf')
            
            # 采样下一个token
            if temperature == 0 or (top_k is None and top_p is None):
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            
            # 更新finished状态
            finished = finished | (next_token.squeeze(-1) == eos_idx)
            
            # 拼接
            tgt = torch.cat([tgt, next_token], dim=1)
            
            # 如果全部完成，提前退出
            if finished.all():
                break
        
        return tgt
    
    def translate(
        self,
        src_text: str,
        src_tokenizer,
        tgt_tokenizer,
        src_lang: str = 'ja',
        max_len: int = 100,
        temperature: float = 1.0,
        device: str = 'cuda'
    ) -> str:
        """
        便捷翻译函数
        
        Args:
            src_text: 源文本
            src_tokenizer: 源语言分词器
            tgt_tokenizer: 目标语言分词器
            src_lang: 源语言代码
            max_len: 最大生成长度
            temperature: 采样温度
            device: 计算设备
        
        Returns:
            翻译结果
        """
        from data.dataset import TASK_ID_MAP, LANGUAGE_TOKENS
        
        self.eval()
        
        # 添加语言标识
        lang_token = LANGUAGE_TOKENS.get(src_lang, '<unk>')
        src_text_with_lang = f"{lang_token} {src_text}"
        
        # 编码源文本
        src_ids = src_tokenizer.encode(src_text_with_lang, add_bos=True, add_eos=True)
        src = torch.tensor([src_ids], dtype=torch.long, device=device)
        
        # 获取任务ID
        task_key = f"{src_lang}2en"
        task_id = TASK_ID_MAP.get(task_key, 0)
        task_ids = torch.tensor([task_id], dtype=torch.long, device=device)
        
        # 生成翻译
        output = self.generate(
            src,
            max_len=max_len,
            task_ids=task_ids,
            bos_idx=tgt_tokenizer.bos_idx,
            eos_idx=tgt_tokenizer.eos_idx,
            temperature=temperature
        )
        
        # 解码输出
        output_ids = output[0].tolist()
        translation = tgt_tokenizer.decode(output_ids, skip_special_tokens=True)
        
        return translation
    
    # ========== 热插拔支持 ==========
    
    def add_language(self, new_num_languages: int):
        """
        热插拔：扩展语言embedding支持更多语言
        
        Args:
            new_num_languages: 新的语言总数
        """
        if new_num_languages <= self.num_languages:
            return
        
        old_embedding = self.language_embedding
        new_embedding = nn.Embedding(new_num_languages, self.d_model)
        
        # 复制旧的权重
        with torch.no_grad():
            new_embedding.weight[:self.num_languages] = old_embedding.weight
            # 新语言使用随机初始化
            nn.init.normal_(new_embedding.weight[self.num_languages:], std=0.02)
        
        self.language_embedding = new_embedding.to(old_embedding.weight.device)
        self.num_languages = new_num_languages
        
        print(f"[HotPlug] 语言数量扩展到: {new_num_languages}")
    
    def get_language_info(self) -> Dict:
        """获取语言配置信息"""
        return {
            'num_languages': self.num_languages,
            'd_model': self.d_model,
            'src_vocab_size': self.src_embedding.embedding.num_embeddings,
            'tgt_vocab_size': self.tgt_embedding.embedding.num_embeddings,
        }


@REGISTRY.register_module('standard_transformer')
class StandardTransformer(MoETransformer):
    """
    标准Transformer模型（不使用MoE）
    
    这是MoETransformer的简化版本，使用标准FFN而不是MoE。
    """
    
    def __init__(self, *args, **kwargs):
        # 强制使用标准FFN
        if 'encoder_feedforward_config' not in kwargs:
            kwargs['encoder_feedforward_config'] = {'type': 'ffn'}
        if 'decoder_feedforward_config' not in kwargs:
            kwargs['decoder_feedforward_config'] = {'type': 'ffn'}
        
        super().__init__(*args, **kwargs)


@REGISTRY.register_module('multilang_moe_transformer')
class MultiLangMoETransformer(MoETransformer):
    """
    多语言MoE Transformer - 专为多语言→英语翻译设计
    
    特点：
    - 预设支持日语、中文到英语的翻译
    - 可热插拔添加更多源语言
    - 每个语言可以有专门的MoE专家
    """
    
    SUPPORTED_LANGUAGES = ['ja', 'zh', 'ko', 'de', 'fr']
    
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        active_languages: List[str] = None,
        **kwargs
    ):
        if active_languages is None:
            active_languages = ['ja', 'zh']
        
        self.active_languages = active_languages
        num_languages = len(active_languages)
        
        # 设置MoE专家数量与语言数量相关
        if 'encoder_feedforward_config' not in kwargs:
            kwargs['encoder_feedforward_config'] = {
                'type': 'moe',
                'num_experts': max(4, num_languages * 2),
                'top_k': 2,
                'num_tasks': num_languages
            }
        if 'decoder_feedforward_config' not in kwargs:
            kwargs['decoder_feedforward_config'] = {
                'type': 'moe',
                'num_experts': max(4, num_languages * 2),
                'top_k': 2,
                'num_tasks': num_languages
            }
        
        super().__init__(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            num_languages=num_languages,
            **kwargs
        )
    
    def add_source_language(self, lang_code: str):
        """
        热插拔：添加新的源语言支持
        
        Args:
            lang_code: 语言代码（如 'ko' 韩语）
        """
        if lang_code in self.active_languages:
            print(f"[HotPlug] 语言 {lang_code} 已存在")
            return
        
        if lang_code not in self.SUPPORTED_LANGUAGES:
            print(f"[Warning] 语言 {lang_code} 未在预设列表中，将添加为自定义语言")
        
        self.active_languages.append(lang_code)
        self.add_language(len(self.active_languages))
        
        print(f"[HotPlug] 添加源语言: {lang_code}")
        print(f"[HotPlug] 当前支持语言: {self.active_languages}")
    
    def get_task_id(self, src_lang: str) -> int:
        """获取语言对应的任务ID"""
        if src_lang in self.active_languages:
            return self.active_languages.index(src_lang)
        return 0
