#!/usr/bin/env python3
"""
模型推理脚本
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from utils.config import Config
from utils.device import get_device
from core.models import MoETransformer
from data.tokenizer import SimpleTokenizer


def translate(model, tokenizer, text, device, task_id=0, max_len=100):
    """翻译单个句子"""
    model.eval()
    
    # 编码
    src_ids = tokenizer.encode(text, add_bos=True, add_eos=True)
    src = torch.tensor([src_ids], dtype=torch.long).to(device)
    task_ids_tensor = torch.tensor([task_id], dtype=torch.long).to(device)
    
    # 生成
    with torch.no_grad():
        output = model.generate(
            src,
            max_len=max_len,
            task_ids=task_ids_tensor,
            bos_idx=tokenizer.bos_idx,
            eos_idx=tokenizer.eos_idx
        )
    
    # 解码
    output_ids = output[0].cpu().tolist()
    translation = tokenizer.decode(output_ids, skip_special_tokens=True)
    return translation


def main():
    parser = argparse.ArgumentParser(description='模型推理')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点')
    parser.add_argument('--config', type=str, default='configs/model_config.yaml', help='配置文件')
    parser.add_argument('--vocab', type=str, required=True, help='词汇表路径')
    parser.add_argument('--text', type=str, help='要翻译的文本')
    parser.add_argument('--task-id', type=int, default=0, help='任务ID')
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    parser.add_argument('--interactive', action='store_true', help='交互模式')
    args = parser.parse_args()
    
    device = get_device(args.device, verbose=True)
    config = Config.from_file(args.config)
    
    # 加载分词器
    print(f'\n加载词汇表: {args.vocab}')
    tokenizer = SimpleTokenizer(vocab_file=args.vocab)
    
    # 加载模型
    print(f'加载模型: {args.checkpoint}')
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    model = MoETransformer(
        src_vocab_size=tokenizer.vocab_size,
        tgt_vocab_size=tokenizer.vocab_size,
        d_model=config.model.d_model,
        num_encoder_layers=config.model.num_encoder_layers,
        num_decoder_layers=config.model.num_decoder_layers,
        num_heads=config.model.num_heads,
        d_ff=config.model.d_ff,
        dropout=0.0,
        max_seq_len=config.model.max_seq_len,
        pad_idx=tokenizer.pad_idx,
        attention_config=config.attention.to_dict(),
        encoder_feedforward_config=config.encoder_feedforward.to_dict(),
        decoder_feedforward_config=config.decoder_feedforward.to_dict(),
        norm_config=config.norm.to_dict(),
        pre_norm=config.model.pre_norm
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print('\n✅ 模型加载完成\n')
    
    # 推理
    if args.interactive:
        print('交互模式（输入 q 退出）')
        while True:
            text = input('\n输入文本: ').strip()
            if text.lower() == 'q':
                break
            if text:
                translation = translate(model, tokenizer, text, device, args.task_id)
                print(f'翻译结果: {translation}')
    else:
        if args.text:
            translation = translate(model, tokenizer, args.text, device, args.task_id)
            print(f'原文: {args.text}')
            print(f'译文: {translation}')
        else:
            print('请提供 --text 或使用 --interactive 模式')


if __name__ == '__main__':
    main()


