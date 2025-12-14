#!/usr/bin/env python3
"""
数据清洗脚本

根据分析结果清洗数据，提高数据质量
"""

import argparse
import re
from pathlib import Path
from tqdm import tqdm


def clean_parallel_data(
    src_file,
    tgt_file,
    output_src,
    output_tgt,
    min_length=10,
    max_length=200,
    max_length_ratio=5.0,
    min_length_ratio=0.2,
    remove_music_symbols=True,
    remove_brackets=False,
    verbose=True
):
    """
    清洗平行语料
    
    Args:
        src_file: 源语言文件
        tgt_file: 目标语言文件
        output_src: 清洗后的源语言文件
        output_tgt: 清洗后的目标语言文件
        min_length: 最小长度（字符数）
        max_length: 最大长度（字符数）
        max_length_ratio: 最大长度比例
        min_length_ratio: 最小长度比例
        remove_music_symbols: 是否移除音乐符号
        remove_brackets: 是否移除方括号内容
        verbose: 是否显示详细信息
    """
    
    print('='*80)
    print('数据清洗')
    print('='*80)
    print(f'源文件: {src_file}')
    print(f'目标文件: {tgt_file}')
    print(f'\n清洗规则:')
    print(f'  - 最小长度: {min_length} 字符')
    print(f'  - 最大长度: {max_length} 字符')
    print(f'  - 长度比例范围: {min_length_ratio:.2f} ~ {max_length_ratio:.2f}')
    print(f'  - 移除音乐符号: {remove_music_symbols}')
    print(f'  - 移除方括号: {remove_brackets}')
    print('='*80)
    
    # 读取数据
    src_lines = Path(src_file).read_text(encoding='utf-8').strip().split('\n')
    tgt_lines = Path(tgt_file).read_text(encoding='utf-8').strip().split('\n')
    
    assert len(src_lines) == len(tgt_lines), "源语言和目标语言行数不匹配"
    
    total = len(src_lines)
    
    # 清洗统计
    stats = {
        'total': total,
        'kept': 0,
        'removed_empty': 0,
        'removed_too_short': 0,
        'removed_too_long': 0,
        'removed_length_mismatch': 0,
        'removed_music': 0,
        'removed_other': 0
    }
    
    cleaned_src = []
    cleaned_tgt = []
    
    # 清洗数据
    iterator = tqdm(zip(src_lines, tgt_lines), total=total, desc='清洗') if verbose else zip(src_lines, tgt_lines)
    
    for src, tgt in iterator:
        src = src.strip()
        tgt = tgt.strip()
        
        # 移除空行
        if not src or not tgt:
            stats['removed_empty'] += 1
            continue
        
        # 移除音乐符号
        if remove_music_symbols and (re.search(r'[♪♫🎵🎶]', src) or re.search(r'[♪♫🎵🎶]', tgt)):
            stats['removed_music'] += 1
            continue
        
        # 移除方括号内容（可选）
        if remove_brackets:
            src = re.sub(r'\[.*?\]', '', src).strip()
            tgt = re.sub(r'\[.*?\]', '', tgt).strip()
            if not src or not tgt:
                stats['removed_other'] += 1
                continue
        
        # 长度过滤
        src_len = len(src)
        tgt_len = len(tgt)
        
        if src_len < min_length or tgt_len < min_length:
            stats['removed_too_short'] += 1
            continue
        
        if src_len > max_length or tgt_len > max_length:
            stats['removed_too_long'] += 1
            continue
        
        # 长度比例过滤
        if src_len > 0 and tgt_len > 0:
            length_ratio = tgt_len / src_len
            if length_ratio > max_length_ratio or length_ratio < min_length_ratio:
                stats['removed_length_mismatch'] += 1
                continue
        
        # 保留
        cleaned_src.append(src)
        cleaned_tgt.append(tgt)
        stats['kept'] += 1
    
    # 保存清洗后的数据
    Path(output_src).parent.mkdir(parents=True, exist_ok=True)
    Path(output_tgt).parent.mkdir(parents=True, exist_ok=True)
    
    Path(output_src).write_text('\n'.join(cleaned_src), encoding='utf-8')
    Path(output_tgt).write_text('\n'.join(cleaned_tgt), encoding='utf-8')
    
    # 打印统计
    print('\n' + '='*80)
    print('清洗统计:')
    print('='*80)
    print(f'原始数据: {stats["total"]:,} 对')
    print(f'保留数据: {stats["kept"]:,} 对 ({stats["kept"]/stats["total"]*100:.2f}%)')
    print(f'\n移除原因:')
    print(f'  空行: {stats["removed_empty"]:,} ({stats["removed_empty"]/stats["total"]*100:.2f}%)')
    print(f'  过短: {stats["removed_too_short"]:,} ({stats["removed_too_short"]/stats["total"]*100:.2f}%)')
    print(f'  过长: {stats["removed_too_long"]:,} ({stats["removed_too_long"]/stats["total"]*100:.2f}%)')
    print(f'  长度不匹配: {stats["removed_length_mismatch"]:,} ({stats["removed_length_mismatch"]/stats["total"]*100:.2f}%)')
    print(f'  音乐符号: {stats["removed_music"]:,} ({stats["removed_music"]/stats["total"]*100:.2f}%)')
    print(f'  其他: {stats["removed_other"]:,} ({stats["removed_other"]/stats["total"]*100:.2f}%)')
    
    print(f'\n输出文件:')
    print(f'  源: {output_src} ({len(cleaned_src):,} 行)')
    print(f'  目标: {output_tgt} ({len(cleaned_tgt):,} 行)')
    print('='*80)
    
    return stats


def main():
    parser = argparse.ArgumentParser(description='数据清洗')
    parser.add_argument('--src-file', type=str, required=True,
                        help='源语言文件')
    parser.add_argument('--tgt-file', type=str, required=True,
                        help='目标语言文件')
    parser.add_argument('--output-dir', type=str, required=True,
                        help='输出目录')
    parser.add_argument('--output-prefix', type=str, default='train',
                        help='输出文件前缀')
    parser.add_argument('--min-length', type=int, default=10,
                        help='最小长度')
    parser.add_argument('--max-length', type=int, default=200,
                        help='最大长度')
    parser.add_argument('--max-ratio', type=float, default=5.0,
                        help='最大长度比例')
    parser.add_argument('--min-ratio', type=float, default=0.2,
                        help='最小长度比例')
    parser.add_argument('--remove-music', action='store_true', default=True,
                        help='移除音乐符号')
    parser.add_argument('--remove-brackets', action='store_true',
                        help='移除方括号内容')
    
    args = parser.parse_args()
    
    # 确定输出文件名
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 从输入文件名推断语言
    src_ext = Path(args.src_file).suffix
    tgt_ext = Path(args.tgt_file).suffix
    
    output_src = output_dir / f'{args.output_prefix}{src_ext}'
    output_tgt = output_dir / f'{args.output_prefix}{tgt_ext}'
    
    clean_parallel_data(
        src_file=args.src_file,
        tgt_file=args.tgt_file,
        output_src=output_src,
        output_tgt=output_tgt,
        min_length=args.min_length,
        max_length=args.max_length,
        max_length_ratio=args.max_ratio,
        min_length_ratio=args.min_ratio,
        remove_music_symbols=args.remove_music,
        remove_brackets=args.remove_brackets
    )


if __name__ == '__main__':
    main()

