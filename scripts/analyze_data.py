#!/usr/bin/env python3
"""
数据质量分析脚本

分析数据集的质量，为清洗提供依据
"""

import argparse
import json
from pathlib import Path
from collections import defaultdict, Counter
import re


def analyze_text_file(file_path, name):
    """分析单个文本文件"""
    lines = Path(file_path).read_text(encoding='utf-8').strip().split('\n')
    
    stats = {
        'name': name,
        'total_lines': len(lines),
        'empty_lines': 0,
        'length_distribution': defaultdict(int),
        'char_count_dist': defaultdict(int),
        'word_count_dist': defaultdict(int),
        'special_patterns': Counter(),
        'samples': {
            'very_short': [],
            'very_long': [],
            'with_special_chars': [],
            'normal': []
        }
    }
    
    for i, line in enumerate(lines):
        line = line.strip()
        
        # 空行
        if not line:
            stats['empty_lines'] += 1
            continue
        
        # 长度分布
        length = len(line)
        if length < 10:
            stats['length_distribution']['<10'] += 1
            if len(stats['samples']['very_short']) < 10:
                stats['samples']['very_short'].append((i, line))
        elif length < 50:
            stats['length_distribution']['10-50'] += 1
        elif length < 100:
            stats['length_distribution']['50-100'] += 1
        elif length < 200:
            stats['length_distribution']['100-200'] += 1
        else:
            stats['length_distribution']['200+'] += 1
            if len(stats['samples']['very_long']) < 10:
                stats['samples']['very_long'].append((i, line[:100] + '...'))
        
        # 字符数分布
        char_count = len(line)
        stats['char_count_dist'][f'{(char_count // 20) * 20}-{(char_count // 20 + 1) * 20}'] += 1
        
        # 词数分布（英文）或字符数（中文）
        words = line.split()
        word_count = len(words)
        stats['word_count_dist'][f'{(word_count // 5) * 5}-{(word_count // 5 + 1) * 5}'] += 1
        
        # 特殊模式检测
        if re.search(r'[【】《》]', line):
            stats['special_patterns']['square_brackets'] += 1
        if re.search(r'^\d+\.', line):
            stats['special_patterns']['starts_with_number'] += 1
        if re.search(r'^[A-Z][a-z]+:', line):
            stats['special_patterns']['speaker_pattern'] += 1
        if re.search(r'[♪♫]', line):
            stats['special_patterns']['music_symbols'] += 1
        if line.startswith('-') or line.startswith('—'):
            stats['special_patterns']['starts_with_dash'] += 1
        if re.search(r'\([^\)]{20,}\)', line):
            stats['special_patterns']['long_parentheses'] += 1
        
        # 采样正常样本
        if 20 <= length <= 100 and len(stats['samples']['normal']) < 20:
            stats['samples']['normal'].append((i, line))
    
    return stats


def analyze_parallel_data(src_file, tgt_file, output_file=None):
    """分析平行语料的质量"""
    print('='*80)
    print('数据质量分析')
    print('='*80)
    
    # 分析源语言和目标语言
    print(f'\n分析源文件: {src_file}')
    src_stats = analyze_text_file(src_file, 'source')
    
    print(f'分析目标文件: {tgt_file}')
    tgt_stats = analyze_text_file(tgt_file, 'target')
    
    # 对齐检查
    src_lines = Path(src_file).read_text(encoding='utf-8').strip().split('\n')
    tgt_lines = Path(tgt_file).read_text(encoding='utf-8').strip().split('\n')
    
    alignment_issues = []
    misalignment_patterns = Counter()
    
    for i, (src, tgt) in enumerate(zip(src_lines, tgt_lines)):
        src = src.strip()
        tgt = tgt.strip()
        
        # 检查对齐问题
        if not src and tgt:
            alignment_issues.append((i, 'source_empty', src, tgt))
            misalignment_patterns['source_empty'] += 1
        elif src and not tgt:
            alignment_issues.append((i, 'target_empty', src, tgt))
            misalignment_patterns['target_empty'] += 1
        elif not src and not tgt:
            misalignment_patterns['both_empty'] += 1
        
        # 长度严重不匹配
        if src and tgt:
            len_ratio = len(tgt) / len(src) if len(src) > 0 else 0
            if len_ratio > 5 or len_ratio < 0.2:
                if len(alignment_issues) < 50:
                    alignment_issues.append((i, 'length_mismatch', src[:50], tgt[:50]))
                misalignment_patterns['length_mismatch'] += 1
    
    # 打印统计
    print(f'\n{"="*80}')
    print('源语言统计:')
    print(f'{"="*80}')
    print(f'总行数: {src_stats["total_lines"]:,}')
    print(f'空行数: {src_stats["empty_lines"]:,} ({src_stats["empty_lines"]/src_stats["total_lines"]*100:.2f}%)')
    print(f'\n长度分布:')
    for key in sorted(src_stats['length_distribution'].keys()):
        count = src_stats['length_distribution'][key]
        pct = count / src_stats['total_lines'] * 100
        print(f'  {key:12s}: {count:8,} ({pct:5.2f}%)')
    
    print(f'\n特殊模式:')
    for pattern, count in src_stats['special_patterns'].most_common():
        pct = count / src_stats['total_lines'] * 100
        print(f'  {pattern:20s}: {count:8,} ({pct:5.2f}%)')
    
    print(f'\n{"="*80}')
    print('目标语言统计:')
    print(f'{"="*80}')
    print(f'总行数: {tgt_stats["total_lines"]:,}')
    print(f'空行数: {tgt_stats["empty_lines"]:,} ({tgt_stats["empty_lines"]/tgt_stats["total_lines"]*100:.2f}%)')
    print(f'\n长度分布:')
    for key in sorted(tgt_stats['length_distribution'].keys()):
        count = tgt_stats['length_distribution'][key]
        pct = count / tgt_stats['total_lines'] * 100
        print(f'  {key:12s}: {count:8,} ({pct:5.2f}%)')
    
    print(f'\n{"="*80}')
    print('对齐问题:')
    print(f'{"="*80}')
    for issue_type, count in misalignment_patterns.most_common():
        pct = count / src_stats['total_lines'] * 100
        print(f'  {issue_type:20s}: {count:8,} ({pct:5.2f}%)')
    
    if alignment_issues:
        print(f'\n对齐问题样例（前10个）:')
        for i, (line_num, issue_type, src, tgt) in enumerate(alignment_issues[:10]):
            print(f'\n  样例{i+1} (行{line_num}, {issue_type}):')
            print(f'    源: {src}')
            print(f'    目标: {tgt}')
    
    # 数据质量评分
    quality_score = 100
    quality_issues = []
    
    # 扣分项
    empty_ratio = src_stats['empty_lines'] / src_stats['total_lines']
    if empty_ratio > 0.01:
        deduction = min(20, empty_ratio * 100)
        quality_score -= deduction
        quality_issues.append(f'空行过多 (-{deduction:.1f}分)')
    
    very_short_ratio = src_stats['length_distribution']['<10'] / src_stats['total_lines']
    if very_short_ratio > 0.1:
        deduction = min(15, very_short_ratio * 50)
        quality_score -= deduction
        quality_issues.append(f'超短行过多 (-{deduction:.1f}分)')
    
    mismatch_ratio = misalignment_patterns['length_mismatch'] / src_stats['total_lines']
    if mismatch_ratio > 0.05:
        deduction = min(20, mismatch_ratio * 100)
        quality_score -= deduction
        quality_issues.append(f'长度不匹配过多 (-{deduction:.1f}分)')
    
    print(f'\n{"="*80}')
    print('数据质量评分:')
    print(f'{"="*80}')
    print(f'总分: {quality_score:.1f}/100')
    if quality_issues:
        print('\n扣分项:')
        for issue in quality_issues:
            print(f'  - {issue}')
    
    # 清洗建议
    print(f'\n{"="*80}')
    print('清洗建议:')
    print(f'{"="*80}')
    
    suggestions = []
    if src_stats['empty_lines'] > 100:
        suggestions.append('移除空行对')
    if src_stats['length_distribution']['<10'] > src_stats['total_lines'] * 0.05:
        suggestions.append('移除过短的句子（<10字符）')
    if src_stats['length_distribution']['200+'] > 100:
        suggestions.append('考虑截断或移除过长的句子（>200字符）')
    if misalignment_patterns['length_mismatch'] > 1000:
        suggestions.append('移除长度严重不匹配的句对（比例>5或<0.2）')
    if src_stats['special_patterns']['music_symbols'] > 0:
        suggestions.append('移除包含音乐符号的行')
    
    if suggestions:
        for i, suggestion in enumerate(suggestions, 1):
            print(f'  {i}. {suggestion}')
    else:
        print('  数据质量良好，无需特别清洗')
    
    # 保存详细报告
    if output_file:
        report = {
            'source_stats': {k: v for k, v in src_stats.items() if k != 'samples'},
            'target_stats': {k: v for k, v in tgt_stats.items() if k != 'samples'},
            'alignment_issues': dict(misalignment_patterns),
            'quality_score': quality_score,
            'quality_issues': quality_issues,
            'cleaning_suggestions': suggestions
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        print(f'\n详细报告已保存到: {output_file}')
    
    return src_stats, tgt_stats, quality_score


def main():
    parser = argparse.ArgumentParser(description='数据质量分析')
    parser.add_argument('--src-file', type=str, required=True,
                        help='源语言文件')
    parser.add_argument('--tgt-file', type=str, required=True,
                        help='目标语言文件')
    parser.add_argument('--output', type=str, default='data_analysis_report.json',
                        help='输出报告文件')
    
    args = parser.parse_args()
    
    analyze_parallel_data(args.src_file, args.tgt_file, args.output)


if __name__ == '__main__':
    main()

