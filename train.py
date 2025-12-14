#!/usr/bin/env python3
"""
统一训练入口 - 基于任务配置的训练系统

使用方法：
    python train.py --task configs/tasks/zh2en_large.yaml
    python train.py --task configs/tasks/multilang_moe.yaml
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from framework.task_manager import TaskManager, list_available_tasks


def main():
    parser = argparse.ArgumentParser(
        description='统一训练入口 - 支持多种任务配置',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法：
  # 列出所有可用任务
  python train.py --list-tasks
  
  # 训练中文→英文（大模型）
  python train.py --task configs/tasks/zh2en_large.yaml
  
  # 训练多语言MoE
  python train.py --task configs/tasks/multilang_moe.yaml
  
  # 仅评估模型
  python train.py --task configs/tasks/zh2en_large.yaml --eval-only
        """
    )
    
    parser.add_argument('--task', type=str,
                        help='任务配置文件路径')
    parser.add_argument('--list-tasks', action='store_true',
                        help='列出所有可用任务')
    parser.add_argument('--eval-only', action='store_true',
                        help='仅评估模型，不训练')
    parser.add_argument('--setup-only', action='store_true',
                        help='仅设置组件，不开始训练')
    
    args = parser.parse_args()
    
    # 列出任务
    if args.list_tasks:
        print('='*80)
        print('可用任务:')
        print('='*80)
        
        tasks = list_available_tasks()
        if not tasks:
            print('  未找到任务配置文件')
            print('  请在 configs/tasks/ 目录下创建任务配置')
        else:
            for i, task in enumerate(tasks, 1):
                print(f'\n{i}. {task["name"]}')
                print(f'   描述: {task["description"]}')
                print(f'   配置: {task["file"]}')
        
        print('\n' + '='*80)
        return
    
    # 检查任务配置
    if not args.task:
        parser.print_help()
        return
    
    if not Path(args.task).exists():
        print(f'❌ 错误: 任务配置文件不存在: {args.task}')
        return
    
    # 创建并设置任务
    try:
        manager = TaskManager(args.task)
        manager.setup()
        
        if args.setup_only:
            print('\n✅ 组件设置完成（--setup-only模式，不开始训练）')
            return
        
        # 评估或训练
        if args.eval_only:
            manager.evaluate()
        else:
            manager.train()
            
    except Exception as e:
        print(f'\n❌ 错误: {e}')
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()

