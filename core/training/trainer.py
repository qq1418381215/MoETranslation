"""训练器模块"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from pathlib import Path
from typing import Optional, Dict
from tqdm import tqdm
import logging
from torch.utils.tensorboard import SummaryWriter
import gc


class Trainer:
    """
    训练器类
    
    Args:
        model: 模型
        optimizer: 优化器
        criterion: 损失函数
        device: 设备
        scheduler: 学习率调度器（可选）
        grad_clip: 梯度裁剪阈值（可选）
        log_interval: 日志打印间隔
        save_dir: 模型保存目录
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        criterion: nn.Module,
        device: torch.device,
        scheduler: Optional[_LRScheduler] = None,
        grad_clip: Optional[float] = 1.0,
        log_interval: int = 100,
        save_dir: str = './checkpoints',
        max_checkpoints: int = 3,  # 最多保留3个检查点
        use_tensorboard: bool = True,
        tensorboard_dir: str = './runs',
        tokenizer = None  # 分词器（用于保存翻译结果）
    ):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.scheduler = scheduler
        self.grad_clip = grad_clip
        self.log_interval = log_interval
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.max_checkpoints = max_checkpoints
        self.tokenizer = tokenizer  # 保存分词器
        
        # TensorBoard
        self.use_tensorboard = use_tensorboard
        if use_tensorboard:
            self.writer = SummaryWriter(tensorboard_dir)
            self.logger = logging.getLogger(__name__)
            self.logger.info(f'TensorBoard日志保存到: {tensorboard_dir}')
            self.logger.info(f'运行命令查看: tensorboard --logdir={tensorboard_dir}')
        else:
            self.writer = None
        
        # 设置日志
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
        # 统计信息
        self.global_step = 0
        self.epoch = 0
        self.best_loss = float('inf')
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """
        训练一个epoch
        
        Args:
            train_loader: 训练数据加载器
            epoch: 当前epoch
        
        Returns:
            训练统计信息
        """
        self.model.train()
        total_loss = 0.0
        total_trans_loss = 0.0
        total_aux_loss = 0.0
        num_batches = 0
        
        # 检测是否在交互式终端
        import sys
        is_interactive = sys.stdout.isatty()
        
        if is_interactive:
            # 交互式：使用tqdm进度条
            progress_bar = tqdm(train_loader, desc=f'Epoch {epoch}')
        else:
            # 非交互式（SLURM）：使用简单迭代器
            progress_bar = train_loader
            total_batches = len(train_loader)
            self.logger.info(f'Epoch {epoch} 开始 - 共 {total_batches} batches')
        
        for batch_idx, batch in enumerate(progress_bar):
            # 将数据移到设备
            src = batch['src'].to(self.device)
            tgt_input = batch['tgt_input'].to(self.device)
            tgt_output = batch['tgt_output'].to(self.device)
            task_ids = batch.get('task_ids', None)
            if task_ids is not None:
                task_ids = task_ids.to(self.device)
            
            # 前向传播
            logits, aux_loss = self.model(src, tgt_input, task_ids)
            
            # 计算损失
            if hasattr(self.criterion, 'translation_loss'):
                # MoE损失
                loss, trans_loss, weighted_aux_loss = self.criterion(
                    logits, tgt_output, aux_loss
                )
            else:
                # 标准损失
                trans_loss = self.criterion(logits, tgt_output)
                loss = trans_loss
                weighted_aux_loss = torch.tensor(0.0)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            if self.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            
            # 更新参数
            self.optimizer.step()
            
            # 注意：ReduceLROnPlateau 的 step() 需要在epoch结束后用验证损失调用
            # 其他scheduler可以在每个batch后调用，但这里统一在epoch结束后处理
            
            # 统计
            total_loss += loss.item()
            total_trans_loss += trans_loss.item()
            total_aux_loss += weighted_aux_loss.item() if isinstance(weighted_aux_loss, torch.Tensor) else weighted_aux_loss
            num_batches += 1
            self.global_step += 1
            
            # TensorBoard记录
            if self.writer is not None:
                self.writer.add_scalar('Train/Loss', loss.item(), self.global_step)
                self.writer.add_scalar('Train/TransLoss', trans_loss.item(), self.global_step)
                self.writer.add_scalar('Train/AuxLoss', 
                                      weighted_aux_loss.item() if isinstance(weighted_aux_loss, torch.Tensor) else weighted_aux_loss,
                                      self.global_step)
                self.writer.add_scalar('Train/LearningRate', self.optimizer.param_groups[0]['lr'], self.global_step)
            
            # 更新显示
            if is_interactive:
                # 交互式：更新进度条
                progress_bar.set_postfix({
                    'loss': loss.item(),
                    'trans_loss': trans_loss.item(),
                    'lr': self.optimizer.param_groups[0]['lr']
                })
            else:
                # 非交互式：定期打印日志
                if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == total_batches:
                    avg_loss = total_loss / num_batches
                    avg_trans = total_trans_loss / num_batches
                    avg_aux = total_aux_loss / num_batches
                    lr = self.optimizer.param_groups[0]['lr']
                    self.logger.info(
                        f'  Batch [{batch_idx+1}/{total_batches}] '
                        f'Loss: {avg_loss:.4f} (Trans: {avg_trans:.4f}, Aux: {avg_aux:.4f}) '
                        f'LR: {lr:.2e}'
                    )
        
        return {
            'loss': total_loss / num_batches,
            'trans_loss': total_trans_loss / num_batches,
            'aux_loss': total_aux_loss / num_batches
        }
    
    def evaluate(
        self, 
        eval_loader: DataLoader, 
        save_translations: bool = False,
        output_file: Optional[str] = None,
        tokenizer = None,
        max_samples: int = 100
    ) -> Dict[str, float]:
        """
        评估模型
        
        Args:
            eval_loader: 评估数据加载器
            save_translations: 是否保存翻译结果
            output_file: 翻译结果输出文件路径
            tokenizer: 分词器（用于解码，如果save_translations=True则需要）
            max_samples: 最多保存的样本数（0表示保存所有）
        
        Returns:
            评估统计信息
        """
        self.model.eval()
        total_loss = 0.0
        total_trans_loss = 0.0
        total_aux_loss = 0.0
        num_batches = 0
        
        translations = []  # 存储翻译结果 [(src, ref, pred), ...]
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(eval_loader, desc='Evaluating')):
                src = batch['src'].to(self.device)
                tgt_input = batch['tgt_input'].to(self.device)
                tgt_output = batch['tgt_output'].to(self.device)
                task_ids = batch.get('task_ids', None)
                if task_ids is not None:
                    task_ids = task_ids.to(self.device)
                
                # 前向传播
                logits, aux_loss = self.model(src, tgt_input, task_ids)
                
                # 计算损失
                if hasattr(self.criterion, 'translation_loss'):
                    loss, trans_loss, weighted_aux_loss = self.criterion(
                        logits, tgt_output, aux_loss
                    )
                else:
                    trans_loss = self.criterion(logits, tgt_output)
                    loss = trans_loss
                    weighted_aux_loss = torch.tensor(0.0)
                
                total_loss += loss.item()
                total_trans_loss += trans_loss.item()
                total_aux_loss += weighted_aux_loss.item() if isinstance(weighted_aux_loss, torch.Tensor) else weighted_aux_loss
                num_batches += 1
                
                # 保存翻译结果
                if save_translations and tokenizer is not None:
                    # 生成翻译
                    generated = self.model.generate(
                        src, 
                        max_len=100,
                        bos_idx=tokenizer.bos_idx,
                        eos_idx=tokenizer.eos_idx
                    )
                    
                    batch_size = src.size(0)
                    for i in range(batch_size):
                        if max_samples > 0 and len(translations) >= max_samples:
                            break
                        
                        # 解码源文本
                        src_ids = src[i].cpu().tolist()
                        src_text = tokenizer.decode(src_ids, skip_special_tokens=True)
                        
                        # 解码参考文本（tgt_output是去掉第一个token的，需要加上）
                        ref_ids = tgt_output[i].cpu().tolist()
                        # 注意：tgt_output是target去掉第一个token，所以需要加上bos
                        ref_text = tokenizer.decode([tokenizer.bos_idx] + ref_ids, skip_special_tokens=True)
                        
                        # 解码生成的文本
                        pred_ids = generated[i].cpu().tolist()
                        pred_text = tokenizer.decode(pred_ids, skip_special_tokens=True)
                        
                        translations.append((src_text, ref_text, pred_text))
                    
                    if max_samples > 0 and len(translations) >= max_samples:
                        break
        
        eval_stats = {
            'loss': total_loss / num_batches,
            'trans_loss': total_trans_loss / num_batches,
            'aux_loss': total_aux_loss / num_batches
        }
        
        # TensorBoard记录
        if self.writer is not None:
            self.writer.add_scalar('Eval/Loss', eval_stats['loss'], self.epoch)
            self.writer.add_scalar('Eval/TransLoss', eval_stats['trans_loss'], self.epoch)
            self.writer.add_scalar('Eval/AuxLoss', eval_stats['aux_loss'], self.epoch)
        
        # 保存翻译结果
        if save_translations and translations and output_file:
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(f"# 验证集翻译结果 (Epoch {self.epoch})\n")
                f.write(f"# 共 {len(translations)} 个样本\n")
                f.write(f"# Loss: {eval_stats['loss']:.4f}, TransLoss: {eval_stats['trans_loss']:.4f}\n")
                f.write("# " + "="*80 + "\n\n")
                
                for idx, (src_text, ref_text, pred_text) in enumerate(translations, 1):
                    f.write(f"样本 {idx}:\n")
                    f.write(f"源文本: {src_text}\n")
                    f.write(f"参考:   {ref_text}\n")
                    f.write(f"翻译:   {pred_text}\n")
                    f.write("-" * 80 + "\n\n")
            
            self.logger.info(f"✅ 翻译结果已保存到: {output_file} ({len(translations)} 个样本)")
        
        return eval_stats
    
    def train(
        self,
        train_loader: DataLoader,
        num_epochs: int,
        eval_loader: Optional[DataLoader] = None,
        save_every: int = 1,
        start_epoch: int = 0
    ):
        """
        完整训练流程
        
        Args:
            train_loader: 训练数据加载器
            num_epochs: 训练轮数
            eval_loader: 评估数据加载器（可选）
            save_every: 每隔多少epoch保存一次
            start_epoch: 起始epoch（用于恢复训练）
        """
        self.logger.info(f'开始训练，从第 {start_epoch + 1} 轮到第 {num_epochs} 轮')
        
        for epoch in range(start_epoch + 1, num_epochs + 1):
            self.epoch = epoch
            
            # 训练
            train_stats = self.train_epoch(train_loader, epoch)
            self.logger.info(
                f'Epoch {epoch} 训练完成: '
                f'Loss={train_stats["loss"]:.4f}, '
                f'TransLoss={train_stats["trans_loss"]:.4f}, '
                f'AuxLoss={train_stats["aux_loss"]:.4f}'
            )
            
            # TensorBoard记录每个epoch的统计
            if self.writer is not None:
                self.writer.add_scalar('Epoch/TrainLoss', train_stats['loss'], epoch)
                self.writer.add_scalar('Epoch/TrainTransLoss', train_stats['trans_loss'], epoch)
                self.writer.add_scalar('Epoch/TrainAuxLoss', train_stats['aux_loss'], epoch)
            
            # 评估
            if eval_loader is not None:
                # 每个epoch保存翻译结果（最多100个样本）
                save_translations = (epoch % 5 == 0) or (epoch == num_epochs)  # 每5个epoch或最后一个epoch保存
                output_file = None
                if save_translations:
                    output_file = self.save_dir / f'validation_translations_epoch_{epoch}.txt'
                
                eval_stats = self.evaluate(
                    eval_loader,
                    save_translations=save_translations,
                    output_file=str(output_file) if output_file else None,
                    tokenizer=self.tokenizer,
                    max_samples=100
                )
                self.logger.info(
                    f'Epoch {epoch} 评估结果: '
                    f'Loss={eval_stats["loss"]:.4f}, '
                    f'TransLoss={eval_stats["trans_loss"]:.4f}, '
                    f'AuxLoss={eval_stats["aux_loss"]:.4f}'
                )
                
                # 更新学习率调度器（ReduceLROnPlateau需要验证损失）
                if self.scheduler is not None:
                    if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(eval_stats['loss'])
                    else:
                        self.scheduler.step()
                
                # 保存最佳模型（包含优化器状态用于恢复训练）
                if eval_stats['loss'] < self.best_loss:
                    self.best_loss = eval_stats['loss']
                    self.save_checkpoint('best_model.pt', keep_optimizer=True)
                    self.logger.info(f'保存最佳模型，loss={self.best_loss:.4f}')
            
            # 每个epoch都保存（不保存优化器状态，减小文件）
            self.save_checkpoint(f'checkpoint_epoch_{epoch}.pt', keep_optimizer=False)
        
        # 训练结束
        if self.writer is not None:
            self.writer.close()
        self.logger.info('训练完成！')
    
    def save_checkpoint(self, filename: str, keep_optimizer: bool = True):
        """
        保存检查点
        
        Args:
            filename: 文件名
            keep_optimizer: 是否保存优化器状态（设为False可减小文件大小）
        """
        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'best_loss': self.best_loss
        }
        
        # 可选：只在best_model时保存优化器状态
        if keep_optimizer:
            checkpoint['optimizer_state_dict'] = self.optimizer.state_dict()
            if self.scheduler is not None:
                checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # 使用临时文件避免保存失败
        temp_path = self.save_dir / f'{filename}.tmp'
        final_path = self.save_dir / filename
        
        try:
            # 清理内存
            gc.collect()
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            
            # 保存到临时文件
            torch.save(checkpoint, temp_path, _use_new_zipfile_serialization=True)
            
            # 保存成功后，重命名为最终文件名
            if temp_path.exists():
                if final_path.exists():
                    final_path.unlink()  # 删除旧文件
                temp_path.rename(final_path)
            
            file_size = final_path.stat().st_size / (1024 * 1024)  # MB
            self.logger.info(f'检查点已保存: {filename} ({file_size:.1f}MB)')
            
            # 清理旧的检查点
            self._cleanup_old_checkpoints()
            
        except Exception as e:
            self.logger.error(f'保存检查点失败: {e}')
            if temp_path.exists():
                temp_path.unlink()  # 清理临时文件
            # 不抛出异常，让训练继续
            
    def _cleanup_old_checkpoints(self):
        """清理旧的检查点，只保留最近的N个"""
        # 获取所有epoch检查点
        checkpoints = sorted(
            self.save_dir.glob('checkpoint_epoch_*.pt'),
            key=lambda p: p.stat().st_mtime
        )
        
        # 删除超出数量的旧检查点
        if len(checkpoints) > self.max_checkpoints:
            for old_ckpt in checkpoints[:-self.max_checkpoints]:
                old_ckpt.unlink()
                self.logger.info(f'清理旧检查点: {old_ckpt.name}')
    
    def load_checkpoint(self, filename: str):
        """加载检查点"""
        checkpoint = torch.load(self.save_dir / filename, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_loss = checkpoint['best_loss']
        
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.logger.info(f'检查点已加载: {filename}')

