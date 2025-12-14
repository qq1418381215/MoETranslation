"""
Early Stopping 实现

当验证Loss在指定的patience个epoch内没有改善时，自动停止训练。
"""
import logging


class EarlyStopping:
    """
    Early Stopping 机制
    
    当验证指标在patience个epoch内没有改善超过min_delta时，
    触发停止信号。
    """
    
    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0,
        mode: str = 'min',
        verbose: bool = True
    ):
        """
        Args:
            patience: 容忍多少个epoch没有改善
            min_delta: 最小改善幅度（低于此值视为没有改善）
            mode: 'min'表示指标越小越好，'max'表示越大越好
            verbose: 是否打印详细信息
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        
        self.counter = 0
        self.best_score = None
        self.should_stop = False
        self.logger = logging.getLogger(__name__)
        
        if mode == 'min':
            self.monitor_op = lambda a, b: a < b - min_delta
        elif mode == 'max':
            self.monitor_op = lambda a, b: a > b + min_delta
        else:
            raise ValueError(f"mode必须是'min'或'max'，得到: {mode}")
    
    def __call__(self, score: float, epoch: int = None) -> bool:
        """
        检查是否应该停止训练
        
        Args:
            score: 当前的评估指标（如验证Loss）
            epoch: 当前epoch（用于日志）
            
        Returns:
            bool: 是否应该停止训练
        """
        if self.best_score is None:
            # 第一次调用
            self.best_score = score
            if self.verbose:
                msg = f'Early Stopping初始化: best_score={score:.6f}'
                if epoch is not None:
                    msg = f'[Epoch {epoch}] {msg}'
                self.logger.info(msg)
            return False
        
        if self.monitor_op(score, self.best_score):
            # 有改善
            improvement = abs(score - self.best_score)
            self.best_score = score
            self.counter = 0
            if self.verbose:
                msg = f'验证指标改善 {improvement:.6f} -> best_score={score:.6f}'
                if epoch is not None:
                    msg = f'[Epoch {epoch}] {msg}'
                self.logger.info(msg)
            return False
        else:
            # 没有改善
            self.counter += 1
            if self.verbose:
                msg = (f'验证指标无改善 (score={score:.6f}, '
                       f'best={self.best_score:.6f}, '
                       f'counter={self.counter}/{self.patience})')
                if epoch is not None:
                    msg = f'[Epoch {epoch}] {msg}'
                self.logger.info(msg)
            
            if self.counter >= self.patience:
                self.should_stop = True
                if self.verbose:
                    msg = (f'Early Stopping触发！'
                           f'{self.patience}个epoch无改善，停止训练')
                    if epoch is not None:
                        msg = f'[Epoch {epoch}] {msg}'
                    self.logger.info(msg)
                return True
        
        return False
    
    def reset(self):
        """重置Early Stopping状态"""
        self.counter = 0
        self.best_score = None
        self.should_stop = False
        if self.verbose:
            self.logger.info('Early Stopping已重置')
    
    def state_dict(self):
        """返回状态字典（用于保存检查点）"""
        return {
            'counter': self.counter,
            'best_score': self.best_score,
            'should_stop': self.should_stop
        }
    
    def load_state_dict(self, state_dict):
        """加载状态字典（用于恢复训练）"""
        self.counter = state_dict['counter']
        self.best_score = state_dict['best_score']
        self.should_stop = state_dict['should_stop']
        if self.verbose:
            self.logger.info(
                f'Early Stopping状态已恢复: '
                f'counter={self.counter}, best_score={self.best_score}'
            )


class EarlyStoppingWithWarmup(EarlyStopping):
    """
    带Warmup的Early Stopping
    
    在前warmup_epochs个epoch不检查，避免训练初期的不稳定。
    """
    
    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0,
        mode: str = 'min',
        verbose: bool = True,
        warmup_epochs: int = 5
    ):
        """
        Args:
            patience: 容忍多少个epoch没有改善
            min_delta: 最小改善幅度
            mode: 'min'表示指标越小越好，'max'表示越大越好
            verbose: 是否打印详细信息
            warmup_epochs: 前N个epoch不检查Early Stopping
        """
        super().__init__(patience, min_delta, mode, verbose)
        self.warmup_epochs = warmup_epochs
        self.current_epoch = 0
    
    def __call__(self, score: float, epoch: int = None) -> bool:
        """
        检查是否应该停止训练（带warmup）
        
        Args:
            score: 当前的评估指标
            epoch: 当前epoch
            
        Returns:
            bool: 是否应该停止训练
        """
        if epoch is not None:
            self.current_epoch = epoch
        else:
            self.current_epoch += 1
        
        # Warmup期间不检查
        if self.current_epoch <= self.warmup_epochs:
            if self.best_score is None or self.monitor_op(score, self.best_score):
                self.best_score = score
            if self.verbose and self.current_epoch == self.warmup_epochs:
                self.logger.info(
                    f'Early Stopping Warmup完成 (epoch {self.warmup_epochs}), '
                    f'从下一个epoch开始监控'
                )
            return False
        
        # Warmup后正常检查
        return super().__call__(score, epoch)
    
    def reset(self):
        """重置状态"""
        super().reset()
        self.current_epoch = 0
    
    def state_dict(self):
        """返回状态字典"""
        state = super().state_dict()
        state['current_epoch'] = self.current_epoch
        return state
    
    def load_state_dict(self, state_dict):
        """加载状态字典"""
        super().load_state_dict(state_dict)
        self.current_epoch = state_dict.get('current_epoch', 0)

