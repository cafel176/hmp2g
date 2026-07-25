# ============================================================
# 模块: scheduler.py
# 用途: 反馈式策略共鸣调度器，监控胜率指标，
#       在性能停滞时自动调整 yita 参数。
# ============================================================
import numpy as np
# 代码参考自 site-packages/torch/optim/lr_scheduler.py
class FeedBackPolicyResonance:
    """
    反馈式策略共鸣调度器。
    监控胜率指标，当性能停滞超过 patience 次后，
    自动增加 yita 参数以提高探索率。
    
    关键属性:
        best: 最佳胜率
        num_bad_epochs: 连续未改善的 epoch 数
        patience: 允许的最大停滞次数
        recommanded_yita: 推荐使用的 yita 值
    """
    def __init__(self, mcv) -> None:
        self.last_epoch = 0
        self.best = -np.inf
        self.num_bad_epochs = 0
        self.patience = 50
        self.cooldown_counter = 0
        self.cooldown = 50
        self.threshold = 0.01
        self.recommanded_yita = 0
        self.recommanded_yita_max_limit = 0.8
        self.recommanded_yita_inc_unit = 0.1
        self.mcv = mcv

    def step(self, metrics):
        # convert `metrics` to float, in case it's a zero-dim Tensor
        current = float(metrics)
        # when win rate tooo low, be infinitely patient
        if metrics > 0:
            epoch = self.last_epoch + 1
            self.last_epoch = epoch

            if self.is_better(current, self.best):
                self.best = current
                self.num_bad_epochs = 0
            else:
                self.num_bad_epochs += 1

            if self.in_cooldown:
                self.cooldown_counter -= 1
                self.num_bad_epochs = 0  # ignore any bad epochs in cooldown

            if self.num_bad_epochs > self.patience:
                self._do_some_adjustment(epoch)
                self.cooldown_counter = self.cooldown
                self.num_bad_epochs = 0

        self.mcv.rec(self.cooldown_counter, 'cooldown_counter')
        self.mcv.rec(self.num_bad_epochs, 'num_bad_epochs')

    @property
    def in_cooldown(self):
        """判断是否处于冷却期（调整后的等待期）。"""
        return self.cooldown_counter > 0

    def _do_some_adjustment(self, epoch):
        """
        执行 yita 调整：增加 recommended_yita 直到达到上限。
        
        参数:
            epoch: 当前 epoch
        """
        self.recommanded_yita += self.recommanded_yita_inc_unit
        if self.recommanded_yita > self.recommanded_yita_max_limit:
            self.recommanded_yita = self.recommanded_yita_max_limit

    def is_better(self, a, best):
        """判断新值是否优于最佳值（超过阈值）。"""
        return a > best + self.threshold
