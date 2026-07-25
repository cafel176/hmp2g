"""
stage_planner.py - 策略共振阶段规划器

管理策略共振（Policy Resonance）的生命周期：
1. 初始阶段：等待归一化稳定
2. 激活阶段：启动策略共振，逐步增加共振强度
3. 维持阶段：保持最大共振强度

策略共振机制：以概率 yita 抑制最大概率动作的选取，鼓励探索。
"""

from .foundation import AlgorithmConfig
from UTIL.colorful import *

class PolicyRsnConfig:
    """策略共振参数配置"""
    resonance_start_at_update = 10  # 共振开始的更新轮数
    yita_min_prob = 0.15            # 共振概率最小值（应 >= 1/n_action）
    yita_max = 0.75                 # 共振概率最大值
    yita_inc_per_update = 0.0075    # 每轮共振概率增量（约 500 轮达到最大）

class StagePlanner:
    """
    阶段规划器

    管理训练阶段和策略共振的生命周期。
    控制 yita 参数的渐进式增长。

    属性:
        resonance_active: 共振是否激活
        yita: 当前共振概率
        freeze_body: 是否冻结共享编码器
        update_cnt: 更新计数
        trainer: PPO 训练器引用
    """
    def __init__(self, mcv) -> None:
        if AlgorithmConfig.policy_resonance:
            self.resonance_active = False
            self.yita = 0
            self.yita_min_prob = PolicyRsnConfig.yita_min_prob
        self.freeze_body = False
        self.update_cnt = 0
        self.mcv = mcv
        self.trainer = None
        if AlgorithmConfig.wait_norm_stable:
            self.wait_norm_stable_cnt = 2
        else:
            self.wait_norm_stable_cnt = 0
        return
    
    def is_resonance_active(self,):
        """检查共振是否激活"""
        return self.resonance_active
    
    def is_body_freeze(self,):
        """检查共享体是否冻结"""
        return self.freeze_body
    
    def get_yita(self):
        """获取当前共振概率"""
        return self.yita
    
    def get_yita_min_prob(self):
        """获取共振概率最小值"""
        return PolicyRsnConfig.yita_min_prob
    
    def can_exec_trainning(self):
        """
        检查是否可执行训练

        在初始阶段等待归一化统计量稳定，
        跳过前几次训练以避免不稳定的梯度。
        """
        if self.wait_norm_stable_cnt > 0:
            print亮绿('waiting initial normalization stable, skip training!')
            self.wait_norm_stable_cnt -= 1
            return False
        else:
            return True

    def update_plan(self):
        """
        更新阶段规划

        每次训练更新后调用：
        1. 增加更新计数
        2. 根据共振状态更新策略
        """
        self.update_cnt += 1
        if AlgorithmConfig.policy_resonance:
            if self.resonance_active:
                self.when_pr_active()
            elif not self.resonance_active:
                self.when_pr_inactive()
        return
    
    def activate_pr(self):
        """激活策略共振：锁定共享体，训练器切换到仅训练策略头"""
        self.resonance_active = True
        self.freeze_body = True
        self.trainer.freeze_body()

    def when_pr_inactive(self):
        """
        共振未激活时的处理

        检查是否到达激活时机（update_cnt > resonance_start_at_update），
        如果到达则激活共振。
        """
        assert not self.resonance_active
        if PolicyRsnConfig.resonance_start_at_update >= 0:
            # mean need to activate pr later
            if self.update_cnt > PolicyRsnConfig.resonance_start_at_update:
                # time is up, activate pr
                self.activate_pr()
        # log
        pr = 1 if self.resonance_active else 0
        self.mcv.rec(pr, 'resonance')
        self.mcv.rec(self.yita, 'self.yita')

    def when_pr_active(self):
        """
        共振激活时的处理

        逐步增加 yita 值直到最大值。
        """
        assert self.resonance_active
        self._update_yita()
        # log
        pr = 1 if self.resonance_active else 0
        self.mcv.rec(pr, 'resonance')
        self.mcv.rec(self.yita, 'self.yita')

    def _update_yita(self):
        '''
            increase self.yita by @yita_inc_per_update per function call
        '''
        self.yita += PolicyRsnConfig.yita_inc_per_update
        if self.yita > PolicyRsnConfig.yita_max:
            self.yita = PolicyRsnConfig.yita_max
        print亮绿('yita update:', self.yita)
