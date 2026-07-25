# ============================================================
# 模块: stage_planner.py
# 用途: 阶段规划器，管理策略共鸣 (Policy Resonance) 的激活、
#       yita 参数调度（支持 -sin/-cos/slow-inc/feedback 模式）、
#       共鸣智能体组合 (eprsn) 生成，以及划分树 (DivTree) 挂钩。
# ============================================================
import math
import numpy as np
from .foundation import AlgorithmConfig
from UTIL.colorful import *

class PolicyRsnConfig:
    """
    策略共鸣 (Policy Resonance) 配置。
    控制共鸣激活时机、yita 调度方法和循环周期。
    """
    resonance_start_at_update = 1
    yita_min_prob = 0.15  #  should be >= (1/n_action)
    yita_max = 0.5
    yita_inc_per_update = 0.0075 # (increase to 0.75 in 500 updates)
    freeze_critic = False
    
    yita_shift_method = '-sin'
    yita_shift_cycle = 1000


class StagePlanner:
    """
    阶段规划器。
    管理策略共鸣的激活和调度、yita 参数更新、
    共鸣智能体组合 (eprsn) 生成，以及划分树 (DivTree) 挂钩。
    
    关键属性:
        resonance_active: 共鸣是否激活
        yita: 策略共鸣参数
        freeze_body: 是否冻结网络主体（仅训练头部）
        eprsn: 每个环境的共鸣智能体组合
        feedback_controller: 反馈式调度器
    """
    def __init__(self, n_agent, mcv) -> None:
        if AlgorithmConfig.use_policy_resonance:
            self.resonance_active = False
            self.yita = 0
            self.yita_min_prob = PolicyRsnConfig.yita_min_prob
        self.freeze_body = False
        self.update_cnt = 0
        self.mcv = mcv
        self.trainer = None
        self.n_agent = n_agent
        if PolicyRsnConfig.yita_shift_method == 'feedback':
            from .scheduler import FeedBackPolicyResonance
            self.feedback_controller = FeedBackPolicyResonance(mcv)
        else:
            self.feedback_controller = None

        mapLevel2PrNumLs = np.floor(np.arange(AlgorithmConfig.distribution_precision) / AlgorithmConfig.distribution_precision * n_agent)
        self.mapLevel2PrNumLs = mapLevel2PrNumLs.astype(np.int64)
        self.mapPrNum2LevelLs = {j:i for i,j in enumerate(self.mapLevel2PrNumLs)}

    def mapLevel2PrNum(self, i):
        """将 BAL 级别映射为共鸣智能体数量。"""
        return self.mapLevel2PrNumLs[i]

    def mapPrNum2Level(self, j):
        """将共鸣智能体数量映射为 BAL 级别。"""
        assert j in self.mapPrNum2LevelLs, f'j={j},self.mapPrNum2LevelLs={self.mapPrNum2LevelLs}'
        return self.mapPrNum2LevelLs[j]

    def n_pr_distribution(self, n_thread, n_agent):
        """生成共鸣智能体数量的分布。"""
        # low = np.array(AlgorithmConfig.ct_target_distribute).min()
        # high = np.array(AlgorithmConfig.ct_target_distribute).max()+1
        # lv = np.random.randint(low=low, high=high, size=n_thread)
        lv = np.random.choice(AlgorithmConfig.ct_target_distribute, n_thread, replace=True)
        # lv = np.random.randint(low=0, high=AlgorithmConfig.distribution_precision, size=n_thread)
        # lv = np.random.randint(low=0, high=1, size=n_thread)

        npr = np.array(list(map(self.mapLevel2PrNum, lv)))
        # check = np.array(list(map(self.mapPrNum2Level, npr)))
        # assert (check==lv).all()

        return npr

    def uprate_eprsn(self, n_thread):
        """
            共鸣组合的生成
        """
        # eprsn_yita = self.yita
        n_pr_agent = self.n_pr_distribution(n_thread, self.n_agent) # np.random.rand(n_thread) < eprsn_yita
        self.eprsn = []
        for n_pr in n_pr_agent: 
            self.eprsn.append(self.generate_random_n_hot_vector(vlength=self.n_agent, n=int(n_pr)))
        self.eprsn = np.stack(self.eprsn)
        return self.eprsn

    def generate_random_n_hot_vector(self, vlength, n):
        """
        生成随机 n-hot 向量。
        
        参数:
            vlength: 向量长度
            n: 设置为 True 的元素数量
        返回:
            布尔数组，形状为 (vlength,)
        """
        pick = np.random.choice(vlength, n, replace=False)
        tmp = np.zeros(vlength, dtype=np.bool)
        tmp[pick] = True
        return tmp

    def is_resonance_active(self,):
        """判断策略共鸣是否激活。"""
        return self.resonance_active
    
    def is_body_freeze(self,):
        """判断网络主体是否冻结。"""
        return self.freeze_body
    
    def get_yita(self):
        """获取当前 yita 值。"""
        return self.yita
    
    def get_yita_min_prob(self):
        """获取 yita 最小概率裁剪值。"""
        return PolicyRsnConfig.yita_min_prob
    
    def can_exec_trainning(self):
        """判断是否可以执行训练。"""
        return True

    def update_plan(self):
        """更新阶段规划：增加更新计数并根据共鸣状态执行对应逻辑。"""
        if AlgorithmConfig.use_policy_resonance:
            if self.resonance_active:
                self.when_pr_active()
            elif not self.resonance_active:
                self.when_pr_inactive()
        return

    def update_test_winrate(self, win_rate):
        if self.feedback_controller is not None:
            self.feedback_controller.step(win_rate)
    
    def activate_pr(self):
        self.resonance_active = True
        self.freeze_body = True
        if PolicyRsnConfig.freeze_critic:
            self.trainer.freeze_body()

    def when_pr_inactive(self):
        assert not self.resonance_active
        if PolicyRsnConfig.resonance_start_at_update >= 0:
            # mean need to activate pr later
            if self.update_cnt > PolicyRsnConfig.resonance_start_at_update:
                # time is up, activate pr
                self.activate_pr()
        # log
        pr = 1 if self.resonance_active else 0
        self.mcv.rec(pr, 'resonance')
        self.mcv.rec(self.yita, 'yita')
    def when_pr_active(self):
        assert self.resonance_active
        self._update_yita()
        # log
        pr = 1 if self.resonance_active else 0
        self.mcv.rec(pr, 'resonance')
        self.mcv.rec(self.yita, 'yita')

    def _update_yita(self):
        """
        更新 yita 参数。支持多种调度方法:
        - -cos: 余弦周期调度
        - -sin: 正弦周期调度
        - slow-inc: 线性递增
        - feedback: 反馈式调度（基于胜率）
        """
        if PolicyRsnConfig.yita_shift_method == '-cos':
            self.yita = PolicyRsnConfig.yita_max
            t = -math.cos(2*math.pi/PolicyRsnConfig.yita_shift_cycle * self.update_cnt) * PolicyRsnConfig.yita_max
            if t<=0: self.yita = 0
            else: self.yita = t
            print亮绿('yita update:', self.yita)

        elif PolicyRsnConfig.yita_shift_method == '-sin':
            self.yita = PolicyRsnConfig.yita_max
            t = -math.sin(2*math.pi/PolicyRsnConfig.yita_shift_cycle * self.update_cnt) * PolicyRsnConfig.yita_max
            if t<=0: self.yita = 0
            else: self.yita = t
            print亮绿('yita update:', self.yita)

        elif PolicyRsnConfig.yita_shift_method == 'slow-inc':
            self.yita += PolicyRsnConfig.yita_inc_per_update
            if self.yita > PolicyRsnConfig.yita_max:
                self.yita = PolicyRsnConfig.yita_max
            print亮绿('yita update:', self.yita)

        elif PolicyRsnConfig.yita_shift_method == 'feedback':
            self.yita = self.feedback_controller.recommanded_yita
            print亮绿('yita update:', self.yita)
            
        else:
            assert False

