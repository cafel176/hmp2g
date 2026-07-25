"""
net.py - 策略网络与评论家网络定义

定义了 Actor 和 Critic 网络结构：
1. Net: Actor 网络，包含观测编码器、注意力层、策略头
2. NetCentralCritic: 中央评论家网络，包含共享编码器和独立的价值头

支持特性：
- 观测归一化（DynamicNormFix）
- 策略共振（Policy Resonance）通过 CCategorical 实现
- 注意力机制处理多实体观测
"""

import torch, math, copy
import numpy as np
import torch.nn as nn
from torch.distributions.categorical import Categorical
from UTIL.colorful import print亮绿
from UTIL.tensor_ops import Args2tensor_Return2numpy, Args2tensor, __hashn__, my_view
from UTIL.tensor_ops import pt_inf
from UTIL.exp_helper import changed
from .ccategorical import CCategorical
from .foundation import AlgorithmConfig
from ALGORITHM.common.attention import SimpleAttention
from ALGORITHM.common.norm import DynamicNormFix
from ALGORITHM.common.net_manifest import weights_init



"""
    network initialize
"""
class Net(nn.Module):
    """
    Actor 策略网络

    网络结构：
    1. obs_encoder: 观测编码器（两层 MLP）
    2. attention_layer: 自注意力层，处理多实体观测
    3. policy_head: 策略头，输出动作 logits

    支持策略共振（Policy Resonance）：通过 CCategorical 实现
    支持观测归一化（DynamicNormFix）

    属性:
        update_cnt: 更新计数（Parameter，不参与梯度计算）
        _batch_norm: 观测归一化层（可选）
        ccategorical: 共振采样器（可选）
    """
    def __init__(self, rawob_dim, n_action, **kwargs):
        super().__init__()
        self.update_cnt = nn.Parameter(
            torch.zeros(1, requires_grad=False, dtype=torch.long), requires_grad=False)
        self.use_normalization = AlgorithmConfig.use_normalization
        self.use_policy_resonance = AlgorithmConfig.policy_resonance
        self.n_action = n_action
        if self.use_policy_resonance:
            self.ccategorical = CCategorical(kwargs['stage_planner'])
            self.is_resonance_active = lambda: kwargs['stage_planner'].is_resonance_active()

        h_dim = AlgorithmConfig.net_hdim

        # observation normalization
        if self.use_normalization:
            self._batch_norm = DynamicNormFix(rawob_dim, only_for_last_dim=True, exclude_one_hot=True, exclude_nan=True)

        n_entity = AlgorithmConfig.n_entity_placeholder
        
        # # # # # # # # # #  actor-critic share # # # # # # # # # # # #
        self.obs_encoder = nn.Sequential(nn.Linear(rawob_dim, h_dim), nn.ReLU(inplace=True), nn.Linear(h_dim, h_dim))
        self.attention_layer = SimpleAttention(h_dim=h_dim)
        # # # # # # # # # #        actor        # # # # # # # # # # # #
        _size = n_entity * h_dim
        self.policy_head = nn.Sequential(
            nn.Linear(_size, h_dim), nn.ReLU(inplace=True),
            nn.Linear(h_dim, h_dim//2), nn.ReLU(inplace=True),
            nn.Linear(h_dim//2, self.n_action))


        self.is_recurrent = False
        self.apply(weights_init)
        return

    def act(self, *args, **kargs):
        return self._act(*args, **kargs)

    def evaluate_actions(self, *args, **kargs):
        return self._act(*args, **kargs, eval_mode=True)

    def _act(self, obs=None, test_mode=None, eval_mode=False, eval_actions=None, avail_act=None, agent_ids=None, eprsn=None):
        """
        策略网络前向传播

        处理流程：
        1. 检测死亡智能体（观测全为 NaN）
        2. 可选观测归一化
        3. NaN 替换为 0
        4. 共享编码器：obs_encoder -> attention_layer
        5. 策略头输出 logits
        6. 根据是否启用策略共振选择采样方式

        参数:
            obs: 观测 [batch, n_entity, dim]
            test_mode: 测试模式标志
            eval_mode: 评估模式（训练时评估旧策略）
            eval_actions: 评估时使用的动作（用于计算 log_prob）
            avail_act: 可用动作掩码
            agent_ids: 智能体 ID
            eprsn: 共振标志

        返回:
            (act, 'vph', actLogProbs) 非评估模式
            ('vph', actLogProbs, distEntropy, probs, others) 评估模式
        """
        assert not (self.forbidden)
        mask_dead = torch.isnan(obs).any(-1)    # find dead agents
        
        # if not (obs[..., -3+self.tp][~mask_dead] == -1).all().item():
        #     assert False
        
        if self.static:
            assert self.gp >=1
            
        # if not test_mode: assert not self.forbidden
        eval_act = eval_actions if eval_mode else None
        others = {}
        if self.use_normalization:
            if torch.isnan(obs).all(): pass
            else: obs = self._batch_norm(obs, freeze=(eval_mode or test_mode or self.static))

        mask_dead = torch.isnan(obs).any(-1)
        obs = torch.nan_to_num_(obs, 0)         # replace dead agents' obs, from NaN to 0
        
        # # # # # # # # # # actor-critic share # # # # # # # # # # # #
        baec = self.obs_encoder(obs)
        baec = self.attention_layer(k=baec,q=baec,v=baec, mask=mask_dead)

        # # # # # # # # # # actor # # # # # # # # # # # #
        at_bac = my_view(baec,[0,0,-1])
        logits = self.policy_head(at_bac)
        
        # choose action selector
        logit2act = self._logit2act_rsn if self.use_policy_resonance and self.is_resonance_active() else self._logit2act
        
        # apply action selector
        act, actLogProbs, distEntropy, probs = logit2act(   logits, 
                                                            eval_mode=eval_mode,
                                                            test_mode=(test_mode or self.static), 
                                                            eval_actions=eval_act, 
                                                            avail_act=avail_act,
                                                            eprsn=eprsn)
        
        

        if not eval_mode: return act, 'vph', actLogProbs
        else:             return 'vph', actLogProbs, distEntropy, probs, others

    def _logit2act_rsn(self, logits_agent_cluster, eval_mode, test_mode, eval_actions=None, avail_act=None, eprsn=None):
        """
        带策略共振的 logits 到动作转换

        使用 CCategorical 采样器，在采样过程中抑制最大概率动作，
        鼓励探索。仅在策略共振激活时使用。

        参数:
            logits_agent_cluster: 网络输出的原始 logits
            eval_mode: 评估模式
            test_mode: 测试模式
            eval_actions: 评估时使用的动作
            avail_act: 可用动作掩码
            eprsn: 共振标志

        返回:
            (act, actLogProbs, distEntropy, probs)
        """
        if avail_act is not None: logits_agent_cluster = torch.where(avail_act>0, logits_agent_cluster, -pt_inf())
        act_dist = self.ccategorical.feed_logits(logits_agent_cluster)
        
        if not test_mode: act = self.ccategorical.sample(act_dist, eprsn) if not eval_mode else eval_actions
        else:             act = torch.argmax(act_dist.probs, axis=2)
        # the policy gradient loss will feedback from here
        actLogProbs = self._get_act_log_probs(act_dist, act) 
        # sum up the log prob of all agents
        distEntropy = act_dist.entropy().mean(-1) if eval_mode else None
        return act, actLogProbs, distEntropy, act_dist.probs

    def _logit2act(self, logits_agent_cluster, eval_mode, test_mode, eval_actions=None, avail_act=None, **kwargs):
        """
        标准 logits 到动作转换（无策略共振）

        使用标准 Categorical 分布进行采样。

        参数:
            logits_agent_cluster: 网络输出的原始 logits
            eval_mode: 评估模式
            test_mode: 测试模式
            eval_actions: 评估时使用的动作
            avail_act: 可用动作掩码

        返回:
            (act, actLogProbs, distEntropy, probs)
        """
        if avail_act is not None: logits_agent_cluster = torch.where(avail_act>0, logits_agent_cluster, -pt_inf())
        act_dist = Categorical(logits = logits_agent_cluster)
        if not test_mode:  act = act_dist.sample() if not eval_mode else eval_actions
        else:              act = torch.argmax(act_dist.probs, axis=2)
        actLogProbs = self._get_act_log_probs(act_dist, act) # the policy gradient loss will feedback from here
        # sum up the log prob of all agents
        distEntropy = act_dist.entropy().mean(-1) if eval_mode else None
        return act, actLogProbs, distEntropy, act_dist.probs

    @staticmethod
    def _get_act_log_probs(distribution, action):
        """计算动作的对数概率"""
        return distribution.log_prob(action.squeeze(-1)).unsqueeze(-1)
    
    


class NetCentralCritic(nn.Module):
    """
    中央评论家网络

    与 Actor 共享观测编码器，额外包含独立的价值头。
    评估全局状态价值，为 PPO 提供 baseline。

    网络结构：
    1. obs_encoder: 与 Actor 共享的观测编码器
    2. attention_layer: 共享注意力层
    3. ct_encoder: 评论家专用编码器
    4. ct_attention_layer: 评论家专用注意力层
    5. get_value: 价值头，输出标量价值估计
    """
    def __init__(self, rawob_dim, n_action, **kwargs):
        super().__init__()
        self.update_cnt = nn.Parameter(
            torch.zeros(1, requires_grad=False, dtype=torch.long), requires_grad=False)
        self.use_normalization = AlgorithmConfig.use_normalization
        self.use_policy_resonance = AlgorithmConfig.policy_resonance
        self.n_action = n_action
        
        
        if self.use_policy_resonance:
            self.ccategorical = CCategorical(kwargs['stage_planner'])
            self.is_resonance_active = lambda: kwargs['stage_planner'].is_resonance_active()

        h_dim = AlgorithmConfig.net_hdim

        # observation normalization
        if self.use_normalization:
            self._batch_norm = DynamicNormFix(rawob_dim, only_for_last_dim=True, exclude_one_hot=True, exclude_nan=True)

        n_entity = AlgorithmConfig.n_entity_placeholder
        
        # # # # # # # # # #  actor-critic share # # # # # # # # # # # #
        self.obs_encoder = nn.Sequential(nn.Linear(rawob_dim, h_dim), nn.ReLU(inplace=True), nn.Linear(h_dim, h_dim))
        self.attention_layer = SimpleAttention(h_dim=h_dim)

        # # # # # # # # # # critic # # # # # # # # # # # #
        
        _size = n_entity * h_dim
        self.ct_encoder = nn.Sequential(nn.Linear(_size, h_dim), nn.ReLU(inplace=True), nn.Linear(h_dim, h_dim))
        self.ct_attention_layer = SimpleAttention(h_dim=h_dim)
        self.get_value = nn.Sequential(nn.Linear(h_dim, h_dim), nn.ReLU(inplace=True),nn.Linear(h_dim, 1))


        self.is_recurrent = False
        self.apply(weights_init)
        return



    def estimate_state(self, obs=None, test_mode=None, eval_mode=False, eval_actions=None, avail_act=None, agent_ids=None, eprsn=None):
        """
        状态价值估计

        使用共享编码器和评论家专用编码器计算状态价值。

        参数:
            obs: 观测 [batch, n_entity, dim]
            test_mode: 测试模式
            eval_mode: 评估模式
            eval_actions: 评估动作（未使用）
            avail_act: 可用动作（未使用）
            agent_ids: 智能体 ID（未使用）
            eprsn: 共振标志（未使用）

        返回:
            value: 状态价值估计 [batch, n_agent, 1]
        """
        if self.use_normalization:
            if torch.isnan(obs).all(): pass
            else: obs = self._batch_norm(obs, freeze=(eval_mode or test_mode))

        mask_dead = torch.isnan(obs).any(-1)
        obs = torch.nan_to_num_(obs, 0)         # replace dead agents' obs, from NaN to 0
        
        # # # # # # # # # # actor-critic share # # # # # # # # # # # #
        baec = self.obs_encoder(obs)
        baec = self.attention_layer(k=baec,q=baec,v=baec, mask=mask_dead)

        # # # # # # # # # # critic # # # # # # # # # # # #
        ct_bac = my_view(baec,[0,0,-1])
        ct_bac = self.ct_encoder(ct_bac)
        ct_bac = self.ct_attention_layer(k=ct_bac,q=ct_bac,v=ct_bac)
        value = self.get_value(ct_bac)
        return value
        
