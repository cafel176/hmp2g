"""
Logit 到动作转换模块
提供将策略网络的 logit 输出转换为具体动作的多种方法，
支持类别分布采样、共振策略采样和贪婪动作选择。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical
from UTIL.tensor_ops import my_view, Args2tensor_Return2numpy, Args2tensor
from UTIL.tensor_ops import pt_inf



"""
    network initialize
"""
class Logit2Act(nn.Module):
    """Logit 到动作转换基类
    
    提供多种从 logit 到动作的转换策略，包括标准采样、
    共振策略采样（policy resonance）和熵拆分等变体。
    所有方法都返回 (动作, 动作对数概率, 分布熵, 动作概率) 元组。
    """
    def __init__(self, *args, **kwargs):
        super().__init__()

    def _logit2act_rsn(self, logits_agent_cluster, eval_mode, greedy, eval_actions=None, avail_act=None, eprsn=None):
        """共振策略 logit 转动作（使用 ccategorical 分布）
        
        使用共振策略分布（ccategorical）进行动作采样。
        
        参数:
            logits_agent_cluster: 智能体集群的 logit 值
            eval_mode: 是否为评估模式
            greedy: 是否使用贪婪策略（argmax）
            eval_actions: 评估模式下的预设动作
            avail_act: 可用动作掩码
            eprsn: 共振策略参数
            
        返回:
            tuple: (动作, 动作对数概率, 分布熵, 动作概率)
        """
        if avail_act is not None: logits_agent_cluster = torch.where(avail_act>0, logits_agent_cluster, -pt_inf())
        act_dist = self.ccategorical.feed_logits(logits_agent_cluster)
        
        if not greedy:    act = self.ccategorical.sample(act_dist, eprsn) if not eval_mode else eval_actions
        else:             act = torch.argmax(act_dist.probs, axis=2)
        # the policy gradient loss will feedback from here
        actLogProbs = self._get_act_log_probs(act_dist, act) 
        # sum up the log prob of all agents
        distEntropy = act_dist.entropy().mean(-1) if eval_mode else None
        return act, actLogProbs, distEntropy, act_dist.probs

    def _logit2act(self, logits_agent_cluster, eval_mode, greedy, eval_actions=None, avail_act=None, **kwargs):
        """标准 logit 转动作（使用 PyTorch Categorical 分布）
        
        使用标准类别分布进行动作采样。
        
        参数:
            logits_agent_cluster: 智能体集群的 logit 值
            eval_mode: 是否为评估模式
            greedy: 是否使用贪婪策略
            eval_actions: 评估模式下的预设动作
            avail_act: 可用动作掩码
            
        返回:
            tuple: (动作, 动作对数概率, 分布熵, 动作概率)
        """
        if avail_act is not None: logits_agent_cluster = torch.where(avail_act>0, logits_agent_cluster, -pt_inf())
        act_dist = Categorical(logits = logits_agent_cluster)
        if not greedy:     act = act_dist.sample() if not eval_mode else eval_actions
        else:              act = torch.argmax(act_dist.probs, axis=2)
        actLogProbs = self._get_act_log_probs(act_dist, act) # the policy gradient loss will feedback from here
        # sum up the log prob of all agents
        distEntropy = act_dist.entropy().mean(-1) if eval_mode else None
        return act, actLogProbs, distEntropy, act_dist.probs

    def _logit2act_entropy_split(self, logits_agent_cluster, eval_mode, greedy, eval_actions=None, avail_act=None, **kwargs):
        """熵不取均值的 logit 转动作
        
        与 _logit2act 的区别在于 distEntropy 不取均值，
        保留每个智能体维度的熵值。
        
        参数:
            logits_agent_cluster: 智能体集群的 logit 值
            eval_mode: 是否为评估模式
            greedy: 是否使用贪婪策略
            eval_actions: 评估模式下的预设动作
            avail_act: 可用动作掩码
            
        返回:
            tuple: (动作, 动作对数概率, 分布熵（未取均值）, 动作概率)
        """
        if avail_act is not None: logits_agent_cluster = torch.where(avail_act>0, logits_agent_cluster, -pt_inf())
        act_dist = Categorical(logits = logits_agent_cluster)
        if not greedy:     act = act_dist.sample() if not eval_mode else eval_actions
        else:              act = torch.argmax(act_dist.probs, axis=2)
        actLogProbs = self._get_act_log_probs(act_dist, act) # the policy gradient loss will feedback from here
        # sum up the log prob of all agents
        distEntropy = act_dist.entropy() if eval_mode else None
        return act, actLogProbs, distEntropy, act_dist.probs

    def _logit2act_rsn_entropy_split(self, logits_agent_cluster, eval_mode, greedy, eval_actions=None, avail_act=None, eprsn=None):
        """共振策略 + 熵不取均值的 logit 转动作
        
        结合共振策略分布和熵不取均值的变体。
        
        参数:
            logits_agent_cluster: 智能体集群的 logit 值
            eval_mode: 是否为评估模式
            greedy: 是否使用贪婪策略
            eval_actions: 评估模式下的预设动作
            avail_act: 可用动作掩码
            eprsn: 共振策略参数
            
        返回:
            tuple: (动作, 动作对数概率, 分布熵（未取均值）, 动作概率)
        """

    @staticmethod
    def _get_act_log_probs(distribution, action):
        """获取动作的对数概率
        
        参数:
            distribution: 概率分布对象
            action: 采样的动作
            
        返回:
            动作对应的对数概率
        """
        return distribution.log_prob(action.squeeze(-1)).unsqueeze(-1)
        

    @Args2tensor_Return2numpy
    def act(self, *args, **kargs):
        """执行动作（自动处理 NumPy <-> Tensor 转换）
        
        调用子类的 _act 方法执行 logit 到动作的转换。
        
        返回:
            NumPy 数组格式的动作输出
        """
        return self._act(*args, **kargs)

    @Args2tensor
    def evaluate_actions(self, *args, **kargs):
        """评估动作（评估模式）
        
        与 act 的区别在于 eval_mode=True，使用预设的评估动作。
        
        返回:
            张量格式的动作输出
        """
        return self._act(*args, **kargs, eval_mode=True)

