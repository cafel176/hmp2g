"""
ccategorical.py - 自定义分类分布采样模块

该模块实现了增强的分类分布采样策略，支持策略共振(policy resonance)机制。
核心功能：在策略采样过程中，以一定概率(yita)抑制最大概率动作的选择，
从而鼓励探索并防止策略过早收敛到局部最优。

主要函数：
- random_process: 基础随机过程，抑制最大概率动作
- random_process_allow_big_yita: 改进版本，支持更大的yita值
- random_process_with_clamp3: 最终版本，增加概率截断和rsn_flag控制
"""

from torch.distributions.categorical import Categorical
import torch
from .foundation import AlgorithmConfig
from UTIL.tensor_ops import repeat_at, _2tensor
from torch.distributions import kl_divergence
EPS = 1e-9
# yita = p_hit = 0.14

def random_process(probs, rsn_flag):
    """
    基础随机过程：以概率 yita 抑制最大概率动作的采样

    核心思想：在策略共振模式下，通过降低最大概率动作的选中概率，
    强制智能体尝试次优动作，从而增加策略多样性。

    参数:
        probs: 动作概率分布 [batch, n_actions]
        rsn_flag: 是否处于共振模式标志
                  若为True，直接返回argmax（确定性选择）
                  若为False，进行随机采样（抑制最大概率）

    返回:
        samp: 采样得到的动作索引
    """
    yita = AlgorithmConfig.yita
    with torch.no_grad():
        max_place = probs.argmax(-1, keepdims=True)
        mask_max = torch.zeros_like(probs).scatter_(-1, max_place, 1).bool()
        pmax = probs[mask_max]
        if rsn_flag:
            assert max_place.shape[-1] == 1
            return max_place.squeeze(-1)
        else:
            # 抑制最大概率：重新分配概率质量
            p_hat = pmax + (pmax-1)/(1/yita-1)
            k = 1/(1-yita)
            probs *= k          # 放大非最大概率动作的概率
            probs[mask_max] = p_hat  # 替换最大概率动作为修正值
            dist = Categorical(probs=probs)
            samp = dist.sample()
            assert samp.shape[-1] != 1
            return samp

def random_process_allow_big_yita(probs, rsn_flag):
    """
    改进的随机过程：支持更大的 yita 值

    相比 random_process，这里对 yita 进行了截断处理(clip)，
    确保 p_hat 不会变为负数，从而支持更大的 yita 值范围。

    参数:
        probs: 动作概率分布 [batch, n_actions]
        rsn_flag: 共振模式标志

    返回:
        samp: 采样得到的动作索引
    """
    yita = AlgorithmConfig.yita
    with torch.no_grad():
        max_place = probs.argmax(-1, keepdims=True)
        mask_max = torch.zeros_like(probs).scatter_(-1, max_place, 1).bool()
        pmax = probs[mask_max].reshape(max_place.shape) #probs[max_place].clone()
        if rsn_flag:
            assert max_place.shape[-1] == 1
            return max_place.squeeze(-1)
        else:
            # forbit max prob being chosen
            # pmax = probs.max(axis=-1) #probs[max_place].clone()
            yita_arr = torch.ones_like(pmax)*yita
            yita_arr_clip = torch.minimum(pmax, yita_arr)
            # p_hat = pmax + (pmax-1) / (1/yita_arr_clip-1) + 1e-10
            p_hat = (pmax-yita_arr_clip)/(1-yita_arr_clip)
            k = 1/(1-yita_arr_clip)
            probs *= k
            probs[mask_max] = p_hat.reshape(-1)

            # print(probs)
            dist = Categorical(probs=probs)
            samp = dist.sample()
            assert samp.shape[-1] != 1
            return samp #.squeeze(-1)



def random_process_with_clamp3(probs, yita, yita_min_prob, rsn_flag):
    """
    最终版随机过程：带概率截断的共振采样

    关键改进：
    1. 对修正概率 p_hat 进行下限截断(clamp)，防止概率过低
    2. 使用 yita_min_prob 确保最小探索概率
    3. 支持逐样本的 rsn_flag 控制（每个样本独立决定是否共振）

    参数:
        probs: 动作概率分布 [batch, n_actions]
        yita: 共振参数，控制对最大概率的抑制程度
        yita_min_prob: 修正概率的最小值截断
        rsn_flag: 逐样本的共振标志（布尔数组）

    返回:
        act: 最终选择的动作
              共振模式下返回 argmax（确定性），
              非共振模式下返回随机采样结果
    """

    with torch.no_grad():
        max_place = probs.argmax(-1, keepdims=True)
        mask_max = torch.zeros_like(probs).scatter_(dim=-1, index=max_place, value=1).bool()
        pmax = probs[mask_max].reshape(max_place.shape)
        # act max
        assert max_place.shape[-1] == 1
        act_max = max_place.squeeze(-1)
        # act samp
        yita_arr = torch.ones_like(pmax)*yita
        # p_hat = pmax + (pmax-1) / (1/yita_arr_clip-1) + 1e-10
        p_hat = (pmax-yita_arr)/((1-yita_arr)+EPS)
        p_hat = p_hat.clamp(min=yita_min_prob)
        k = (1-p_hat)/((1-pmax)+EPS)
        probs *= k
        probs[mask_max] = p_hat.reshape(-1)
        dist = Categorical(probs=probs)
        act_samp = dist.sample()
        # assert act_samp.shape[-1] != 1
        hit_e = _2tensor(rsn_flag)
        return torch.where(hit_e, act_max, act_samp)


class CCategorical():
    """
    自定义分类分布类：封装策略共振采样逻辑

    作为策略网络的采样接口，在标准 Categorical 分布基础上
    叠加了策略共振(policy resonance)机制，通过 yita 参数
    控制对最大概率动作的抑制程度。

    属性:
        planner: StagePlanner 实例，提供 yita 等共振参数
        rsn_flag: 共振标志，记录当前是否处于共振模式
    """
    def __init__(self, planner):
        self.planner = planner
        
        pass

    def sample(self, dist, eprsn):
        """
        从分布中采样动作，应用策略共振机制

        参数:
            dist: Categorical 分布对象
            eprsn: 每个样本的共振标志

        返回:
            采样/选择的动作索引
        """
        probs = dist.probs.clone()
        return random_process_with_clamp3(probs, self.planner.yita, self.planner.yita_min_prob, eprsn)

    def register_rsn(self, rsn_flag):
        """注册共振标志"""
        self.rsn_flag = rsn_flag

    def feed_logits(self, logits):
        """
        将 logits 转换为 Categorical 分布

        参数:
            logits: 网络输出的原始 logits

        返回:
            Categorical 分布对象
        """
        try:
            return Categorical(logits=logits)
        except:
            print('error')
