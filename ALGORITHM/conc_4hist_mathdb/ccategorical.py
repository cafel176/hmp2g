# ============================================================
# 模块: ccategorical.py
# 用途: 自定义分类分布采样器，支持 "FixDoR" (Fixed Distribution or Random)
#       策略，通过 yita 参数控制是否选择最大概率动作，
#       并支持智能体间的 KL 散度计算。
# ============================================================
from torch.distributions.categorical import Categorical
import torch
from .foundation import AlgorithmConfig
from UTIL.tensor_ops import repeat_at, _2tensor
from torch.distributions import kl_divergence
EPS = 1e-9
# yita = p_hit = 0.14

def random_process(probs, hit):
    """
    基础随机采样过程（小 yita 版本）。
    当 hit=True 时直接返回最大概率动作；否则通过 yita 重新校准概率后采样。
    
    参数:
        probs: 动作概率分布
        hit: 是否选择最大概率动作的布尔值/张量
    返回:
        采样得到的动作索引
    """
    yita = AlgorithmConfig.yita
    with torch.no_grad():
        max_place = probs.argmax(-1, keepdims=True)
        mask_max = torch.zeros_like(probs).scatter_(-1, max_place, 1).bool()
        pmax = probs[mask_max]
        if hit:
            assert max_place.shape[-1] == 1
            return max_place.squeeze(-1)
        else:
            # forbit max prob being chosen, pmax = probs.max(axis=-1)
            p_hat = pmax + (pmax-1)/(1/yita-1)
            k = 1/(1-yita)
            #!!! write
            probs *= k  
            #!!! write
            probs[mask_max] = p_hat 
            # print(probs)
            dist = Categorical(probs=probs)
            samp = dist.sample()
            assert samp.shape[-1] != 1
            return samp

def random_process_allow_big_yita(probs, hit):
    """
    允许大 yita 值的随机采样过程。
    对 yita 进行裁剪确保不超过实际最大概率，适用于高探索率场景。
    
    参数:
        probs: 动作概率分布
        hit: 是否选择最大概率动作的布尔值/张量
    返回:
        采样得到的动作索引
    """
    yita = AlgorithmConfig.yita
    with torch.no_grad():
        max_place = probs.argmax(-1, keepdims=True)
        mask_max = torch.zeros_like(probs).scatter_(-1, max_place, 1).bool()
        pmax = probs[mask_max].reshape(max_place.shape) #probs[max_place].clone()
        if hit:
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



def random_process_with_clamp3(probs, hit):
    """
    带概率裁剪的随机采样过程（v3 版本）。
    对重新校准后的概率进行 clamp 下限保护，确保数值稳定性。
    
    参数:
        probs: 动作概率分布
        hit: 是否选择最大概率动作的布尔值/张量
    返回:
        采样得到的动作索引（根据 hit 条件选择最大或随机）
    """
    yita = AlgorithmConfig.yita
    min_prob = AlgorithmConfig.yita_min_prob

    with torch.no_grad():
        max_place = probs.argmax(-1, keepdims=True)
        mask_max = torch.zeros_like(probs).scatter_(dim=-1, index=max_place, value=1).bool()
        pmax = probs[mask_max].reshape(max_place.shape) #probs[max_place].clone()

        # act max
        assert max_place.shape[-1] == 1
        act_max = max_place.squeeze(-1)

        # act samp
        yita_arr = torch.ones_like(pmax)*yita
        # p_hat = pmax + (pmax-1) / (1/yita_arr_clip-1) + 1e-10
        p_hat = (pmax-yita_arr)/((1-yita_arr)+EPS)
        p_hat = p_hat.clamp(min=min_prob)
        k = (1-p_hat)/((1-pmax)+EPS)
        probs *= k
        probs[mask_max] = p_hat.reshape(-1)
        dist = Categorical(probs=probs)
        act_samp = dist.sample()
        assert act_samp.shape[-1] != 1

        hit_e = repeat_at(_2tensor(hit), -1, act_max.shape[-1])

        return torch.where(hit_e, act_max, act_samp)


class CCategorical():
    """
    自定义分类分布采样器。
    支持 FixDoR 策略，通过 yita 参数控制探索-利用平衡。
    提供智能体间 KL 散度计算用于多样性惩罚。
    """
    def __init__(self):
        pass

    def sample(self, dist):
        """
        从分布中采样动作，使用 random_process_with_clamp3 进行带裁剪的采样。
        
        参数:
            dist: Categorical 分布对象
        返回:
            采样得到的动作索引
        """
        # p_hit = AlgorithmConfig.yita
        # print('AlgorithmConfig.yita', AlgorithmConfig.yita)
        probs = dist.probs.clone()
        # assert 1/probs.shape[-1] > yita, ('yita is too big, please set it less than', 1/probs.shape[-1])
        # hit = True if torch.rand(()) < p_hit else False
        return random_process_with_clamp3(probs, self.fix_max)
        # return random_process_allow_big_yita(probs, hit)

    def register_fixmax(self, fix_max):
        """
        注册 fix_max 标志，控制是否固定选择最大概率动作。
        
        参数:
            fix_max: 布尔值，True 表示强制选择最大概率动作
        """
        self.fix_max = fix_max




    def sample_small_yita(self, dist):
        """
        小 yita 情况下的采样（旧版本兼容）。
        
        参数:
            dist: Categorical 分布对象
        返回:
            采样得到的动作索引
        """
        p_hit = AlgorithmConfig.yita
        probs = dist.probs.clone()
        assert 1/probs.shape[-1] > yita, ('yita is too big, please set it less than', 1/probs.shape[-1])
        hit = True if torch.rand(()) < p_hit else False
        return random_process(probs, hit)

    def feed_logits(self, logits):
        """
        将 logits 转换为 Categorical 分布。
        
        参数:
            logits: 原始 logits 值
        返回:
            Categorical 分布对象
        """
        try:
            return Categorical(logits=logits)
        except:
            print('error')

    def get_inter_agent_kl_divergence(self, act_dist, logits_agent_cluster):
        """
        计算智能体间的 KL 散度矩阵，用于衡量策略多样性。
        
        参数:
            act_dist: 当前动作分布（未使用，保留接口兼容性）
            logits_agent_cluster: 所有智能体的 logits，形状为 (..., n_agent, n_action)
        返回:
            divergence: 智能体间 KL 散度矩阵，形状为 (..., n_agent, n_agent)
        """
        # probs = act_dist.probs
        n_agent = logits_agent_cluster.shape[-2]
        # probs_rep = repeat_at(tensor=probs, insert_dim=-2, n_times=n_agent)
        # # probs_rep.S # (?, n_agent, n_agent, n_action)
        # probs_rep_transpose = probs_rep.swapaxes(-2,-3)
        # mat = (probs_rep*probs_rep.log()-probs_rep*probs_rep_transpose.log()).sum(-1)
        
        logits_agent_cluster_expanded = repeat_at(tensor=logits_agent_cluster, insert_dim=-2, n_times=n_agent)
        logits_agent_cluster_expanded_transpose = logits_agent_cluster_expanded.swapaxes(-2,-3)
        cat1 = Categorical(logits=logits_agent_cluster_expanded)
        cat2 = Categorical(logits=logits_agent_cluster_expanded_transpose)
        divergence = kl_divergence(cat1, cat2)
        # assert not torch.isnan(mat).any()
        assert not torch.isnan(divergence).any()

        # return mat
        return divergence