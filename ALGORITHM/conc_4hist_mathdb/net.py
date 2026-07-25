# ============================================================
# 模块: net.py
# 用途: 定义策略网络结构，包括观测编码器、集中注意力模块
#       (Concentration)、SimpleAttention 和 Extraction_Module，
#       以及整体 Net 网络（支持 DualConc、DivTree、FixDoR 等特性）。
# ============================================================
import math
import torch,time,random
import torch.nn as nn
import torch.nn.functional as F
from .ccategorical import CCategorical
from torch.distributions.categorical import Categorical
from torch.distributions.multivariate_normal import MultivariateNormal
from torch.nn.modules.linear import Linear
from ALGORITHM.common.attention import MultiHeadAttention
from ALGORITHM.common.norm import DynamicNorm
from ALGORITHM.common.mlp import LinearFinal, SimpleMLP, ResLinear
from UTIL.colorful import print亮紫
from UTIL.tensor_ops import my_view, Args2tensor_Return2numpy, Args2tensor, __hash__, __hashn__, pad_at_dim
from UTIL.tensor_ops import repeat_at, one_hot_with_nan, gather_righthand, pt_inf, n_item
from torch.distributions import kl_divergence


def weights_init(m):
    """
    网络权重初始化函数。
    根据模块类型选择对应的初始化策略：
    - Linear: 正交初始化
    - LinearFinal: 小增益正交初始化（最后输出层）
    - 其他模块类型跳过或使用默认初始化
    """
    def init_Linear(m, final_layer=False):
        nn.init.orthogonal_(m.weight.data)
        if final_layer:nn.init.orthogonal_(m.weight.data, gain=0.01)
        if m.bias is not None: nn.init.uniform_(m.bias.data, a=-0.02, b=0.02)

    initial_fn_dict = {
        'Net': None, 'DataParallel':None, 'BatchNorm1d':None, 'Concentration':None,
        'Pnet':None,'Sequential':None,'DataParallel':None,'Tanh':None,
        'ModuleList':None,'ModuleDict':None,'MultiHeadAttention':None,
        'SimpleMLP':None,'Extraction_Module':None,'SelfAttention_Module':None,
        'ReLU':None,'Softmax':None,'DynamicNorm':None,'EXTRACT':None,
        'LinearFinal':lambda m:init_Linear(m, final_layer=True),
        'Linear':init_Linear, 'ResLinear':None, 'LeakyReLU':None,'SimpleAttention':None,
        'DivTree':None,
    }

    classname = m.__class__.__name__
    assert classname in initial_fn_dict.keys(), ('how to handle the initialization of this class? ', classname)
    init_fn = initial_fn_dict[classname]
    if init_fn is None: return
    init_fn(m)

class Concentration(nn.Module):
    """
    集中注意力模块 (Concentration)。
    通过注意力机制从实体集合中选择与当前智能体最相关的 k 个实体，
    并生成激励分支和传递分支的输出。
    
    关键属性:
        n_focus_on: 关注的实体数量
        skip_connect: 是否使用跳跃连接
        CT_W_query/key/val: 注意力计算的 Q/K/V 投影矩阵
        AT_forward_mlp: 传递分支的 MLP
        CT_motivate_mlp: 激励分支的 MLP
    """
    def __init__(self, n_focus_on, h_dim, skip_connect=False, skip_connect_dim=0, adopt_selfattn=False):
        super().__init__()
        self.n_focus_on = n_focus_on
        self.skip_connect = skip_connect
        self.skip_dim = h_dim+skip_connect_dim
        self.CT_W_query = nn.Parameter(torch.Tensor(h_dim, h_dim))
        self.CT_W_key = nn.Parameter(torch.Tensor(h_dim, h_dim))
        self.CT_W_val = nn.Parameter(torch.Tensor(h_dim, h_dim))
        self.CT_motivate_mlp = nn.Sequential(nn.Linear(h_dim * 2, h_dim), nn.ReLU(inplace=True))
        self.AT_forward_mlp = nn.Sequential(nn.Linear((n_focus_on+1)*self.skip_dim, h_dim), nn.ReLU(inplace=True))
        self.adopt_selfattn = adopt_selfattn
        if self.adopt_selfattn:
            self.AT_Attention = Extraction_Module(hidden_dim=self.skip_dim, activate_output=True)
        self.init_parameters()

    def init_parameters(self):
        """使用均匀分布初始化所有参数。"""
        for param in self.parameters():
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, vs, ve, ve_dead, skip_connect_ze=None, skip_connect_zs=None):
        """
        前向传播：计算注意力分数、提取关键实体、生成激励和传递输出。
        
        参数:
            vs: 智能体自身的编码 (..., n_agent, h_dim)
            ve: 所有实体的编码 (..., n_entity, h_dim)
            ve_dead: 实体是否无效的掩码
            skip_connect_ze: 跳跃连接的原始观测实体
            skip_connect_zs: 跳跃连接的原始观测自身
        返回:
            v_C_final: 传递分支的输出（关注实体的融合特征）
            v_M_final: 激励分支的输出（价值评估用）
        """
        mask = ve_dead
        Q = torch.matmul(vs, self.CT_W_query) 
        K = torch.matmul(ve, self.CT_W_key) 

        norm_factor = 1 / math.sqrt(Q.shape[-1])
        compat = norm_factor * torch.matmul(Q, K.transpose(2, 3)) 
        assert compat.shape[-2] == 1
        compat = compat.squeeze(-2)
        compat[mask.bool()] = -math.inf
        score = F.softmax(compat, dim=-1)
        # nodes with no neighbours were softmax into nan, fix them to 0
        score = torch.nan_to_num(score, 0)
        # ----------- motivational brach -------------
        Va = torch.matmul(score.unsqueeze(-2), torch.matmul(ve, self.CT_W_val)) 
        v_M = torch.cat((vs, Va), -1).squeeze(-2) 
        v_M_final = self.CT_motivate_mlp(v_M)
        # -----------   forward branch   -------------
        score_sort_index = torch.argsort(score, dim=-1, descending=True)
        score_sort_drop_index = score_sort_index[..., :self.n_focus_on]
        if self.skip_connect:
            ve = torch.cat((ve, skip_connect_ze), -1)
            vs = torch.cat((vs, skip_connect_zs), -1)
        ve_C = gather_righthand(src=ve,  index=score_sort_drop_index, check=False)
        need_padding = (score_sort_drop_index.shape[-1] != self.n_focus_on)
        if need_padding:
            print('the n_focus param is large than input, advise: pad observation instead of pad here')
            ve_C = pad_at_dim(ve_C, dim=-2, n=self.n_focus_on)
        v_C_stack = torch.cat((vs, ve_C), dim=-2)
        if self.adopt_selfattn:
            v_C_stack = self.AT_Attention(v_C_stack, mask=None)

        v_C_flat = my_view(v_C_stack, [0, 0, -1]); assert v_C_stack.dim()==4
        v_C_final = self.AT_forward_mlp(v_C_flat)
        return v_C_final, v_M_final


class SimpleAttention(nn.Module):
    """
    简化的注意力机制模块。
    使用可学习的 Q/K/V 投影矩阵进行注意力计算。
    """
    def __init__(self, h_dim):
        super().__init__()
        self.W_query = nn.Parameter(torch.Tensor(h_dim, h_dim))
        self.W_key = nn.Parameter(torch.Tensor(h_dim, h_dim))
        self.W_val = nn.Parameter(torch.Tensor(h_dim, h_dim))
        self.init_parameters()

    def init_parameters(self):
        for param in self.parameters():
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, k, q, v, mask=None):
        """
        前向传播：计算缩放点积注意力。
        
        参数:
            k: 键 (key)
            q: 查询 (query)
            v: 值 (value)
            mask: 可选掩码，屏蔽无效位置
        返回:
            注意力加权后的值
        """
        Q = torch.matmul(q, self.W_query) 
        K = torch.matmul(k, self.W_key) 
        V = torch.matmul(v, self.W_val)

        norm_factor = 1 / math.sqrt(Q.shape[-1])
        compat = norm_factor * torch.matmul(Q, K.transpose(2, 3)) 
        if mask is not None: compat[mask.bool()] = -math.inf
        score = torch.nan_to_num(F.softmax(compat, dim=-1), 0)
        # ----------- motivational brach -------------
        return torch.matmul(score, V) 


class Extraction_Module(nn.Module): # merge by MLP version
    """
    特征提取模块：通过自注意力 + MLP 融合智能体间信息。
    可选是否在 MLP 输出后使用 ReLU 激活。
    """
    def __init__(self, hidden_dim=128, activate_output=False):
        super().__init__()
        h_dim = hidden_dim
        from .foundation import AlgorithmConfig
        if AlgorithmConfig.use_my_attn:
            self.attn = SimpleAttention(h_dim=h_dim)
            print('use my attn')

        if activate_output:
            self.MLP = nn.Sequential(nn.Linear(h_dim * 2, h_dim), nn.ReLU(inplace=True))
            print("activate_output")
        else:
            self.MLP = nn.Sequential(nn.Linear(h_dim * 2, h_dim))
            print("no activate_output")

    def forward(self, agent_enc, mask=None):
        """
        前向传播：自注意力计算后拼接原始编码，通过 MLP 融合。
        
        参数:
            agent_enc: 智能体编码，形状为 (..., n_agent, h_dim)
            mask: 可选掩码
        返回:
            融合后的智能体编码
        """
        attn_out = self.attn(q=agent_enc, k=agent_enc, v=agent_enc, mask=mask)
        concated_attn_result = torch.cat(tensors=(agent_enc, attn_out), dim=-1)
        return self.MLP(concated_attn_result)



class Net(nn.Module):
    """
    主策略网络。
    支持特性:
    - DualConc: 双通道集中注意力（当前和历史实体分开处理）
    - DivTree: 划分树策略分化
    - FixDoR: 固定分布或随机采样
    - Skip-connect: 跳跃连接
    
    关键属性:
        AT_obs_encoder: 观测编码器
        MIX_conc_core_f/h: 当前/历史实体的集中注意力模块
        AT_get_logit_db: 动作 logits 生成网络
        CT_get_value: 价值估计网络
        CT_get_threat: 威胁估计网络
    """
    def __init__(self, 
                rawob_dim, 
                n_action):
        super().__init__()

        from .foundation import AlgorithmConfig

        self.use_normalization = AlgorithmConfig.use_normalization
        self.n_focus_on = AlgorithmConfig.n_focus_on
        self.actor_attn_mod = AlgorithmConfig.actor_attn_mod
        self.dual_conc = AlgorithmConfig.dual_conc
        self.n_entity_placeholder = AlgorithmConfig.n_entity_placeholder
        h_dim = AlgorithmConfig.net_hdim

        self.skip_connect = True
        self.n_action = n_action
        self.alternative_critic = AlgorithmConfig.alternative_critic
        self.FixDoR  = AlgorithmConfig.FixDoR
        self.UseDivTree = AlgorithmConfig.UseDivTree
        # observation normalization
        if self.use_normalization:
            self._batch_norm = DynamicNorm(rawob_dim, only_for_last_dim=True, exclude_one_hot=True, exclude_nan=True)

        self.AT_obs_encoder = nn.Sequential(nn.Linear(rawob_dim, h_dim), nn.ReLU(inplace=True), nn.Linear(h_dim, h_dim))

        if self.dual_conc:
            self.MIX_conc_core_f = Concentration(
                            n_focus_on=self.n_focus_on-1, h_dim=h_dim, 
                            skip_connect=self.skip_connect, 
                            skip_connect_dim=rawob_dim, 
                            adopt_selfattn=self.actor_attn_mod)
            self.MIX_conc_core_h = Concentration(
                            n_focus_on=self.n_focus_on, h_dim=h_dim, 
                            skip_connect=self.skip_connect, 
                            skip_connect_dim=rawob_dim, 
                            adopt_selfattn=self.actor_attn_mod)
        else:
            self.MIX_conc_core = Concentration(
                            n_focus_on=self.n_focus_on, h_dim=h_dim, 
                            skip_connect=self.skip_connect, 
                            skip_connect_dim=rawob_dim, 
                            adopt_selfattn=self.actor_attn_mod)

        tmp_dim = h_dim if not self.dual_conc else h_dim*2
        self.CT_get_value = nn.Sequential(Linear(tmp_dim, h_dim), nn.ReLU(inplace=True),Linear(h_dim, 1))
        self.CT_get_threat = nn.Sequential(Linear(tmp_dim, h_dim), nn.ReLU(inplace=True),Linear(h_dim, 1))

        if self.alternative_critic:
            self.CT_get_value_alternative_critic = nn.Sequential(Linear(tmp_dim, h_dim), nn.ReLU(inplace=True),Linear(h_dim, 1))


        if self.UseDivTree:
            self.AT_get_logit_db = nn.Sequential(
                nn.Linear(tmp_dim, h_dim), nn.ReLU(inplace=True),
                nn.Linear(h_dim, h_dim//2), nn.ReLU(inplace=True),
                nn.Linear(h_dim//2, self.n_action))
            from .div_tree import DivTree
            self.AT_div_tree = DivTree(input_dim=self.n_action, h_dim=self.n_action, n_action=self.n_action)
        else:
            self.AT_get_logit_db = nn.Sequential(
                nn.Linear(tmp_dim, h_dim), nn.ReLU(inplace=True),
                nn.Linear(h_dim, h_dim//2), nn.ReLU(inplace=True),
                LinearFinal(h_dim//2, self.n_action))

        if self.FixDoR:
            self.ccategorical = CCategorical()

        self.is_recurrent = False
        self.apply(weights_init)
        return

    # 两种支持 avail_act 的方法，哪种更好？
    def logit2act_old(self, logits_agent_cluster, eval_mode, test_mode, eval_actions=None, avail_act=None):
        """
        旧版 logits 转动作函数。
        将 logits 转换为动作采样，支持可用动作掩码和评估/测试模式。
        
        参数:
            logits_agent_cluster: 动作 logits (..., n_agent, n_action)
            eval_mode: 是否为评估模式
            test_mode: 是否为测试模式
            eval_actions: 评估模式下的预定义动作
            avail_act: 可用动作掩码
        返回:
            act: 选择的动作
            actLogProbs: 动作对数概率
            distEntropy: 分布熵（评估模式）
            probs: 动作概率
        """
        if avail_act is not None: logits_agent_cluster = torch.where(avail_act>0, logits_agent_cluster, -pt_inf())
        act_dist = Categorical(logits = logits_agent_cluster)
        if not test_mode:  act = act_dist.sample() if not eval_mode else eval_actions
        else:              act = torch.argmax(act_dist.probs, axis=2)
        actLogProbs = self._get_act_log_probs(act_dist, act) # the policy gradient loss will feedback from here
        # sum up the log prob of all agents
        distEntropy = act_dist.entropy().mean(-1) if eval_mode else None
        return act, actLogProbs, distEntropy, act_dist.probs


    @Args2tensor_Return2numpy
    def act(self, *args, **kargs):
        """
        对外暴露的动作生成接口。
        自动将 numpy 输入转为 tensor，并将结果转回 numpy。
        根据 dual_conc 标志选择 _act 或 _act_singlec。
        """
        act = self._act if self.dual_conc else self._act_singlec
        return act(*args, **kargs)

    @Args2tensor
    def evaluate_actions(self, *args, **kargs):
        """
        评估动作（训练时使用）。
        自动将 numpy 输入转为 tensor，并传入 eval_mode=True。
        根据 dual_conc 标志选择 _act 或 _act_singlec。
        """
        act = self._act if self.dual_conc else self._act_singlec
        return act(*args, **kargs, eval_mode=True)

    def div_entity(self, mat, type=[(0,),# self
                                    (1, 2, 3, 4),     # current
                                    (5, 6, 7, 8, 9),],    # history
                                    n=10):
        """
        将实体张量按类型分组划分。
        用于 DualConc 模型区分自身、当前实体和历史实体。
        
        参数:
            mat: 实体张量
            type: 分组索引列表
            n: 实体占位符总数
        返回:
            按类型划分的实体元组
        """
        assert n == self.n_entity_placeholder
        if mat.shape[-2]==n:
            tmp = (mat[..., t, :] for t in type)
            assert mat.shape[-1]!=n
        elif mat.shape[-1]==n:
            tmp = (mat[..., t] for t in type)
            assert mat.shape[-2]!=n
        return tmp

    def _act(self, obs, test_mode, eval_mode=False, eval_actions=None, avail_act=None):
        """
        核心前向传播函数（DualConc 版本）。
        处理流程:
        1. 观测归一化
        2. 实体分组（自身、当前、历史）
        3. 集中注意力计算
        4. 动作 logits 生成（可选 DivTree）
        5. 价值和威胁估计
        6. 动作采样
        
        参数:
            obs: 原始观测
            test_mode: 测试模式标志
            eval_mode: 评估模式标志
            eval_actions: 评估模式下的预定义动作
            avail_act: 可用动作掩码
        返回:
            根据 eval_mode 返回不同组合的动作/价值/概率等
        """
        eval_act = eval_actions if eval_mode else None
        others = {}
        if self.use_normalization:
            obs = self._batch_norm(obs)
        mask_dead = torch.isnan(obs).any(-1)    # find dead agents
        obs = torch.nan_to_num_(obs, 0)         # replace dead agents' obs, from NaN to 0
        v = self.AT_obs_encoder(obs)

        zs, ze_f, ze_h          = self.div_entity(obs,       n=self.n_entity_placeholder)
        vs, ve_f, ve_h          = self.div_entity(v,         n=self.n_entity_placeholder)
        _, ve_f_dead, ve_h_dead = self.div_entity(mask_dead, n=self.n_entity_placeholder)

        # concentration module
        vh_C, vh_M = self.MIX_conc_core_h(vs=vs, ve=ve_h, ve_dead=ve_h_dead, skip_connect_ze=ze_h, skip_connect_zs=zs)
        vf_C, vf_M = self.MIX_conc_core_f(vs=vs, ve=ve_f, ve_dead=ve_f_dead, skip_connect_ze=ze_f, skip_connect_zs=zs)

        # fuse forward path
        v_C_fuse = torch.cat((vf_C, vh_C), dim=-1)  # (vs + vs + check_n + check_n)
        if self.UseDivTree:
            pre_logits = self.AT_get_logit_db(v_C_fuse)
            logits, confact_info = self.AT_div_tree(pre_logits, req_confact_info=False)   # ($thread, $agent, $coredim)
        else:
            logits = self.AT_get_logit_db(v_C_fuse) # diverge here

        # motivation encoding fusion
        v_M_fuse = torch.cat((vf_M, vh_M), dim=-1)
        # motivation objectives
        value = self.CT_get_value(v_M_fuse)
        if eval_mode: threat = self.CT_get_threat(v_M_fuse)

        assert not self.alternative_critic

        logit2act = self.logit2act if self.FixDoR else self.logit2act_old
        act, actLogProbs, distEntropy, probs = logit2act(logits, eval_mode=eval_mode, 
                                                            test_mode=test_mode, eval_actions=eval_act, avail_act=avail_act)

        def re_scale(t):
            SAFE_LIMIT = 11
            r = 1. /2. * SAFE_LIMIT
            return (torch.tanh_(t/r) + 1.) * r

        if eval_mode: others['threat'] = re_scale(threat)


        if not eval_mode: return act, value, actLogProbs
        else:             return value, actLogProbs, distEntropy, probs, others





    def logit2act(self, logits_agent_cluster, eval_mode, test_mode, eval_actions=None, avail_act=None):
        """
        FixDoR 版本的 logits 转动作函数。
        使用 CCategorical 进行采样，支持 FixDoR 策略。
        
        参数:
            logits_agent_cluster: 动作 logits (..., n_agent, n_action)
            eval_mode: 是否为评估模式
            test_mode: 是否为测试模式
            eval_actions: 评估模式下的预定义动作
            avail_act: 可用动作掩码
        返回:
            act: 选择的动作
            actLogProbs: 动作对数概率
            distEntropy: 分布熵（评估模式）
            probs: 动作概率
        """
        if avail_act is not None: logits_agent_cluster = torch.where(avail_act>0, logits_agent_cluster, -pt_inf())

        act_dist = self.ccategorical.feed_logits(logits_agent_cluster)

        if not test_mode:  
            act = self.ccategorical.sample(act_dist) if not eval_mode else eval_actions
        else:              
            act = torch.argmax(act_dist.probs, axis=2)

        actLogProbs = self._get_act_log_probs(act_dist, act) # the policy gradient loss will feedback from here
        # sum up the log prob of all agents
        distEntropy = act_dist.entropy().mean(-1) if eval_mode else None
        
        return act, actLogProbs, distEntropy, act_dist.probs








    @staticmethod
    def _get_act_log_probs(distribution, action):
        """
        计算动作在给定分布下的对数概率。
        
        参数:
            distribution: 概率分布
            action: 动作索引
        返回:
            动作的对数概率
        """
        return distribution.log_prob(action.squeeze(-1)).unsqueeze(-1)