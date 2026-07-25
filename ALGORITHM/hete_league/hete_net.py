"""
hete_net.py - 异构策略网络核心模块

实现了异构智能体的策略网络架构，核心概念：
1. 多 placeholder 子网：为每种智能体类型维护多个策略副本
2. Checkpoint 管理：记录历史策略快照，基于胜率进行选择
3. 分布式计算：将不同智能体分配到不同子网进行并行推理

关键类：
- HeteNet: 异构策略网络主类，管理多个子网和 checkpoint
- no_context: 空上下文管理器（用于条件性 no_grad）
"""

import torch, math, copy
import numpy as np
import torch.nn as nn
from config import GlobalConfig as cfg
from torch.distributions.categorical import Categorical
from UTIL.colorful import print亮绿
from UTIL.tensor_ops import Args2tensor_Return2numpy, Args2tensor, __hashn__, cat_last_dim, __hash__, repeat_at, scatter_righthand, gather_righthand, _2cpu2numpy, my_view
from .foundation import AlgorithmConfig
from ALGORITHM.common.pca import pca
from ALGORITHM.common.net_manifest import weights_init
from .net import Net, NetCentralCritic

    
class no_context():
    """
    空上下文管理器

    用于条件性禁用 torch.no_grad()：
    当子网为静态(fn.static)时使用 no_grad，
    否则使用空上下文(保留梯度)。
    """
    def __enter__(self):
        return None
    def __exit__(self, exc_type, exc_value, traceback):
        return False


def _count_list_type(x):
    """
    统计列表中不同元素的数量（类型计数）

    参数:
        x: 列表

    返回:
        不同类型元素的数量
    """
    type_cnt = {}
    for xx in x:
        if xx not in type_cnt: type_cnt[xx] = 0
        type_cnt[xx] += 1
    return len(type_cnt)


def _create_tensor_ph_or_fill_(ref, pt, offset, *args):
    """
    创建或填充张量占位（分布式计算辅助函数）

    如果占位为空则创建新张量，否则将 ref 填入对应位置。

    参数:
        ref: 参考张量
        pt: 可变占位列表
        offset: 占位索引
        *args: (n_threads, n_agents, mask)
    """
    n_threads, n_agents, mask = args
    if pt[offset] is None: 
        pt[offset] = torch.zeros(size=(n_threads*n_agents, *ref.shape[2:]), device=ref.device, dtype=ref.dtype)
    pt[offset][mask] = ref.squeeze(0)
    
def _tensor_expand_thread_dim_v2_(ref, pt, offset, *args):
    """
    恢复被折叠的线程维度

    将合并后的 (n_threads*n_agents, ...) 张量恢复为
    (n_threads, n_agents, ...) 形状。

    参数:
        ref: 参考（未使用）
        pt: 可变占位列表
        offset: 占位索引
        *args: (n_threads, n_agents)
    """



def dfs_create_and_fn(ref, pt, offset, fn, *args):
    """
    深度优先搜索创建并执行函数（分布式计算核心）

    递归遍历嵌套数据结构（元组/列表/字典/张量），
    在叶子节点（张量）执行指定的 fn 函数。
    用于将分布式计算的结果收集回统一占位。

    参数:
        ref: 参考数据结构
        pt: 可变占位列表（结果存储）
        offset: 当前占位索引
        fn: 叶子节点执行函数
        *args: 传递给 fn 的额外参数
    """
    '''
        ref: target to sync
        pt: mutable list
        offset: mutable list index
        fn: function to be executed at leaf nodes
        args: anything needed
    '''
    if ref is None: # there is nothing to sync, instead, do something at leaf node only
        ref = pt[offset]

    if ref == 'vph':
        pt[offset] = 'vph'
        return
    elif isinstance(ref, tuple) or isinstance(ref, list):
        if pt[offset] is None: pt[offset] = [None for item in ref]
        for i, item in enumerate(ref):
            dfs_create_and_fn(item, pt[offset], i, fn, *args)
    elif isinstance(ref, dict):
        if pt[offset] is None: pt[offset] = {key:None for key in ref}
        for key in ref:
            dfs_create_and_fn(ref[key], pt[offset], key, fn, *args)
    elif isinstance(ref, torch.Tensor):
        fn(ref, pt, offset, *args)
    else:
        assert False


def _deal_single_in(x, mask_flatten):
    """
    处理单个输入：根据掩码选择有效条目

    将 (n_threads, n_agents, ...) 的输入压缩为
    (1, n_active, ...)，只保留掩码为 True 的条目。

    参数:
        x: 输入张量
        mask_flatten: 展平后的掩码

    返回:
        筛选后的输入张量
    """
    if isinstance(x, torch.Tensor):
        # collapse first two dims
        return x.view(-1, *x.shape[2:])[mask_flatten].unsqueeze(0)
    else:
        return x

# todo: https://pytorch.org/tutorials/advanced/torch-script-parallelism.html?highlight=parallel
def distribute_compute(fn_arr, mask_arr, **kwargs):
    """
    分布式计算核心：将不同智能体分配到不同子网并行推理

    实现逻辑：
    1. 根据掩码将每个子网对应的智能体筛选出来
    2. 对每个子网执行前向传播（_act）
    3. 收集结果并按原始位置填充回统一输出张量
    4. 恢复线程和智能体维度

    参数:
        fn_arr: 子网函数列表（每个子网对应一种 hete_type 选择）
        mask_arr: 掩码列表，标识每个子网处理哪些智能体
        **kwargs: 输入参数（obs, avail_act 等）

    返回:
        tuple: 包含 action, value, log_prob 等的元组
    """

def popgetter(*items):
    """
    从字典中弹出多个键（类似 itemgetter 但会删除键）

    参数:
        *items: 要弹出并获取的键列表

    返回:
        g: 弹出函数，输入字典，输出对应值的元组
    """
    def g(obj): return tuple(obj.pop(item) if item in obj else None for item in items)
    return g


class HeteNet(nn.Module):
    """
    异构策略网络主类

    管理多个子网和 checkpoint，核心功能：
    1. 为每种异构智能体类型维护 n_gp 个策略子网
    2. 子网分为 frontend（可训练）和 static（历史快照）
    3. Checkpoint 管理：记录历史策略，基于胜率选择最佳策略
    4. 分布式计算：将不同智能体分配到不同子网并行推理

    子网索引编码：index = group * n_types + type
    其中 group=0 为 frontend（可训练），group>=1 为 static（历史快照）

    属性:
        _nets_flat_placeholder_: 所有子网的扁平列表
        _critic_central: 中央评论家网络
        frontend_nets: group=0 的可训练子网
        static_nets: group>=1 的历史快照子网
        ckpg_info: checkpoint 信息列表
        ph_to_feature: 子网特征向量
    """
    def __init__(self, rawob_dim, n_action, hete_type, **kwargs):
        super().__init__()
        self.rawob_dim = rawob_dim
        self.n_action = n_action
        self.hete_type = hete_type
        self.n_hete_types = _count_list_type(self.hete_type)
        self.hete_n_net_placeholder = AlgorithmConfig.hete_n_net_placeholder
        self.use_normalization = AlgorithmConfig.use_normalization

        self.n_tp = self.n_hete_types
        self.n_gp = self.hete_n_net_placeholder
        get_placeholder = lambda type, group: group*self.n_tp + type
        self.get_type_group = lambda ph: (ph%self.n_hete_types, ph//self.n_hete_types)

        addon_dim = 12 
        self._nets_flat_placeholder_ = torch.nn.ModuleList(modules=[
            Net(rawob_dim+addon_dim, n_action, **kwargs) for _ in range(
                self.n_tp * self.n_gp
            )  
        ])
        self._critic_central = NetCentralCritic(rawob_dim+addon_dim, n_action, **kwargs)
        self.nets = [[self._nets_flat_placeholder_[get_placeholder(type=tp, group=gp)] for tp in range(self.n_tp)] for gp in range(self.n_gp)]
        self.frontend_nets = self.nets[0]
        self.static_nets = self.nets[1:]
        for gp, n_arr in enumerate(self.nets): 
            for tp, n in enumerate(n_arr):
                index = get_placeholder(tp, gp)
                n.forbidden = False
                n.gp = gp
                n.tp = tp
                n.feature = np.zeros(4)
                if gp!=0: 
                    n.forbidden = True
                    self.lock_net(index)
                else:
                    self.unlock_net(index)
                n.hete_tag = 'group:%d,type:%d'%(gp, tp)

        self.ckpg_info = []
        self.map_ckpg_phg = {}
        self.ckpg_input_cnt = 0
        self.hete_feature_dim = 10
        self.ph_to_feature = torch.tensor(np.array([n.feature for n in self._nets_flat_placeholder_]), dtype=torch.float, device=cfg.device)
        
    def lock_net(self, i, forbidden=False):
        """锁定子网：设为静态模式，不参与训练，可选禁止使用"""
        n = self._nets_flat_placeholder_[i]
        n.static = True
        n.eval()
        if forbidden:
            n.forbidden = True

    def unlock_net(self, i):
        """解锁子网：设为可训练模式"""
        n = self._nets_flat_placeholder_[i]
        n.static = False
        n.forbidden = False
        n.train()

    # def re_calculate_nets_feature(self):
    #     drop_out_interval = 50
    #     down_dim = 10

    #     pca_data = []
    #     for d in self.ckpg_info: 
    #         for dd in d['model']:
    #             pca_data.append(torch.cat([v.flatten()[::drop_out_interval] for v in dd.values()]))
                
    #     pca_data = _2cpu2numpy(torch.stack(pca_data)) 
    #     downd_data = pca(pca_data, down_dim)
        
    #     downd_data = downd_data.reshape(len(self.ckpg_info), self.n_tp, down_dim)
        
    #     for i, d in enumerate(self.ckpg_info): 
    #         self.ckpg_info[i]['feature'] = [v for v in downd_data[i]]
        

    def register_ckp(self, win_rate, cpk_path, mean_reward):
        """
        注册新的 checkpoint

        当收到新的胜率指标时：
        1. 如果胜率没有超过历史最佳，则忽略
        2. 否则记录当前 frontend 网络的参数快照
        3. 按胜率排序并裁剪多余 checkpoint
        4. 将最佳 checkpoint 参数加载到 static_nets 中

        参数:
            win_rate: 当前胜率
            cpk_path: 模型文件路径
            mean_reward: 平均奖励
        """
        self.ckpg_input_cnt += 1
        prev_win_rate = [self.ckpg_info[i]['win_rate'] for i in range(len(self.ckpg_info))]
        if len(prev_win_rate)>0 and win_rate <= max(prev_win_rate): 
            return  # give up
        
        # net_feature = np.concatenate(([win_rate], np.zeros(10)))
        
        self.ckpg_info.append({
            'win_rate': win_rate, 
            'mean_reward': mean_reward,
            'ckpg_cnt': self.ckpg_input_cnt,
            'cpk_path': cpk_path,
            'model': copy.deepcopy([p.state_dict() for p in self.frontend_nets]),
            'feature': [
                np.array([0,  win_rate,  mean_reward,  self.ckpg_input_cnt/100]),
                np.array([1,  win_rate,  mean_reward,  self.ckpg_input_cnt/100]),
                np.array([2,  win_rate,  mean_reward,  self.ckpg_input_cnt/100]),
            ],
            })
        
        self.ckpg_info.sort(key=lambda x:x['win_rate'])
        self.trim_ckp()
        
        print('ckp register change!')
        print([self.ckpg_info[i]['win_rate'] for i in range(len(self.ckpg_info))])
        print([self.ckpg_info[i]['ckpg_cnt'] for i in range(len(self.ckpg_info))])
        
        # load parameters
        for i, static_nets in enumerate(self.static_nets):
            if i >= len(self.ckpg_info): continue
            for k, net in enumerate(static_nets):
                net.load_state_dict(self.ckpg_info[i]['model'][k], strict=True)
                assert static_nets[k].static
                static_nets[k].forbidden = False
                static_nets[k].feature = self.ckpg_info[i]['feature'][k]
                
        self.ph_to_feature = torch.tensor(np.array([n.feature for n in self._nets_flat_placeholder_]), dtype=torch.float, device=cfg.device)
        print('parameters reloaded')


    def trim_ckp(self):
        """
        裁剪 checkpoint 数量，保持不超过 max_static_gp

        当 checkpoint 超过容量时，找到胜率最接近的两个 checkpoint，
        删除其中较新的那个（保留多样性）。

        策略：比较相邻 checkpoint 的胜率差，删除差距最小的一对中较新的。
        """
        RemoveNew = True
        max_static_gp = self.n_gp - 1
        if len(self.ckpg_info) <= max_static_gp:
            return
        else:
            assert len(self.ckpg_info) == max_static_gp+1
            # find two ckp with nearest 
            winrate_list = np.array([self.ckpg_info[i]['win_rate'] for i in range(len(self.ckpg_info))])
            winrate_list = np.abs(winrate_list[1:] - winrate_list[:-1])
            index = np.argmin(winrate_list)
            old_index = index
            new_index = index + 1
            if self.ckpg_info[new_index]['ckpg_cnt'] < self.ckpg_info[old_index]['ckpg_cnt']:
                new_index, old_index = old_index, new_index
            
            if RemoveNew:
                self.ckpg_info.pop(new_index)
            else:
                self.ckpg_info.pop(old_index)
            assert len(self.ckpg_info) == max_static_gp
                
        pass


    def random_select(self, rand_ops=None):
        """
        随机选择策略子网（基于胜率分布）

        选择策略：
        1. 以 hete_same_prob 概率返回 frontend (group=0)
        2. 否则随机生成一个目标胜率，选择最近的 checkpoint
        3. 返回对应的 group 索引

        参数:
            rand_ops: 预生成的随机数列表（用于提高效率）

        返回:
            group 索引（0 表示 frontend，>=1 表示静态 checkpoint）
        """
        
        
        # when random win rate is high, direct to frontend nets
        if np.random.rand() < AlgorithmConfig.hete_same_prob:
            # print亮绿('frontend return', 0)
            return 0
        
        # randomly select ckp
        if rand_ops is not None:
            # improve efficiency by limiting the number of active net
            rand_winrate = np.random.choice(rand_ops)
        else:
            rand_winrate = np.random.rand()
            
        # find nearest
        e_min = float('inf')
        e_min_index = -1 # default return 0
        for i, t in enumerate(self.ckpg_info):
            winrate = t['win_rate']
            e = abs(winrate-rand_winrate)
            if e < e_min:
                e_min = e
                e_min_index = i
        
        if e_min_index >= 0: # not empty
            # print亮绿('given', rand_winrate, 'return', e_min_index + 1)
            return e_min_index + 1
        else: # self.ckpg_info is empty
            # print亮绿('given', rand_winrate, 'return', 0)
            return 0

    # called after training update
    def on_update(self, update_cnt):
        """训练更新回调（当前为空实现）"""
        return

    def redirect_to_frontend(self, i):
        """将 placeholder 索引重定向到对应的 frontend 子网"""
        return i%self.n_tp

    def acquire_net(self, i):
        """获取指定索引的子网实例"""
        return self._nets_flat_placeholder_[i]

    def exe(self, hete_pick=None, **kargs):
        """
        策略执行主入口

        处理流程：
        1. 从 kargs 中弹出 gp_sel_summary 等元数据
        2. 根据分组选择计算特征向量，拼接到观测中
        3. 确定需要运行的子网列表
        4. 分布式计算：将智能体分配到对应子网
        5. 中央评论家计算全局状态价值
        6. 替换 actor 输出的价值估计为 critic 的价值

        参数:
            hete_pick: 子网选择矩阵 (n_thread, n_agent)
            **kargs: 其他参数（obs, avail_act, test_mode 等）

        返回:
            tuple: (action, value, action_log_prob) 等
        """
        # pop items from kargs
        n_thread = hete_pick.shape[0]
        n_agents = hete_pick.shape[1]
        
        gp_sel_summary, thread_indices, hete_type = popgetter('gp_sel_summary', 'thread_index', 'hete_type')(kargs)
        
        ph_sel = gp_sel_summary + repeat_at(torch.arange(self.n_tp, device=kargs['obs'].device, dtype=torch.int64), 0, gp_sel_summary.shape[0])
        ph_feature = self.ph_to_feature[ph_sel]  # my_view(, [0, -1])
        ph_feature_cp = repeat_at(ph_feature, 1, n_agents)
        
        # add the hete type info into obs
        ph_feature_cp_obs = scatter_righthand(
            scatter_into = ph_feature_cp,
            src = ph_feature_cp.new_ones(n_thread,n_agents,1, 4) * -1,
            index = hete_type.unsqueeze(-1), check=True
        )
        ph_feature_cp_obs = my_view(ph_feature_cp_obs, [0,0,-1])
        
        kargs['obs'] = cat_last_dim(kargs['obs'], ph_feature_cp_obs)
        
        invo_hete_types = [i for i in range(self.n_tp*self.n_gp) if (i in hete_pick)]
        running_nets = [self.acquire_net(hete_type) for hete_type in invo_hete_types]
        
        # make sure all nets under testing is frontend
        if 'test_mode' in kargs and kargs['test_mode']:
             for net in running_nets: assert not net.static
                
        # debug visual

        # if AlgorithmConfig.debug: self.debug_visual(hete_pick, n_thread, n_agents, thread_indices)

       
        # run actor policy networks
        actor_result = distribute_compute(
            fn_arr = running_nets,
            mask_arr = [(hete_pick == hete_type) for hete_type in invo_hete_types],
            **kargs
        )

        # run critic network
        critic_result = self._critic_central.estimate_state(**kargs)
        
        # replace value estimation
        actor_result = list(actor_result)
        for i, item in enumerate(actor_result):
            if item=='vph': actor_result[i] = critic_result
        
        return tuple(actor_result)


    @Args2tensor_Return2numpy
    def act(self, **kargs):
        """
        动作生成接口（训练/推理时调用）

        自动处理张量转换和 numpy 返回。
        """
        return self.exe(**kargs)

    @Args2tensor
    def evaluate_actions(self, **kargs):
        """
        动作评估接口（训练时调用）

        与 act 不同的是添加了 eval_mode=True，
        保留梯度用于反向传播。
        """
        return self.exe(**kargs, eval_mode=True)


def tuple_ops():
    return

