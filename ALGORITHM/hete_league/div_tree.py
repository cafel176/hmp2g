"""
div_tree.py - 分割树(Division Tree)模块

实现了一种层次化的智能体分组策略，通过二叉树式的递归分割
将多个智能体分配到不同的策略网络子网中。
每个层级对应一种分组粒度，从所有智能体共享一个网络到每个智能体独立网络。

核心功能：
1. DivTree: 分割树网络，支持动态层级切换和参数迁移
2. _2div: 单步二分分割算法
3. get_division_tree: 生成完整的分割树结构
"""

import torch
import torch.nn as nn
import numpy as np
from ALGORITHM.common.mlp import LinearFinal
from UTIL.tensor_ops import add_onehot_id_at_last_dim, add_onehot_id_at_last_dim_fixlen, repeat_at, _2tensor, gather_righthand, scatter_righthand


    

class DivTree(nn.Module): # merge by MLP version
    """
    分割树网络：基于层次化分组的策略网络

    通过二叉树递归分割，将智能体按层级分组。层级0表示所有智能体
    共享一个策略网络；层级越高，分组越细，最终每个智能体独立网络。

    属性:
        n_agent: 智能体总数
        div_tree: 分割树结构矩阵 [max_level+1, n_agent]
        n_level: 总层级数
        current_level: 当前层级
        nets: ModuleList，每个子网对应一个分组
        init_level: 初始化层级
    """
    def __init__(self, input_dim, h_dim, n_action):
    def __init__(self, input_dim, h_dim, n_action):
        super().__init__()

        # to design a division tree, I need to get the total number of agents
        from .foundation import AlgorithmConfig
        self.n_agent = AlgorithmConfig.n_agent
        self.div_tree = get_division_tree(self.n_agent)
        self.n_level = len(self.div_tree)
        self.max_level = len(self.div_tree) - 1
        self.current_level = 0
        self.init_level = AlgorithmConfig.div_tree_init_level
        if self.init_level < 0:
            self.init_level = self.max_level
        self.current_level_floating = 0.0

        get_net = lambda: nn.Sequential(
            nn.Linear(h_dim+self.n_agent, h_dim), 
            nn.ReLU(inplace=True),
            LinearFinal(h_dim, n_action)
        )
        # Note: this is NOT net defining for each agent
        # Instead, all agents starts from self.nets[0]
        self.nets = torch.nn.ModuleList(modules=[
            get_net() for i in range(self.n_agent)  
        ])

    def set_to_init_level(self, auto_transfer=True):
        """
        将分割树调整到初始层级

        参数:
            auto_transfer: 是否自动迁移网络参数
        """
        if self.init_level!=self.current_level:
            for i in range(self.current_level, self.init_level):
                self.change_div_tree_level(i+1, auto_transfer)



    def change_div_tree_level(self, level, auto_transfer=True):
        """
        切换分割树层级，可选自动迁移网络参数

        当层级增加时，需要将父级网络的参数复制到子级网络中。
        参数迁移只在分组发生变化的网络之间进行。

        参数:
            level: 目标层级
            auto_transfer: 是否自动从父级网络复制参数到子级网络
        """
        print('performing div tree level change (%d -> %d/%d) \n'%(self.current_level, level, self.max_level))
        self.current_level = level
        self.current_level_floating = level
        assert len(self.div_tree) > self.current_level, ('Reach max level already!')
        if not auto_transfer: return
        transfer_list = []
        for i in range(self.n_agent):
            previous_net_index = self.div_tree[self.current_level-1, i]
            post_net_index = self.div_tree[self.current_level, i]
            if post_net_index!=previous_net_index:
                transfer = (previous_net_index, post_net_index)
                if transfer not in transfer_list:
                    transfer_list.append(transfer)
        for transfer in transfer_list:
            from_which_net = transfer[0]
            to_which_net = transfer[1]
            self.nets[to_which_net].load_state_dict(self.nets[from_which_net].state_dict())
            print('transfering model parameters from %d-th net to %d-th net'%(from_which_net, to_which_net))
        return 

    def forward(self, x_in, agent_ids):  # x0: shape = (?,...,?, n_agent, core_dim)
        """
        前向传播：根据当前层级分配子网处理每个智能体的输入

        参数:
            x_in: 输入特征，shape=(..., n_agent, core_dim)
            agent_ids: 智能体ID列表

        返回:
            x2: 策略网络输出
            None: 占位，保持接口一致
        """
        if self.current_level == 0:
            x0 = add_onehot_id_at_last_dim_fixlen(x_in, fixlen=self.n_agent, agent_ids=agent_ids)
            x2 = self.nets[0](x0)
            return x2, None
        else:
            x0 = add_onehot_id_at_last_dim_fixlen(x_in, fixlen=self.n_agent, agent_ids=agent_ids)
            res = []
            for i in range(self.n_agent):
                use_which_net = self.div_tree[self.current_level, i]
                res.append(self.nets[use_which_net](x0[..., i, :]))
            x2 = torch.stack(res, -2)
            # x22 = self.nets[0](x1)
            
            return x2, None

    # def forward_try_parallel(self, x0):  # x0: shape = (?,...,?, n_agent, core_dim)
    #     x1 = self.shared_net(x0)
    #     stream = []
    #     res = []
    #     for i in range(self.n_agent):
    #         stream.append(torch.cuda.Stream())
        
    #     torch.cuda.synchronize()
    #     for i in range(self.n_agent):
    #         use_which_net = self.div_tree[self.current_level, i]
    #         with torch.cuda.stream(stream[i]):
    #             res.append(self.nets[use_which_net](x1[..., i, :]))
    #             print(res[i])

    #     # s1 = torch.cuda.Stream()
    #     # s2 = torch.cuda.Stream()
    #     # # Wait for the above tensors to initialise.
    #     # torch.cuda.synchronize()
    #     # with torch.cuda.stream(s1):
    #     #     C = torch.mm(A, A)
    #     # with torch.cuda.stream(s2):
    #     #     D = torch.mm(B, B)
    #     # Wait for C and D to be computed.
    #     torch.cuda.synchronize()
    #     # Do stuff with C and D.

    #     x2 = torch.stack(res, -2)

    #     return x2



def _2div(arr):
    """
    单步二分分割算法

    将当前分组数组中的每个连续相同值的分组，一分为二。
    这是构建分割树的核心递归操作。

    参数:
        arr: 当前分组索引数组，连续相同值表示同一组

    返回:
        arr_res: 分割后的新分组索引数组
    """
    arr_res = arr.copy()
    arr_pieces = []
    pa = 0
    st = 0
    needdivcnt = 0
    for i, a in enumerate(arr):
        if a!=pa:
            arr_pieces.append([st, i])
            if (i-st)!=1: needdivcnt+=1
            pa = a
            st = i

    arr_pieces.append([st, len(arr)])
    if (len(arr)-st)!=1: needdivcnt+=1

    offset = range(len(arr_pieces), len(arr_pieces)+needdivcnt)
    p=0
    for arr_p in arr_pieces:
        length = arr_p[1] - arr_p[0]
        if length == 1: continue
        half_len = int(np.ceil(length / 2))
        for j in range(arr_p[0]+half_len, arr_p[1]):
            try:
                arr_res[j] = offset[p]
            except:
                print('wtf')
        p+=1
    return arr_res

def get_division_tree(n_agents):
    """
    生成完整的分割树结构

    通过递归二分算法生成从粗到细的层次化分组方案。
    每层对应一种分组粒度：
    - 第0层：所有智能体共享同一网络
    - 第max_level层：每个智能体独立网络

    参数:
        n_agents: 智能体数量

    返回:
        res_levels: 分割树矩阵，shape=(max_level+1, n_agents)
                    每行对应一个层级，每个元素表示该智能体
                    在该层级应使用的子网索引
    """
    agent2divitreeindex = np.arange(n_agents)
    np.random.shuffle(agent2divitreeindex)
    max_div = np.ceil(np.log2(n_agents)).astype(int)
    levels = np.zeros(shape=(max_div+1, n_agents), dtype=int)
    tree_of_agent = []*(max_div+1)
    for ith, level in enumerate(levels):
        if ith == 0: continue
        res = _2div(levels[ith-1,:])
        levels[ith,:] = res
    res_levels = levels.copy()
    for i, div_tree_index in enumerate(agent2divitreeindex):
        res_levels[:, i] = levels[:, div_tree_index]
    return res_levels