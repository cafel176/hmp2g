# ============================================================
# 模块: div_tree.py
# 用途: 实现划分树 (Division Tree) 网络结构，用于智能体策略分化。
#       通过动态调整划分层级来控制智能体间的参数共享程度，
#       实现从"全共享"到"全独立"的渐进式策略分化。
# ============================================================
import torch
import torch.nn as nn
import numpy as np
from ALGORITHM.common.mlp import LinearFinal
from UTIL.tensor_ops import add_onehot_id_at_last_dim, repeat_at, _2tensor, gather_righthand, scatter_righthand


    
class DivTree(nn.Module): # merge by MLP version
    """
    划分树 (Division Tree) 网络模块。
    通过树状结构组织多个子网络，每个智能体根据当前划分层级分配到特定子网络。
    支持浮点层级渐进式调整。
    
    关键属性:
        n_agent: 智能体数量
        div_tree: 划分树索引矩阵，形状为 (n_level, n_agent)
        current_level: 当前使用的整数层级
        current_level_floating: 浮点层级（支持渐进式增长）
        nets: ModuleList，包含 n_agent 个子网络
    """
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
        将划分树设置为初始层级。
        支持参数转移标志。
        
        参数:
            auto_transfer: 是否自动迁移网络参数
        """
        if self.init_level!=self.current_level:
            for i in range(self.current_level, self.init_level):
                self.change_div_tree_level(i+1, auto_transfer)



    def change_div_tree_level(self, level, auto_transfer=True):
        """
        改变划分树的层级，并可选地迁移网络参数。
        同时更新浮点层级跟踪变量。
        
        参数:
            level: 目标层级
            auto_transfer: 是否自动迁移网络参数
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

    def forward(self, x_in, req_confact_info):  # x0: shape = (?,...,?, n_agent, core_dim)
        if self.current_level == 0:
            x0 = add_onehot_id_at_last_dim(x_in)
            x2 = self.nets[0](x0)
            return x2, None
        else:
            x0 = add_onehot_id_at_last_dim(x_in)
            res = []
            for i in range(self.n_agent):
                use_which_net = self.div_tree[self.current_level, i]
                res.append(self.nets[use_which_net](x0[..., i, :]))
            x2 = torch.stack(res, -2)
            return x2, None



def _2div(arr):
    """
    将数组中的连续相同值段二分划分。
    对每个长度 >1 的连续段，将后半部分标记为新的索引值。
    用于构建划分树的层级结构。
    
    参数:
        arr: 输入索引数组
    返回:
        二分后的新索引数组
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
    agent2divitreein