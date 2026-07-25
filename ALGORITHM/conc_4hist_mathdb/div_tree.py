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
    随着训练推进，智能体逐渐从共享网络过渡到独立网络。
    
    关键属性:
        n_agent: 智能体数量
        div_tree: 划分树索引矩阵，形状为 (max_level, n_agent)
        max_level: 最大划分层级
        current_level: 当前使用的划分层级
        nets: ModuleList，包含 n_agent 个子网络
    """
    def __init__(self, input_dim, h_dim, n_action):
        super().__init__()

        # to design a division tree, I need to get the total number of agents
        from .foundation import AlgorithmConfig
        self.n_agent = AlgorithmConfig.n_agent
        self.div_tree = get_division_tree(self.n_agent)
        self.max_level = len(self.div_tree)
        # self.current_level = self.max_level - 1
        self.current_level = 0
        self.init_level = AlgorithmConfig.div_tree_init_level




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

    def set_to_init_level(self):
        """
        将划分树设置为初始层级。
        从当前层级逐步调整到配置指定的初始层级。
        """
        if self.init_level!=self.current_level:
            for i in range(self.current_level, self.init_level):
                self.change_div_tree_level(i+1)

    def handle_update(self, update_cnt):
        """
        根据更新次数处理层级变化（当前实现为空操作）。
        可扩展为随训练进度自动调整层级。
        
        参数:
            update_cnt: 当前训练更新次数
        """
        pass 

    def change_div_tree_level(self, level, auto_transfer=True):
        """
        改变划分树的层级，并可选地迁移网络参数。
        
        参数:
            level: 目标层级
            auto_transfer: 是否自动迁移网络参数
        """
        print('performing div tree level change (%d -> %d/%d) \n'%(self.current_level, level, self.max_level-1))
        self.current_level = level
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

    def forward(self, x_in, req_confact_info):
        """
        前向传播：对每个智能体使用其对应的子网络计算输出。
        可选地执行 shuffle 前向传播以获取对抗性信息用于正则化。
        
        参数:
            x_in: 输入张量，形状为 (..., n_agent, core_dim)
            req_confact_info: 是否需要计算对抗性信息
        返回:
            x2: 网络输出，形状为 (..., n_agent, n_action)
            confact_info: 对抗性信息字典，包含原始输出、乱序输出和置换索引
        """  # x0: shape = (?,...,?, n_agent, core_dim)
        x0 = add_onehot_id_at_last_dim(x_in)
        # x1 = self.shared_net(x0)
        res = []
        for i in range(self.n_agent):
            use_which_net = self.div_tree[self.current_level, i]
            res.append(self.nets[use_which_net](x0[..., i, :]))
        x2 = torch.stack(res, -2)
        # x22 = self.nets[0](x1)
        
        if req_confact_info:
            ######### forward twice: shuffle forward
            perm_index = torch.randperm(self.n_agent, device=x_in.device)   # shape = (n_agent)
            perm_index = perm_index.expand(x_in.shape[:-1]) # shape = (...?, n_agent)
            # x_in shape = (...?, n_agent, coredim)
            perm_x_in = gather_righthand(src=x_in, index=perm_index, check=False)
            perm_x0 = add_onehot_id_at_last_dim(perm_x_in)
            perm_res = []
            for i in range(self.n_agent):
                use_which_net = self.div_tree[self.current_level, i]
                perm_res.append(self.nets[use_which_net](perm_x0[..., i, :]))
            perm_x2 = torch.stack(perm_res, -2)

            confact_x2 = torch.zeros_like(perm_x2) + np.nan
            confact_x2 = scatter_righthand(scatter_into=confact_x2, src=perm_x2, index=perm_index)
            assert not torch.isnan(confact_x2).any()
            confact_info = {'orig_out':x2, 'confact_out':confact_x2, 'perm_index':perm_index}
        else:
            confact_info = None
        return x2, confact_info

    def get_blood_distance(self):
        """
        计算当前层级下智能体间的"血缘距离"矩阵。
        血缘距离定义为两个智能体在划分树中首次分叉的层级差，
        用于加权 KL 散度计算，促进策略多样性。
        
        返回:
            形状为 (n_agent, n_agent) 的血缘距离矩阵
        """
        current_level = self.current_level

        # not first run, read buffer
        if hasattr(self, 'blood_distance_each_level'):
            return self.blood_distance_each_level[current_level]

        # on first run
        tree = self.div_tree
        n_agent = tree.shape[-1]
        self.blood_distance_each_level = np.ones(shape=(self.max_level, n_agent, n_agent), dtype=np.float64) * np.nan
        for m in range(self.max_level):
            n_agent = tree.shape[-1]
            blood_distance = np.ones(shape=(n_agent,n_agent), dtype=np.float64) * np.nan
            for i in range(n_agent):
                for j in range(n_agent):
                    if i==j:blood_distance[i,j] = 0
                    if not np.isnan(blood_distance[i,j]):
                        continue
                    for t in range(m+1):
                        investigate_level = (m) - t
                        if tree[investigate_level, i] == tree[investigate_level, j]:
                            blood_distance[i,j] = t
                            blood_distance[j,i] = t
                            break
            self.blood_distance_each_level[m, :] = blood_distance

        assert not np.isnan(self.blood_distance_each_level).any()
        self.blood_distance_each_level = _2tensor(self.blood_distance_each_level)

        if hasattr(self, 'blood_distance_each_level'):
            return self.blood_distance_each_level[current_level]
        else:
            assert False

    def get_weighted_kld(self, kld_matrix):
        """
        计算加权 KL 散度，以血缘距离作为权重。
        
        参数:
            kld_matrix: 原始 KL 散度矩阵，形状为 (n_agent, n_agent)
        返回:
            加权后的平均 KL 散度
        """
        blood_distance = self.get_blood_distance()
        return (kld_matrix*blood_distance).mean()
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
    """
    生成智能体的划分树索引矩阵。
    通过随机打乱和逐层二分，构建从全共享到全独立的层级结构。
    
    参数:
        n_agents: 智能体数量
    返回:
        levels: 形状为 (max_level+1, n_agents) 的整数矩阵，
                每行对应一个划分层级，每列对应一个智能体的子网络索引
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