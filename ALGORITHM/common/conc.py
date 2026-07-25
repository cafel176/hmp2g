"""
注意力集中模块
实现 Concentration（注意力集中）和 ConcentrationHete（异构注意力集中）两种机制，
用于智能体从环境中选择性关注关键实体信息。
"""
import math
import torch,time,random
import torch.nn as nn
import torch.nn.functional as F
from UTIL.tensor_ops import my_view, __hash__, __hashn__, pad_at_dim, gather_righthand

class Concentration(nn.Module):
    """注意力集中模块（同构版本）
    
    通过注意力机制从环境实体中选择性地聚焦关键实体，
    产生两个分支输出：motivational（激励分支）和 forward（前向分支）。
    
    关键属性:
        n_focus_on (int): 关注的实体数量上限
        skip_connect (bool): 是否使用跳跃连接
        adopt_selfattn (bool): 是否使用自注意力（已弃用）
    """
    def __init__(self, n_focus_on, h_dim, skip_connect=False, skip_connect_dim=0, adopt_selfattn=False):
        """初始化注意力集中模块
        
        参数:
            n_focus_on (int): 关注的最大实体数量
            h_dim (int): 隐藏层维度
            skip_connect (bool): 是否启用跳跃连接
            skip_connect_dim (int): 跳跃连接的额外维度
            adopt_selfattn (bool): 是否使用自注意力（已弃用）
        """
        super().__init__()
        self.n_focus_on = n_focus_on
        self.skip_connect = skip_connect
        self.skip_dim = h_dim+skip_connect_dim
        # 查询、键、值的投影矩阵
        self.CT_W_query = nn.Parameter(torch.Tensor(h_dim, h_dim))
        self.CT_W_key = nn.Parameter(torch.Tensor(h_dim, h_dim))
        self.CT_W_val = nn.Parameter(torch.Tensor(h_dim, h_dim))
        # 激励分支 MLP：拼接自身特征与注意力聚合后的实体特征
        self.CT_motivate_mlp = nn.Sequential(nn.Linear(h_dim * 2, h_dim), nn.ReLU(inplace=True))
        # 前向分支 MLP：拼接自身特征与 top-k 实体特征
        self.AT_forward_mlp = nn.Sequential(nn.Linear((n_focus_on+1)*self.skip_dim, h_dim), nn.ReLU(inplace=True))
        self.adopt_selfattn = adopt_selfattn
        if self.adopt_selfattn:
            assert False, ('no longer support')
        self.init_parameters()

    def init_parameters(self):
        """初始化网络参数，使用均匀分布初始化"""
        for param in self.parameters():
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, vs, ve, ve_dead, skip_connect_ze=None, skip_connect_zs=None):
        """注意力集中前向传播
        
        产生两个分支输出：
        1. motivational 分支：通过注意力聚合所有实体信息
        2. forward 分支：选择 top-k 个最相关实体进行精细处理
        
        参数:
            vs: 自身特征向量 (self)
            ve: 环境实体特征向量 (entity)
            ve_dead: 实体是否死亡的掩码
            skip_connect_ze: 实体的跳跃连接特征，可选
            skip_connect_zs: 自身的跳跃连接特征，可选
            
        返回:
            tuple: (v_C_final, v_M_final) 前向分支和激励分支的输出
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



class ConcentrationHete(nn.Module):
    """异构注意力集中模块
    
    与 Concentration 结构相同，但使用不同的参数命名前缀（AT_ 而非 CT_），
    用于处理异构智能体（不同类型）之间的注意力集中。
    
    关键属性:
        n_focus_on (int): 关注的实体数量上限
        skip_connect (bool): 是否使用跳跃连接
        adopt_selfattn (bool): 是否使用自注意力（已弃用）
    """
    def __init__(self, n_focus_on, h_dim, skip_connect=False, skip_connect_dim=0, adopt_selfattn=False):
        """初始化异构注意力集中模块
        
        参数:
            n_focus_on (int): 关注的最大实体数量
            h_dim (int): 隐藏层维度
            skip_connect (bool): 是否启用跳跃连接
            skip_connect_dim (int): 跳跃连接的额外维度
            adopt_selfattn (bool): 是否使用自注意力（已弃用）
        """
        super().__init__()
        self.n_focus_on = n_focus_on
        self.skip_connect = skip_connect
        self.skip_dim = h_dim+skip_connect_dim
        self.AT_W_query = nn.Parameter(torch.Tensor(h_dim, h_dim))
        self.AT_W_key = nn.Parameter(torch.Tensor(h_dim, h_dim))
        self.AT_W_val = nn.Parameter(torch.Tensor(h_dim, h_dim))
        self.AT_motivate_mlp = nn.Sequential(nn.Linear(h_dim * 2, h_dim), nn.ReLU(inplace=True))
        self.AT_forward_mlp = nn.Sequential(nn.Linear((n_focus_on+1)*self.skip_dim, h_dim), nn.ReLU(inplace=True))
        self.adopt_selfattn = adopt_selfattn
        if self.adopt_selfattn:
            assert False, ('no longer support')
        self.init_parameters()

    def init_parameters(self):
        """初始化网络参数，使用均匀分布初始化"""
        for param in self.parameters():
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, vs, ve, ve_dead, skip_connect_ze=None, skip_connect_zs=None):
        """异构注意力集中前向传播
        
        功能与 Concentration.forward 相同，使用独立参数。
        
        参数:
            vs: 自身特征向量
            ve: 环境实体特征向量
            ve_dead: 实体死亡掩码
            skip_connect_ze: 实体的跳跃连接特征，可选
            skip_connect_zs: 自身的跳跃连接特征，可选
            
        返回:
            tuple: (v_C_final, v_M_final) 前向分支和激励分支的输出
        """
        mask = ve_dead
        Q = torch.matmul(vs, self.AT_W_query) 
        K = torch.matmul(ve, self.AT_W_key) 

        norm_factor = 1 / math.sqrt(Q.shape[-1])
        compat = norm_factor * torch.matmul(Q, K.transpose(2, 3)) 
        assert compat.shape[-2] == 1
        compat = compat.squeeze(-2)
        compat[mask.bool()] = -math.inf
        score = F.softmax(compat, dim=-1)
        # nodes with no neighbours were softmax into nan, fix them to 0
        score = torch.nan_to_num(score, 0)
        # ----------- motivational brach -------------
        Va = torch.matmul(score.unsqueeze(-2), torch.matmul(ve, self.AT_W_val)) 
        v_M = torch.cat((vs, Va), -1).squeeze(-2) 
        v_M_final = self.AT_motivate_mlp(v_M)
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

