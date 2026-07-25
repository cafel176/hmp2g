"""
超网络模块
定义 HyperNet（超网络）和 MyHyperNet（自定义超网络），
用于根据条件输入动态生成网络权重。
"""
from re import X
import torch
import torch.nn as nn
import torch.nn.functional as F
from UTIL.tensor_ops import my_view

class HyperNet(nn.Module):
    """超网络（两层的权重生成器）
    
    通过 hyper_input 生成主网络（两层 MLP）的完整权重和偏置。
    支持残差连接。
    
    关键属性:
        x_input_dim (int): 主网络输入维度
        embed_dim (int): 嵌入维度（隐藏层大小）
        hyper_input_dim (int): 超网络输入维度
        use_resnet (bool): 是否使用残差连接
    """
    def __init__(self, **kwargs):
        """初始化超网络
        
        参数:
            **kwargs: 包含 x_input_dim, embed_dim, hyper_input_dim, use_resnet
        """
        super(HyperNet, self).__init__()

        self.x_input_dim = kwargs['x_input_dim']
        self.embed_dim = kwargs['embed_dim']
        self.hyper_input_dim = kwargs['hyper_input_dim']
        self.use_resnet = kwargs.get('use_resnet', False)
        
        # hyper w1 b1
        self.hyper_w1 = nn.Sequential( nn.Linear(self.hyper_input_dim, self.embed_dim),
                                        nn.ReLU(inplace=True),
                                        nn.Linear(self.embed_dim, self.x_input_dim * self.embed_dim))
        
        self.hyper_b1 = nn.Sequential(nn.Linear(self.hyper_input_dim, self.embed_dim))
        
        # hyper w2 b2
        self.hyper_w2 = nn.Sequential(
                            nn.Linear(self.hyper_input_dim, self.embed_dim),
                            nn.ReLU(inplace=True),
                            nn.Linear(self.embed_dim, self.embed_dim * self.embed_dim))
        self.hyper_b2 = nn.Sequential(nn.Linear(self.hyper_input_dim, self.embed_dim),
                            nn.ReLU(inplace=True),
                            nn.Linear(self.embed_dim, 1))

    def forward(self, x, hyper_x):
        """超网络前向传播
        
        根据 hyper_x 生成主网络的权重，对 x 进行变换。
        
        参数:
            x: 主网络输入，形状 (thread/batch, agent, core)
            hyper_x: 超网络输入，形状 (thread/batch, core)
            
        返回:
            主网络输出张量
        """
        # x shape (thread/batch, agent, core)
        # hyper_x shape (thread/batch, core)
        assert hyper_x.dim() == 3
        # reshape w1 into # (..., x_input_dim, embed_dim)
        w1 = my_view(self.hyper_w1(hyper_x), [0, 0, self.x_input_dim, self.embed_dim])
        b1 = self.hyper_b1(hyper_x).unsqueeze(-2) # b1 (thread/batch, core=embed_dim)
        
        # Second layer
        w2 = my_view(self.hyper_w2(hyper_x), [0, 0, self.embed_dim, self.embed_dim])
        b2 = self.hyper_b2(hyper_x).unsqueeze(-2)
        
        ## x shape = (..., x_input_dim)
        ## w1 shape = (..., x_input_dim, embed_dim)
        
        # x reshape = (..., 1, x_input_dim)
        x_ = x.unsqueeze(-2)
        hidden = F.relu(torch.matmul(x_, w1) + b1) # b * t, 1, emb
        # Forward (batch, 1, 32) * w2(batch, 32, 1) => y(batch, 1)
        y = torch.matmul(hidden, w2) + b2 # b * t, 1, 1
        
        if self.use_resnet:
            return y.squeeze(-2) + x
        else:
            return y.squeeze(-2)



class MyHyperNet(nn.Module):
    """自定义超网络（支持多层）
    
    与 HyperNet 不同，支持任意多层结构，每层的权重和偏置
    都由 hyper_x 动态生成。
    
    关键属性:
        n_layer (int): 网络层数
        layer_out_dims (list): 每层的输出维度
        weight_each_layer (nn.ModuleList): 每层的权重生成器
        bias_each_layer (nn.ModuleList): 每层的偏置生成器
    """
    def __init__(self, x_in_dim, hyber_in_dim, layer_out_dims, hyber_hid_dim):
        """初始化自定义超网络
        
        参数:
            x_in_dim (int): 主网络输入维度
            hyber_in_dim (int): 超网络输入维度
            layer_out_dims (list): 每层的输出维度列表
            hyber_hid_dim (int): 超网络隐藏层维度
        """
        super(MyHyperNet, self).__init__()

        self.x_in_dim = x_in_dim
        self.layer_out_dims = layer_out_dims
        self.hyber_in_dim = hyber_in_dim
        self.hyber_hid_dim = hyber_hid_dim
        self.n_layer = len(self.layer_out_dims)
        self.layer_dim_dict = [(x_in_dim, layer_out_dims[0])] + [(d_in, d_out) for d_in, d_out in zip(layer_out_dims[:-1], layer_out_dims[1:])]


        self.weight_each_layer = nn.ModuleList([
            nn.Sequential(nn.Linear(self.hyber_in_dim, self.hyber_hid_dim), nn.ReLU(inplace=True), nn.Linear(self.hyber_hid_dim, d_in * d_out))
            for d_in, d_out in self.layer_dim_dict
        ])

        self.bias_each_layer = nn.ModuleList([
            nn.Sequential(nn.Linear(self.hyber_in_dim, self.hyber_hid_dim), nn.ReLU(inplace=True), nn.Linear(self.hyber_hid_dim, d_out))
            for d_in, d_out in self.layer_dim_dict
        ])


    def forward(self, x, hyper_x):
        """自定义超网络前向传播
        
        逐层计算，每层使用 hyper_x 生成的权重和偏置。
        最后一层不使用 ReLU 激活。
        
        参数:
            x: 主网络输入，形状 (thread/batch, agent, core)
            hyper_x: 超网络输入，形状 (thread/batch, core)
            
        返回:
            主网络输出张量
        """
        # x shape (thread/batch, agent, core)
        # hyper_x shape (thread/batch, core)
        assert hyper_x.dim() == 3
        x = x.unsqueeze(-2)

        for i in range(self.n_layer):
            d_in, d_out = self.layer_dim_dict[i]
            w = my_view(self.weight_each_layer[i](hyper_x), [0, 0, d_in, d_out])
            b = self.bias_each_layer[i](hyper_x).unsqueeze(-2)
            x = torch.matmul(x, w) + b

            is_last_layer = (i==(self.n_layer-1))
            if is_last_layer:
                # do NOT use relu at last layer
                pass
            else:
                x = F.relu(x, inplace=True)

        return x.squeeze(-2)