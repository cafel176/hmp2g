"""
多层感知机模块
提供 SimpleMLP（简单 MLP）、ResLinear（残差线性层）和 LinearFinal（最终线性层）三种网络结构。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .norm import DynamicNorm

class SimpleMLP(nn.Module):
    """简单多层感知机
    
    由两个全连接层组成的 MLP，可选是否在输入前添加动态归一化。
    
    关键属性:
        mlp (nn.Sequential): MLP 序列容器
    """
    def __init__(self, in_dim, out_dim, hidden_dim=128, use_normalization=False):
        """初始化简单多层感知机
        
        参数:
            in_dim (int): 输入维度
            out_dim (int): 输出维度
            hidden_dim (int): 隐藏层维度，默认为128
            use_normalization (bool): 是否在输入前使用动态归一化
        """
        super().__init__()
        activation_func = nn.ReLU
        h_dim = hidden_dim
        if use_normalization:
            print('test DynamicNorm')
            self.mlp = nn.Sequential(
                DynamicNorm(in_dim, only_for_last_dim=True, exclude_one_hot=True),
                nn.Linear(in_dim, h_dim),
                activation_func(inplace=True),
                nn.Linear(h_dim, out_dim)
            )
        else:
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, h_dim),
                activation_func(inplace=True),
                nn.Linear(h_dim, out_dim)
            )
    def forward(self,x):
        """前向传播
        
        参数:
            x: 输入张量
            
        返回:
            经过 MLP 变换后的输出张量
        """
        return self.mlp(x)

class ResLinear(nn.Module):
    """残差线性层
    
    使用残差连接的两层线性网络，输出维度与输入维度相同。
    可选是否对输入进行初始变换。
    
    关键属性:
        need_input_tf (bool): 是否需要对输入进行维度变换
        f0 (nn.Linear): 输入变换层（可选）
        f1 (nn.Linear): 隐藏层
        f2 (nn.Linear): 输出层
    """
    def __init__(self, io_dim, h_dim, need_input_tf=False, input_tf_dim=None, inplace_relu=True) -> None:
        """初始化残差线性层
        
        参数:
            io_dim (int): 输入输出维度
            h_dim (int): 隐藏层维度
            need_input_tf (bool): 是否需要输入变换
            input_tf_dim (int): 输入变换前的维度
            inplace_relu (bool): 是否使用 inplace ReLU
        """
        super(ResLinear, self).__init__()
        self.need_input_tf = need_input_tf
        if need_input_tf:
            self.f0 = nn.Linear(input_tf_dim, io_dim)
        self.f1 = nn.Linear(io_dim, h_dim)
        self.lkrelu = nn.ReLU(inplace=True) if inplace_relu else nn.ReLU(inplace=False)
        self.f2 = nn.Linear(h_dim, io_dim)

    def forward(self, xo):
        """前向传播（残差连接）
        
        结构: x -> Linear -> ReLU -> Linear -> + (残差) -> ReLU
        
        参数:
            xo: 输入张量
            
        返回:
            残差连接后的输出张量
        """
        if self.need_input_tf:
            xo = self.f0(xo)
        x = self.lkrelu(self.f1(xo))
        x = self.f2(x) + xo
        x = self.lkrelu(x)
        return x
        
class LinearFinal(nn.Module):
    """最终线性层（用于策略网络的输出层）
    
    标准的全连接层，用于输出层（如策略网络的最后一层）。
    与 nn.Linear 功能相同，但作为独立类便于识别和初始化。
    
    关键属性:
        in_features (int): 输入特征数
        out_features (int): 输出特征数
        weight (nn.Parameter): 权重矩阵
        bias (nn.Parameter): 偏置向量
    """

    __constants__ = ['in_features', 'out_features']
    in_features: int
    out_features: int
    weight: torch.Tensor

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        """初始化最终线性层
        
        参数:
            in_features (int): 输入特征维度
            out_features (int): 输出特征维度
            bias (bool): 是否使用偏置
        """
        super(LinearFinal, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """前向传播，执行线性变换 y = xW^T + b
        
        参数:
            input: 输入张量
            
        返回:
            线性变换后的输出张量
        """
        return F.linear(input, self.weight, self.bias)

    def extra_repr(self) -> str:
        """返回实例的额外表示信息"""
        return 'in_features={}, out_features={}, bias={}'.format(
            self.in_features, self.out_features, self.bias is not None
        )