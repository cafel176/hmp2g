"""
网络初始化清单模块
定义 weights_init 函数，为不同类型的网络层提供特定的初始化方法。
"""
import torch.nn as nn
def weights_init(m):
    """网络权重初始化函数
    
    根据网络模块的类名选择对应的初始化方法。
    支持 Linear（正交初始化）、LinearFinal（小增益正交初始化）等。
    未在清单中的类会触发断言错误。
    
    参数:
        m (nn.Module): 需要初始化的网络模块
    """
    def init_Linear(m, final_layer=False):
        """初始化线性层
        
        参数:
            m: 线性层模块
            final_layer (bool): 是否为最终层（使用更小的增益）
        """
        nn.init.orthogonal_(m.weight.data)
        if final_layer:nn.init.orthogonal_(m.weight.data, gain=0.01)
        if m.bias is not None: nn.init.uniform_(m.bias.data, a=-0.02, b=0.02)

    initial_fn_dict = {
        'Net': None,
        'NetCentralCritic': None,
        'DataParallel':None,
        'BatchNorm1d':None,
        'Concentration':None,
        'ConcentrationHete':None,
        'Pnet':None,
        'GNet':None,
        'CNet':None,
        'Sequential':None,
        'DataParallel':None,
        'Tanh':None,
        'ModuleList':None,
        'ModuleDict':None,
        'MultiHeadAttention':None,
        'SimpleMLP':None,
        'SimpleAttention':None,
        'SelfAttention_Module':None,
        'ReLU':None,
        'Softmax':None,
        'DynamicNorm':None,
        'DynamicNormFix':None,
        'EXTRACT':None,
        'LinearFinal':lambda m:init_Linear(m, final_layer=True),
        'Linear':init_Linear,
        'ResLinear':None,
        'LeakyReLU':None,
        'HyperNet':None,
        'MyHyperNet':None,
        'DivTree':None,
    }

    classname = m.__class__.__name__
    assert classname in initial_fn_dict.keys(), ('how to handle the initialization of this class? ', classname)
    init_fn = initial_fn_dict[classname]
    if init_fn is None: return
    init_fn(m)

