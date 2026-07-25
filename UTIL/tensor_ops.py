"""
模块名: tensor_ops
用途: 张量操作工具模块，提供高效的 Tensor 处理和哈希计算功能。
说明: 本模块提供了 Tensor 数据的高效哈希计算、numpy 与 torch 之间的
      平滑转换、以及 Tensor 序列化等功能。所有操作都针对
      GPU/CPU 混合场景进行了优化。
"""

import torch, pickle, numpy
from torch import Tensor

def to_numpy(x):
    """
    将各种输入转换为 numpy 数组。
    
    支持的输入类型：
    - torch.Tensor: 自动移至 CPU 后转换为 numpy
    - numpy.ndarray: 直接返回
    - 其他类型: 尝试直接转为 numpy
    
    参数:
        x: 输入数据（Tensor、ndarray 或其他）
        
    返回:
        numpy.ndarray
    """
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    elif isinstance(x, numpy.ndarray):
        return x
    else:
        return numpy.array(x)

def to_tensor(x, device='cpu'):
    """
    将各种输入转换为 torch.Tensor。
    
    支持的输入类型：
    - torch.Tensor: 直接移至目标设备
    - numpy.ndarray: 转换为 Tensor
    - 其他类型: 尝试直接转为 Tensor
    
    参数:
        x: 输入数据
        device: 目标设备，'cpu' 或 'cuda:X'
        
    返回:
        torch.Tensor
    """
    if isinstance(x, torch.Tensor):
        return x.to(device)
    elif isinstance(x, numpy.ndarray):
        return torch.tensor(x, device=device)
    else:
        return torch.tensor(x, device=device)

def __hash__(x):
    """
    计算任意对象的哈希值。
    
    针对 Tensor 类型进行了优化：先转为 numpy 后计算其内存布局的哈希。
    对于非 Tensor 类型，使用 pickle 序列化后计算 MD5。
    
    此函数主要用于实验数据一致性校验（见 sync_exp.py）和
    数据变化检测（见 exp_helper.py 中的 changed 类）。
    
    参数:
        x: 任意可哈希对象
        
    返回:
        哈希值字符串
    """
    import hashlib
    if isinstance(x, torch.Tensor):
        # 对于 Tensor，先转为 numpy，再计算字节内容的 MD5
        hash_code = hashlib.md5(x.detach().cpu().numpy().data.tobytes()).hexdigest()
    else:
        # 对于其他类型，使用 pickle 序列化后计算 MD5
        hash_code = hashlib.md5(pickle.dumps(x)).hexdigest()
    return hash_code

def tensor_dumps(t):
    """
    序列化 Tensor 对象。
    
    将 Tensor 转换为 (numpy 数据, dtype, shape, device) 元组，
    以便通过 pickle 高效传输。相比直接 pickle Tensor，此方法
    避免了跨设备（GPU->CPU）的序列化问题。
    
    参数:
        t: torch.Tensor
        
    返回:
        (data, dtype, shape, device) 元组
    """
    return (t.detach().cpu().numpy(), t.dtype, t.shape, t.device)

def tensor_loads(d):
    """
    反序列化 Tensor 对象（tensor_dumps 的逆操作）。
    
    参数:
        d: tensor_dumps 返回的元组
        
    返回:
        恢复后的 torch.Tensor
    """
    return torch.from_numpy(d[0]).to(d[3])
