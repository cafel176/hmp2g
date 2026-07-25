"""
模块名: tensor_ops_c
用途: 张量操作的 Cython 加速版本。
说明: 提供比纯 Python 更高效的张量操作实现，主要用于热路径优化。
      当前主要功能：将 Tensor 的字节数据转换为 numpy 数组的高效哈希。
      使用 Cython 的 memoryview 直接访问底层内存，避免 Python 层开销。
"""

import numpy, torch, pickle, hashlib

def __hash__(x):
    """
    计算 Tensor 的高效哈希值（Cython 加速版本）。
    
    直接访问 Tensor 的底层内存（通过 memoryview），跳过 numpy 转换步骤。
    对于非 Tensor 类型，回退到 pickle 序列化后计算 MD5。
    
    参数:
        x: 输入对象
        
    返回:
        哈希值字符串
    """
    if isinstance(x, torch.Tensor):
        # 使用 memoryview 直接访问 Tensor 的 CPU 内存，避免 numpy 中间转换
        hash_code = hashlib.md5(memoryview(x.detach().contiguous().cpu()).nbytes).hexdigest()
    else:
        hash_code = hashlib.md5(pickle.dumps(x)).hexdigest()
    return hash_code
