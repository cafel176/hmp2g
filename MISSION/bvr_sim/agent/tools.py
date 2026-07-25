"""
模块：BVR 智能体工具函数（tools）
提供智能体策略中使用的距离矩阵计算等辅助函数。
"""
import numpy as np

def distance_matrix(A):
    assert A.shape[-1] == 2 or A.shape[-1] == 3  # assert 2D/3D situation
    n_subject = A.shape[-2] # is 2
    A = np.repeat(np.expand_dims(A,-2), n_subject, axis=-2)
    At = np.swapaxes(A,-2,-3)
    dis = At-A
    dis = np.linalg.norm(dis, axis=-1)
    return dis

def distance_matrix_AB(A, B):
    assert A.shape[-1] == 2 or A.shape[-1] == 3
    assert B.shape[-1] == 2 or B.shape[-1] == 3
    n_A_subject = A.shape[-2]
    n_B_subject = B.shape[-2]
    A = np.repeat(np.expand_dims(A,-2), n_B_subject, axis=-2)
    B = np.repeat(np.expand_dims(B,-2), n_A_subject, axis=-2)
    Bt = np.swapaxes(B,-2,-3)
    dis = Bt-A
    dis = np.linalg.norm(dis, axis=-1)
    return dis
