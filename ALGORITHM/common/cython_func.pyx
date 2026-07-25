"""
Cython 加速函数模块
提供使用 Cython 编写的性能关键函数，通过 prange 并行加速。
"""
import numpy as np
cimport numpy as np
cimport cython
from cython.parallel import prange
np.import_array()
ctypedef fused DTYPE_float:
    np.float32_t
    np.float64_t
ctypedef fused DTYPE_int64_t:
    np.int64_t
    np.int32_t  # to compat Windows
ctypedef np.uint8_t DTYPE_bool_t


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
def roll_hisory( DTYPE_float[:,:,:,:] obs_feed_new, 
                DTYPE_float[:,:,:,:] prev_obs_feed, 
                DTYPE_bool_t[:,:,:] valid_mask, 
                DTYPE_int64_t[:,:] N_valid, 
                DTYPE_float[:,:,:,:] next_his_pool):
    """滚动更新历史观测池（Cython 加速）
    
    将新的观测数据填入历史池，并将旧数据向后推移。
    使用 prange 进行多线程并行加速。
    
    参数:
        obs_feed_new: 新的观测数据，形状 (thread, agent, entity, feat)
        prev_obs_feed: 之前的历史观测，形状同上
        valid_mask: 有效实体掩码，形状 (thread, agent, entity)
        N_valid: 每个线程智能体的有效实体数，形状 (thread, agent)
        next_his_pool: 输出的历史池，形状 (thread, agent, max_entity, feat)
        
    返回:
        np.ndarray: 更新后的历史池
    """
    # how many threads
    cdef Py_ssize_t vmax = N_valid.shape[0]
    # how many agents
    cdef Py_ssize_t wmax = N_valid.shape[1]
    # how many entity subjects (including self @0)
    cdef Py_ssize_t max_obs_entity = obs_feed_new.shape[2]
    cdef int n_v, th, a, t, k, pointer
    for th in prange(vmax, nogil=True):
        # for each thread range -> prange
        for a in prange(wmax):
            # for each agent
            pointer = 0
            # step 1 fill next_his_pool[0 ~ (nv-1)] with obs_feed_new[0 ~ max_obs_entity-1]
            for k in range(max_obs_entity):
                if valid_mask[th,a,k]:
                    next_his_pool[th,a, pointer] = obs_feed_new[th,a, k]
                    pointer = pointer + 1

            # step 2 fill next_his_pool[nv ~ (max_obs_entity-1)] with prev_obs_feed[0 ~ (max_obs_entity-1-nv)]
            n_v = N_valid[th,a]
            for k in range(n_v, max_obs_entity):
                next_his_pool[th,a, k] = prev_obs_feed[th,a, k-n_v]
    return np.asarray(next_his_pool)

