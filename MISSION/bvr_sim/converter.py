"""
模块：BVR 仿真数据转换器（converter）
负责在 BVR 仿真环境和 HMP 算法之间进行观测、动作、状态的数据格式转换。
"""
import numpy as np
from .agent.env_cmd import CmdEnv
from UTIL.tensor_ops import my_view

class raw_obs_array(object):
