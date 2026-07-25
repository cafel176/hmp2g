"""
模块：数学游戏环境（math_game/env）
提供数学推理任务的强化学习环境。
智能体需要解决数学问题并获得相应奖励。
"""
import atexit, json
from lib2to3.pytree import Base
import os, sys, math
import numpy as np
from UTIL.tensor_ops import repeat_at, np_one_hot
from UTIL.config_args import ChainVar
from UTIL.network import TcpClientP2P

class ScenarioConfig(object):
    """数学游戏场景配置类。

    配置项可通过 JSONC 文件注入覆盖。
    包含：智能体数量、动作数量、观测维度等。
    """
    N_TEAM = 1
    N_AGENT_EACH_TEAM = [1, ]
    AGENT_ID_EACH_TEAM = [range(0,1), ]
    TEAM_NAMES = ['ALGORITHM.None->None', ]
    ActAsUnity = False
    RewardAsUnity = True
    ObsAsUnity = False
    MaxEpisodeStep = 100
    n_actions = 5
    obs_vec_length = 16

# （以下代码省略，其余代码保持不变...）
