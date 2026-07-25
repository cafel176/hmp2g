"""
模块：基础环境定义（base_env）
本模块定义了强化学习环境中两个基础类：
1. BaseEnv —— 环境基类，提供 step / reset 的接口规范。
2. RawObsArray —— 原始观测数组的缓冲区工具，支持动态和固定大小两种模式。
"""
import numpy as np

class BaseEnv(object):
    """环境基类，所有具体任务环境都应继承该类。
    规定了 step 和 reset 两个核心接口的返回格式。
    """
    def __init__(self, rank) -> None:
        """初始化基础环境。
        
        Args:
            rank: 环境编号（用于并行环境中的区分）。
        """
        self.observation_space = None
        self.action_space = None
        self.rank = rank

    def step(self, act):
        """执行一步环境交互。
        
        Args:
            act: 动作输入。
        
        Returns:
            obs: 观测张量，形状为 (n_agent, ...)
            reward: 奖励张量，形状为 (n_agent, 1) 或 (n_team, 1)
            done: 布尔值，表示回合是否结束
            info: 附加信息字典
        
        Note:
            如果只有一支队伍且 RewardAsUnity 为 True，reward 形状必须为 [n_team=1, 1]。
        """
        # obs: a Tensor with shape (n_agent, ...)
        # reward: a Tensor with shape (n_agent, 1) or (n_team, 1)
        # done: a Bool
        # info: a dict
        raise NotImplementedError
        # Warning: if you have only one team and RewardAsUnity, 
        # you must make sure that reward has shape=[n_team=1, 1]
        # e.g. 
        # >> RewardForTheOnlyTeam = +1
        # >> RewardForAllTeams = np.array([RewardForTheOnlyTeam, ])
        # >> return (ob, RewardForAllTeams, done, info)
        return (ob, RewardForAllTeams,  done, info)  # choose this if RewardAsUnity
        return (ob, RewardForAllAgents, done, info)  # choose this if not RewardAsUnity

    def reset(self):
        """重置环境到初始状态。
        
        Returns:
            obs: 观测张量，形状为 (n_agent, ...)
            info: 附加信息字典
        """
        # obs: a Tensor with shape (n_agent, ...)
        # info: a dict
        raise NotImplementedError
        return ob, info


class RawObsArray(object):
    """原始观测数组的缓冲区。
    支持动态追加（第一次调用时用列表收集，后续自动转换为固定大小 numpy 数组）。
    类变量 raw_obs_size 在多个实例间共享。
    """
    raw_obs_size = {}   # 共享的观测尺寸字典

    def __init__(self, key='default'):
        """初始化缓冲区。
        
        Args:
            key: 观测类型的标识键，用于区分不同观测的尺寸。
        """
        self.key = key
        if self.key not in self.raw_obs_size:
            # 首次使用：用列表动态收集
            self.guards_group = []
            self.nosize = True
        else:
            # 已知尺寸：预分配固定大小数组
            self.guards_group = np.zeros(shape=(self.raw_obs_size[self.key]), dtype=np.float32)
            self.nosize = False
            self.p = 0

    def append(self, buf):
        """追加数据到缓冲区。
        
        Args:
            buf: 要追加的数据数组。
        """
        if self.nosize:
            self.guards_group.append(buf)
        else:
            L = len(buf)
            self.guards_group[self.p:self.p+L] = buf[:]
            self.p += L

    def get(self):
        """获取合并后的完整观测数组。
        
        Returns:
            合并后的 numpy 数组。首次调用时会自动确定尺寸并缓存。
        """
        if self.nosize:
            self.guards_group = np.concatenate(self.guards_group)
            self.raw_obs_size[self.key] = len(self.guards_group)
        return self.guards_group
        
    def get_raw_obs_size(self):
        """获取该观测的尺寸。
        
        Returns:
            观测数组的长度。
        """
        assert self.key in self.raw_obs_size > 0
        return self.raw_obs_size[self.key]