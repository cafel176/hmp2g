"""
算法基类模块
定义所有算法的基类 AlgorithmBase，提供算法与环境交互的统一接口。
"""
import os, time, torch, traceback
import numpy as np
from config import GlobalConfig
from UTIL.colorful import *

class AlgorithmBase():
    """算法基类
    
    所有具体算法的父类，定义了算法与环境交互的基本框架。
    子类需重写 interact_with_env 方法实现具体的交互逻辑。
    
    关键属性:
        n_agent (int): 智能体数量
        n_thread (int): 并行线程数
        team (int): 当前队伍编号
        act_space (dict): 动作空间定义
        obs_space (dict): 观测空间定义
        device (str): 计算设备 (cpu/cuda)
        mcv: 监控和可视化控制器
    """
    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        """初始化算法基类
        
        参数:
            n_agent (int): 智能体数量
            n_thread (int): 并行环境线程数
            space (dict): 包含 'act_space' 和 'obs_space' 的空间字典
            mcv: 监控和可视化控制器，可选
            team: 当前队伍编号，可选
        """
        self.n_thread = n_thread
        self.n_agent = n_agent
        self.team = team
        self.act_space = space['act_space']
        self.obs_space = space['obs_space']
        self.ScenarioConfig = GlobalConfig.ScenarioConfig
        self.mcv = mcv
        self.device = GlobalConfig.device

    def interact_with_env(self, team_intel):
        """与环境交互的接口方法，子类必须重写
        
        参数:
            team_intel: 环境返回的队伍级信息
            
        返回:
            算法输出的动作或其他交互结果
            
        抛出:
            NotImplementedError: 子类未重写此方法时抛出
        """
        raise NotImplementedError
