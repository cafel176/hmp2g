"""
模块名: shm_env
用途: 共享内存环境管理器，用于多进程并行的环境步进（step）。
说明: 通过 SuperPool（进程池）在每个子进程中实例化环境对象，
      实现多环境并行执行。EnvAutoReset 类负责自动重置结束的回合，
      SuperpoolEnv 类提供类似 Gym VectorEnv 的接口。
      相比 Ray，此方案速度更快。
"""

import numpy as np
import time
from MISSION.env_router import make_env_function
from UTIL.colorful import print亮红

# 进程池使用说明：
# SuperPool.add_target: 在每个进程中初始化指定类的对象
#     示例：
#     self.SuperPool.add_target(name='env', lam=EnvAutoReset, args_list=env_args_dict_list)
# SuperPool.exec_target: 在每个进程中调用对象的方法
#     示例：
#     self.SuperPool.exec_target(name='env', dowhat='step', args_list=actions)
#     self.SuperPool.exec_target(name='env', dowhat='reset')

class EnvAutoReset(object):
    """
    自动重置的环境包装器（在子进程中执行）。
    
    包装原始 Gym 环境，提供自动重置功能：
    当 step 返回 done=True 时，自动重置环境并将终止帧放入 info 中。
    支持冷启动缓存和 NaN 动作跳过机制。
    
    关键属性:
        _env: 原始环境对象
        _cold_start: 是否为首次启动
        _suffer_reset: 是否已执行过重置
        _step_cache: 上一步的返回缓存
        _reset_cache: 重置结果的缓存
    """
    def __init__(self, env_args_dict):
        """
        初始化自动重置环境包装器。
        
        参数:
            env_args_dict: 环境参数字典，包含 env_name, proc_index 等
        """
        env_name = env_args_dict['env_name']
        proc_index = env_args_dict['proc_index']
        env_init_fn = make_env_function(env_name=env_name, rank=proc_index)
        self._env = env_init_fn()  # 最终初始化环境
        self._cold_start = True
        self._suffer_reset = False
        self.observation_space = self._env.observation_space
        self.action_space = self._env.action_space
        self._step_cache = None
        self._reset_cache = None

    def step(self, act):
        """
        执行一步环境。
        
        如果动作包含 NaN，则视为跳过命令，返回上一步的缓存结果。
        如果环境终止，自动重置并保存终止观测到 info 中。
        
        参数:
            act: 动作
            
        返回:
            (ob, reward, done, info) 元组
        """
        if np.isnan(act).any():  
            # 若动作包含 NaN，视为跳过命令，返回缓存
            assert self._suffer_reset
            assert self._step_cache is not None
            return self._step_cache
        
        ob, reward, done, info = self._env.step(act)

        if isinstance(ob, list): 
            print('[shm_env.py] Warning, ob is list, which is low efficient')
            ob = np.array(ob, dtype=object)
        
        if np.any(done):
            # (1) 将终止帧的观测保存到 info 中
            if info is None:
                info = {'obs-echo':ob}
            else:
                assert isinstance(info, dict), ('[shm_env.py] Info must be a python dictionary')
                info.update({'obs-echo': ob.copy()})

            # (2) 自动重置环境
            ob = self._reset_cache = self._real_reset()

            # (3) 某些环境（如星际争霸）在 reset 时返回 (ob, info) 元组
            if isinstance(ob, tuple):
                ob, info_reset = ob
                info = self.dict_update(info, info_reset)
        else:
            self._suffer_reset = False
            self._reset_cache = None
            
        # 缓存当前结果，用于处理意外暂停
        self._step_cache = [ob, reward, done, info]
        return (ob, reward, done, info)

    def dict_update(self, info, info_reset):
        """
        合并两个 info 字典，避免键名冲突。
        
        参数:
            info: 原始 info 字典
            info_reset: 重置时返回的 info 字典
        """
        for key in info_reset:
            if key in info: info[key+'-echo'] = info.pop(key)
        info.update(info_reset)
        return info

    def reset(self):
        """
        重置环境。
        如果是首次启动则直接重置；如果已执行过重置则返回缓存。
        """
        if self._cold_start:
            self._cold_start = False
            return self._real_reset()
        elif self._suffer_reset:
            assert self._reset_cache is not None
            return self._reset_cache
        else:
            print('[shm_env.py] We do not recommand resetting manually.')
            return self._real_reset()

    def _real_reset(self):
        """实际执行环境重置"""
        self._suffer_reset = True
        return self._env.reset()

    def sleep(self):
        """让环境进入休眠"""
        return self._env.sleep()

    def render(self):
        """渲染环境"""
        return self._env.render()

    def close(self):
        """关闭环境"""
        return None

    def get_act_space(self):
        """获取动作空间"""
        return self.action_space

    def get_obs_space(self):
        """获取观测空间"""
        return self.observation_space

    def get_act_space_str(self):
        """获取动作空间的字符串表示"""
        return str(self.action_space)

    def get_obs_space_str(self):
        """获取观测空间的字符串表示"""
        return str(self.observation_space)

    def __del__(self):
        """析构时清理环境"""
        if hasattr(self,'env'): 
            del self._env


class SuperpoolEnv(object):
    """
    超级池环境管理器（在主进程中执行）。
    
    通过进程池（SuperPool）管理多个并行的环境实例。
    提供类似 Gym VectorEnv 的 step/reset 接口。
    
    关键属性:
        SuperPool: 进程池对象
        num_envs: 并行环境数量
        env: 环境在进程池中的名称
        observation_space: 观测空间
        action_space: 动作空间
    """
    def __init__(self, process_pool, env_args_dict_list, spaces=None):
        """
        初始化超级池环境管理器。
        
        参数:
            process_pool: 进程池对象
            env_args_dict_list: 环境参数字典列表
            spaces: 可选，预定义的观测/动作空间
        """
        self.SuperPool = process_pool
        self.num_envs = len(env_args_dict_list)
        self.env_name_marker = env_args_dict_list[0][0]['marker']
        self.env = 'env' + self.env_name_marker
        self.SuperPool.add_target(name=self.env, lam=EnvAutoReset, args_list=env_args_dict_list)
        try:
            self.observation_space = self.SuperPool.exec_target(name=self.env, dowhat='get_obs_space')[0]
            self.action_space =      self.SuperPool.exec_target(name=self.env, dowhat='get_act_space')[0]
        except:
            print亮红('[shm_env.py] Gym Space is unable to transfer between processes, using string instead')
            self.observation_space = self.SuperPool.exec_target(name=self.env, dowhat='get_obs_space_str')[0]
            self.action_space =      self.SuperPool.exec_target(name=self.env, dowhat='get_act_space_str')[0]
        return

    def get_space(self):
        """获取观测和动作空间"""
        return {'obs_space': self.observation_space, 'act_space': self.action_space}

    def step(self, actions):
        """
        对所有环境执行一步操作。
        
        参数:
            actions: 动作列表
            
        返回:
            (obs, rewards, dones, infos) 的堆叠数组
        """
        results = self.SuperPool.exec_target(name=self.env, dowhat='step', args_list=actions)
        obs, rews, dones, infos = zip(*results)

        try:
            return np.stack(obs), np.stack(rews), np.stack(dones), np.stack(infos)
        except:
            raise RuntimeError('[shm_env.py] Unaligned obs/reward/done is illegal!', obs, rews, dones)

    def reset(self):
        """
        重置所有环境。
        
        返回:
            堆叠的观测数组，如果环境返回 (ob, info) 则分别返回
        """
        results = self.SuperPool.exec_target(name=self.env, dowhat='reset')
        if isinstance(results[0], tuple):
            obs, infos = zip(*results)
            return np.stack(obs), np.stack(infos)
        else:
            return np.stack(results)
    
    def sleep(self):
        """让所有环境进入休眠"""
        self.SuperPool.exec_target(name=self.env, dowhat='sleep')
