"""
trajectory.py - 轨迹管理与 GAE 计算

实现完整的轨迹管理框架，支持：
1. 轨迹记录与存储（trajectory 类）
2. 轨迹池管理（TrajPoolManager）
3. 批量轨迹管理（BatchTrajManager）
4. GAE (Generalized Advantage Estimation) 优势计算
5. 奖励前推机制（处理智能体死亡时的奖励分配）
"""

# cython: language_level=3
from config import GlobalConfig
import numpy as np
from numpy.core.numeric import indices
from .foundation import AlgorithmConfig
from ALGORITHM.common.traj import TRAJ_BASE
import copy
from UTIL.colorful import *
from UTIL.tensor_ops import __hash__, my_view, np_one_hot, np_repeat_at, np_softmax, scatter_with_nan

class trajectory(TRAJ_BASE):
    """
    单条轨迹记录

    继承自 TRAJ_BASE，增加了：
    - GAE 优势计算
    - 奖励前推（处理死亡智能体的奖励分配）
    - 威胁程度计算
    - 早期终止支持（need_reward_bootstrap）

    属性:
        reference_track_name: 参考轨迹名（用于截断判断）
        need_reward_bootstrap: 是否需要奖励自举
        threat: 威胁程度数组
    """

    def __init__(self, traj_limit, env_id):
        super().__init__(traj_limit, env_id)
        self.reference_track_name = 'value'

    def early_finalize(self):
        """标记轨迹为早期终止（需要奖励自举）"""
        assert not self.readonly_lock   # unfinished traj
        self.need_reward_bootstrap = True

    def set_terminal_obs(self, tobs):
        """设置终止观测（用于 bootstrap 价值估计）"""
        self.tobs = copy.deepcopy(tobs)

    def cut_tail(self):
        """
        裁剪轨迹尾部

        1. 删除预分配的预留空间
        2. 处理奖励自举（如果需要）
        3. 删除无效时间步（基于参考轨迹的 NaN）
        4. 将无效时间步的奖励前推到有效时间步
        5. 如果整条轨迹无效，标记为废弃
        """
        # 删去多余的预留空间
        super().cut_tail()
        TJ = lambda key: getattr(self, key)
        # 进一步地， 根据这个轨迹上的NaN，删除所有无效时间点
        reference_track = getattr(self, self.reference_track_name)
        if self.need_reward_bootstrap:
            assert False, ('it should not go here if everything goes as expected')
            # print('need_reward_bootstrap') 找到最后一个不是nan的位置
            T = np.where(~np.isnan(reference_track.squeeze()))[0][-1]
            self.boot_strap_value = {
                'bootstrap_value':TJ('value').squeeze()[T].copy(), 
            }
            assert not hasattr(self,'tobs')
            self.set_terminal_obs(TJ('g_obs')[T].copy())
            reference_track[T] = np.nan
        # deprecated if nothing in it
        p_invalid = np.isnan(my_view(reference_track, [0, -1])).any(axis=-1)
        p_valid = ~p_invalid
        if p_invalid.all(): #invalid traj
            self.deprecated_flag = True
            return
        # adjust reward position
        reward = TJ('reward')
        for i in reversed(range(self.time_pointer)):
            if p_invalid[i] and i != 0: # invalid, push reward forward
                reward[i-1] += reward[i]; reward[i] = np.nan
        setattr(self, 'reward', reward)
        # clip NaN
        for key in self.key_dict: setattr(self, key, TJ(key)[p_valid])
        # all done
        return

    def reward_push_forward(self, dead_mask):
        """
        奖励前推机制

        当智能体在某时间步死亡时，该时间步的奖励无效。
        将无效时间步的奖励前推到前一个有效时间步。

        支持两种模式：
        - gamma_in_reward_forwarding: 带折扣的前推（乘以 gamma）
        - 普通模式：直接累加

        参数:
            dead_mask: 死亡掩码 [time, n_agent]，True 表示该智能体已死亡
        """
        # self.new_reward = self.reward.copy()
        if AlgorithmConfig.gamma_in_reward_forwarding:
            gamma = AlgorithmConfig.gamma_in_reward_forwarding_value 
            for i in reversed(range(self.time_pointer)):
                if i==0: continue
                self.reward[i-1] += np.where(dead_mask[i], self.reward[i]*gamma, 0)      # if dead_mask[i]==True, this frame is invalid, move reward forward, set self.reward[i] to 0
                self.reward[i]    = np.where(dead_mask[i], 0, self.reward[i])      # if dead_mask[i]==True, this frame is invalid, move reward forward, set self.reward[i] to 0

        else:
            for i in reversed(range(self.time_pointer)):
                if i==0: continue
                self.reward[i-1] += np.where(dead_mask[i], self.reward[i], 0)      # if dead_mask[i]==True, this frame is invalid, move reward forward, set self.reward[i] to 0
                self.reward[i]    = np.where(dead_mask[i], 0, self.reward[i])      # if dead_mask[i]==True, this frame is invalid, move reward forward, set self.reward[i] to 0
        return


    # new finalize
    def finalize(self):
        """
        轨迹最终化

        处理流程：
        1. 锁定只读
        2. 计算死亡掩码
        3. 执行奖励前推
        4. 计算威胁程度（距离死亡的步数）
        5. 使用 GAE 计算 return

        GAE 参数：
        - gamma: 折扣因子
        - tau: GAE lambda 参数
        """
        self.readonly_lock = True
        assert not self.deprecated_flag
        TJ = lambda key: getattr(self, key) 
        assert not np.isnan(TJ('reward')).any()
        # deadmask
        tmp = np.isnan(my_view(self.obs, [0,0,-1]))
        dead_mask = tmp.all(-1)
        # if (True): # check if the mask is correct
        #     dead_mask_self = np.isnan(my_view(self.obs, [0,0,-1])[:,:,0])
        #     assert (dead_mask==dead_mask_self).all()
        # dead_mask2 = tmp.any(-1)
        # assert (dead_mask==dead_mask2).all()
        self.reward_push_forward(dead_mask) # push terminal reward forward 38 42 54
        threat = np.zeros(shape=dead_mask.shape) - 1
        assert dead_mask.shape[0] == self.time_pointer
        for i in reversed(range(self.time_pointer)):
            # threat[:(i+1)] 不包含threat[(i+1)]
            if i+1 < self.time_pointer:
                threat[:(i+1)] += (~(dead_mask[i+1]&dead_mask[i])).astype(int)
            elif i+1 == self.time_pointer:
                threat[:] += (~dead_mask[i]).astype(int)

        SAFE_LIMIT = 11
        threat = np.clip(threat, -1, SAFE_LIMIT)
        setattr(self, 'threat', np.expand_dims(threat, -1))

        # ! Use GAE to calculate return
        self.gae_finalize_return(reward_key='reward', value_key='value', new_return_name='return')
        return

    def gae_finalize_return(self, reward_key, value_key, new_return_name):
        """
        GAE (Generalized Advantage Estimation) 优势计算

        使用 GAE(lambda) 方法计算优势函数和 return：
        delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
        A_t = delta_t + gamma * lambda * A_{t+1}
        return_t = A_t + V(s_t)

        参数:
            reward_key: 奖励数据键名
            value_key: 价值估计键名
            new_return_name: 计算结果存储键名
        """
        # ------- gae parameters -------
        gamma = AlgorithmConfig.gamma 
        tau = AlgorithmConfig.tau
        # ------- -------------- -------
        rewards = getattr(self, reward_key)
        value = getattr(self, value_key)
        length = rewards.shape[0]
        assert rewards.shape[0]==value.shape[0]
        # if dimension not aligned
        if rewards.ndim == value.ndim-1: rewards = np.expand_dims(rewards, -1)
        # initalize two more tracks
        setattr(self, new_return_name, np.zeros_like(value))
        self.key_dict.append(new_return_name)

        returns = getattr(self, new_return_name)
        boot_strap = 0 if not self.need_reward_bootstrap else self.boot_strap_value['bootstrap_'+value_key]

        for step in reversed(range(length)):
            if step==(length-1): # 最后一帧
                value_preds_delta = rewards[step] + gamma * boot_strap      - value[step]
                gae = value_preds_delta
            else:
                value_preds_delta = rewards[step] + gamma * value[step + 1] - value[step]
                gae = value_preds_delta + gamma * tau * gae
            returns[step] = gae + value[step]














class TrajPoolManager(object):
    """
    轨迹池管理器

    负责从收集的轨迹池中吸收数据并最终化：
    1. 裁剪每条轨迹的尾部
    2. 过滤废弃轨迹
    3. 最终化有效轨迹（GAE 计算）
    """
    def __init__(self):
        self.cnt = 0

    def absorb_finalize_pool(self, pool):
        """
        吸收并最终化轨迹池

        参数:
            pool: 原始轨迹列表

        返回:
            task: 训练任务列表
            pool: 最终化后的有效轨迹列表
        """
        for traj_handle in pool:
            traj_handle.cut_tail()
        pool = list(filter(lambda traj: not traj.deprecated_flag, pool))
        for traj_handle in pool: traj_handle.finalize()
        self.cnt += 1
        task = ['train']
        return task, pool













'''
    轨迹池管理
'''

class TrajManagerBase(object):
    """
    轨迹管理器基类

    管理多条并行轨迹的生命周期：
    - 为每个环境维护一条活动轨迹
    - 在轨迹结束时将其移入轨迹池
    - 支持键值完整性检查

    属性:
        n_env: 并行环境数
        traj_limit: 轨迹最大长度
        live_trajs: 活动轨迹列表
        traj_pool: 已完成轨迹池
        registered_keys: 已注册的轨迹键名
    """
    def __init__(self, n_env, traj_limit):
        self.n_env = n_env
        self.traj_limit = traj_limit
        self.update_cnt = 0
        self.traj_pool = []
        self.registered_keys = []
        self.live_trajs = [trajectory(self.traj_limit, env_id=i) for i in range(self.n_env)]
        self.live_traj_frame = [0 for _ in range(self.n_env)]
        self._traj_lock_buf = None
        self.patience = 1000
        pass
    
    def __check_integraty(self, traj_frag):
        """
        检查轨迹片段完整性

        验证所有已注册的键在后续帧中持续存在。
        """
        if self.patience < 0: 
            return # stop wasting time checking this
        self.patience -= 1
        for key in traj_frag:
            if key not in self.registered_keys and (not key.startswith('_')):
                self.registered_keys.append(key)
        for key in self.registered_keys:
            assert key in traj_frag, ('this key sometimes disappears from the traj_frag:', key)

    def batch_update(self, traj_frag):
        """
        批量更新所有活动轨迹

        处理流程：
        1. 提取 done/skip/tobs 标志
        2. 将数据馈送到各活动轨迹
        3. 标记已完成的轨迹并移入轨迹池

        参数:
            traj_frag: 轨迹片段字典
        """
        self.__check_integraty(traj_frag)
        done = traj_frag['_DONE_']; traj_frag.pop('_DONE_') # done flag
        skip = traj_frag['_SKIP_']; traj_frag.pop('_SKIP_') # skip/frozen flag
        tobs = traj_frag['_TOBS_']; traj_frag.pop('_TOBS_') # terminal obs
        # single bool to list bool
        if isinstance(done, bool): done = [done for i in range(self.n_env)]
        if isinstance(skip, bool): skip = [skip for i in range(self.n_env)]
        n_active = sum(~skip)
        # feed
        cnt = 0
        for env_i in range(self.n_env):
            if skip[env_i]: continue
            # otherwise
            frag_index = cnt; cnt += 1
            env_index = env_i
            traj_handle = self.live_trajs[env_index]
            for key in traj_frag:
                self.traj_remember(traj_handle, key=key, content=traj_frag[key],frag_index=frag_index, n_active=n_active)
            self.live_traj_frame[env_index] += 1
            traj_handle.time_shift()
            if done[env_i]:
                assert tobs[env_i] is not None # get the final obs
                traj_handle.set_terminal_obs(tobs[env_i])
                self.traj_pool.append(traj_handle)
                self.live_trajs[env_index] = trajectory(self.traj_limit, env_id=env_index)
                self.live_traj_frame[env_index] = 0

    def traj_remember(self, traj, key, content, frag_index, n_active):
        """
        将数据存入轨迹

        支持字典类型数据递归展开（如 obs>entity 等子键）。

        参数:
            traj: 目标轨迹对象
            key: 数据键名
            content: 数据内容
            frag_index: 片段索引
            n_active: 活跃环境数
        """
        if content is None: traj.remember(key, None)
        elif isinstance(content, dict):
            for sub_key in content: 
                self.traj_remember(traj, "".join((key , ">" , sub_key)), content=content[sub_key], frag_index=frag_index, n_active=n_active)
        else:
            assert n_active == len(content), ('length error')
            traj.remember(key, content[frag_index]) # *


class BatchTrajManager(TrajManagerBase):
    """
    批量轨迹管理器

    继承 TrajManagerBase，增加了：
    - 延迟提交（lock/unlock 机制）
    - 训练触发（积累足够轨迹后调用 trainer）
    - 轨迹池清空

    属性:
        trainer_hook: 训练回调函数
        train_traj_needed: 触发训练所需的轨迹数
        pool_manager: 轨迹池管理器
    """
    def __init__(self, n_env, traj_limit, trainer_hook):
        super().__init__(n_env, traj_limit)
        self.trainer_hook = trainer_hook
        self.traj_limit = traj_limit
        self.train_traj_needed = AlgorithmConfig.train_traj_needed
        self.pool_manager = TrajPoolManager()

    def update(self, traj_frag, index):
        """
        更新指定索引的轨迹

        参数:
            traj_frag: 轨迹片段
            index: 要更新的环境索引列表
        """
        assert traj_frag is not None
        for j, env_i in enumerate(index):
            traj_handle = self.live_trajs[env_i]
            for key in traj_frag:
                if traj_frag[key] is None:
                    assert False, key
                if isinstance(traj_frag[key], dict):  # 如果是二重字典，特殊处理
                    for sub_key in traj_frag[key]:
                        content = traj_frag[key][sub_key][j]
                        traj_handle.remember(key + ">" + sub_key, content)
                else:
                    content = traj_frag[key][j]
                    traj_handle.remember(key, content)
            self.live_traj_frame[env_i] += 1
            traj_handle.time_shift()
        return

    # 函数入口
    def feed_traj_framedata(self, traj_frag, require_hook=False):
        """
        馈入轨迹帧数据（主入口）

        两种模式：
        1. require_hook=False: 完整帧数据，直接批量更新
        2. require_hook=True: 不完整帧（缺少 reward/done），
           锁定等待后续数据到达后合并

        参数:
            traj_frag: 轨迹帧数据
            require_hook: 是否需要延迟提交

        返回:
            如果 require_hook=True，返回 unlock_fn 回调
        """
        # an unlock hook must be executed before new trajectory feed in
        assert self._traj_lock_buf is None
        if require_hook: 
            # the traj_frag is not intact, lock up traj_frag, wait for more
            assert '_SKIP_' in traj_frag
            assert '_DONE_' not in traj_frag
            assert 'reward' not in traj_frag
            self._traj_lock_buf = traj_frag
            return self.unlock_fn
        else:
            assert '_DONE_' in traj_frag
            assert '_SKIP_' in traj_frag
            self.batch_update(traj_frag=traj_frag)
            return

        
    def clear_traj_pool(self):
        """
        清空轨迹池（不触发训练）

        在不需要训练时清空旧轨迹，释放内存。
        """
        print('do update %d'%self.update_cnt)
        _, self.traj_pool = self.pool_manager.absorb_finalize_pool(pool=self.traj_pool)
        self.traj_pool = []
        # self.update_cnt += 1
        # assert ppo_update_cnt == self.update_cnt
        return self.update_cnt

        
    def train_and_clear_traj_pool(self):
        """
        训练并清空轨迹池

        1. 最终化所有轨迹
        2. 调用 trainer 进行 PPO 训练
        3. 清空轨迹池
        4. 更新计数
        """
        print('do update %d'%self.update_cnt)

        current_task_l, self.traj_pool = self.pool_manager.absorb_finalize_pool(pool=self.traj_pool)
        for current_task in current_task_l:
            ppo_update_cnt = self.trainer_hook(self.traj_pool, current_task)

        self.traj_pool = []
        self.update_cnt += 1
        # assert ppo_update_cnt == self.update_cnt
        return self.update_cnt

    def can_exec_training(self):
        """检查是否达到训练所需的轨迹数量"""
        if len(self.traj_pool) >= self.train_traj_needed:  return True
        else:  return False
 
    def unlock_fn(self, traj_frag):
        """
        解锁回调：合并延迟提交的数据

        当 reward/done 数据到达后，合并到之前锁定的轨迹片段中，
        然后执行批量更新。
        """
        assert self._traj_lock_buf is not None
        traj_frag.update(self._traj_lock_buf)
        self._traj_lock_buf = None
        assert '_DONE_' in traj_frag
        assert '_SKIP_' in traj_frag
        self.batch_update(traj_frag=traj_frag)


