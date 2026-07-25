"""
轨迹与 GAE 计算模块
定义 trajectory（轨迹类，含 GAE 计算）和 TrajManagerBase/BatchTrajManager（轨迹管理器）。
提供强化学习中的轨迹存储、GAE（广义优势估计）计算和批处理管理功能。
"""
# cython: language_level=3
import numpy as np
from ALGORITHM.common.traj import TRAJ_BASE
import copy
from UTIL.colorful import *
from UTIL.tensor_ops import my_view, repeat_at, gather_righthand

class trajectory(TRAJ_BASE):
    """轨迹类（含 GAE 计算）
    
    继承自 TRAJ_BASE，增加死智能体掩码处理、奖励前推、
    威胁度计算和 GAE（广义优势估计）回报计算。
    
    关键属性:
        agent_alive_reference (str): 智能体存活状态的数据键名
        alg_cfg: 算法配置对象（含 gamma、tau 等 GAE 参数）
        need_reward_bootstrap (bool): 是否需要奖励引导
    """
    dead_mask_check = True  # confirm mask ok
    def __init__(self, traj_limit, env_id, alg_cfg):
        """初始化轨迹类
        
        参数:
            traj_limit (int): 轨迹长度上限
            env_id (int): 环境 ID
            alg_cfg: 算法配置对象
        """
        super().__init__(traj_limit, env_id)
        self.agent_alive_reference = 'alive'
        self.alg_cfg = alg_cfg

    def early_finalize(self):
        """提前结束轨迹（当 episode 未自然结束时调用）"""
        assert not self.readonly_lock   # unfinished traj
        self.need_reward_bootstrap = True

    def set_terminal_obs(self, tobs):
        """设置终止观测
        
        参数:
            tobs: 终止时刻的观测数据
        """
        self.tobs = copy.deepcopy(tobs)

    def cut_tail(self):
        """裁剪轨迹尾部
        
        在父类裁剪基础上，根据智能体存活状态删除无效时间点。
        如果智能体全部死亡，将轨迹标记为废弃。
        对无效时间点，将奖励向前推移。
        """
        # 删去多余的预留空间
        super().cut_tail()
        TJ = lambda key: getattr(self, key)
        # 进一步地， 根据这个轨迹上的NaN，删除所有无效时间点
        agent_alive = getattr(self, self.agent_alive_reference)
        assert len(agent_alive.shape) == 2, "shoud be 2D (time, agent)/dead_or_alive"
        if self.need_reward_bootstrap:
            assert False, ('it should not go here if everything goes as expected')
        # deprecated if nothing in it
        p_valid = agent_alive.any(axis=-1)
        p_invalid = ~p_valid
        is_fully_valid_traj = (p_valid[-1] == True)
        # assert p_valid[-1] == True, 如果有三只队伍，很有可能出现一只队伍全体阵亡，但游戏仍未结束的情况
        if p_invalid.all(): #invalid traj
            self.deprecated_flag = True
            return
        if not is_fully_valid_traj:
            # adjust reward position if not fully valid
            reward = TJ('reward')
            for i in reversed(range(self.time_pointer)):
                if p_invalid[i] and i != 0: # invalid, push reward forward
                    reward[i-1] += reward[i]; reward[i] = np.nan
            setattr(self, 'reward', reward)
        # clip NaN
        for key in self.key_dict: setattr(self, key, TJ(key)[p_valid])
        if not is_fully_valid_traj:
            # reset time pointer
            self.time_pointer = p_valid.sum()
        # all done
        return

    def reward_push_forward(self, dead_mask):
        """将死亡时间点的奖励向前推移
        
        当智能体在某个时间点死亡时，该时间点的奖励需要被推移到前一个时间点。
        支持是否使用 gamma 折现。
        
        参数:
            dead_mask: 死亡掩码，形状 (time, agent)，True 表示该时间点已死亡
        """
        if self.alg_cfg.gamma_in_reward_forwarding:
            gamma = self.alg_cfg.gamma_in_reward_forwarding_value 
            # 从后向前遍历，将死亡帧的奖励乘以 gamma 后加到前一帧
            for i in reversed(range(self.time_pointer)):
                if i==0: continue
                self.reward[i-1] += np.where(dead_mask[i], self.reward[i]*gamma, 0)
                self.reward[i]    = np.where(dead_mask[i], 0, self.reward[i])
        else:
            # 不带 gamma 折现的奖励推移
            for i in reversed(range(self.time_pointer)):
                if i==0: continue
                self.reward[i-1] += np.where(dead_mask[i], self.reward[i], 0)
                self.reward[i]    = np.where(dead_mask[i], 0, self.reward[i])
        return


    # new finalize
    def finalize(self):
        """轨迹最终化处理
        
        1. 计算死亡掩码并前推奖励
        2. 计算威胁度（threat）
        3. 使用 GAE 计算回报（return）
        """
        self.readonly_lock = True
        assert not self.deprecated_flag
        TJ = lambda key: getattr(self, key) 
        assert not np.isnan(TJ('reward')).any()
        # deadmask
        agent_alive = getattr(self, self.agent_alive_reference)
        dead_mask = ~agent_alive

        if trajectory.dead_mask_check:
            trajectory.dead_mask_check = False
            if not dead_mask.any(): 
                assert False, "Are you sure agents cannot die? If so, delete this check."

        self.reward_push_forward(dead_mask) # push terminal reward forward 38 42 54
        # 计算威胁度：从后向前累加，表示距离全部死亡还有多少步
        threat = np.zeros(shape=dead_mask.shape) - 1
        assert dead_mask.shape[0] == self.time_pointer
        for i in reversed(range(self.time_pointer)):
            if i+1 < self.time_pointer:
                threat[:(i+1)] += (~(dead_mask[i+1]&dead_mask[i])).astype(int)
            elif i+1 == self.time_pointer:
                threat[:] += (~dead_mask[i]).astype(int)

        SAFE_LIMIT = 8
        threat = np.clip(threat, -1, SAFE_LIMIT)
        setattr(self, 'threat', np.expand_dims(threat, -1))

        # ! Use GAE to calculate return
        if self.alg_cfg.use_policy_resonance and self.alg_cfg.policy_resonance_method == 'level':
            self.gae_finalize_return_pr(reward_key='reward', value_key='BAL_value_all_level', new_return_name='BAL_return_all_level')
        else:
            self.gae_finalize_return(reward_key='reward', value_key='value', new_return_name='return')
        return

    def gae_finalize_return(self, reward_key, value_key, new_return_name):
        """使用 GAE（广义优势估计）计算回报
        
        标准 GAE 实现，使用 gamma（折现因子）和 tau（GAE lambda 参数）。
        
        参数:
            reward_key (str): 奖励数据的键名
            value_key (str): 价值函数估计值的键名
            new_return_name (str): 回报数据的键名
        """
        # ------- gae parameters -------
        gamma = self.alg_cfg.gamma 
        tau = self.alg_cfg.tau
        # ------- -------------- -------
        rewards = getattr(self, reward_key)
        value = getattr(self, value_key)
        # ------- -------------- -------
        length = rewards.shape[0]
        assert rewards.shape[0]==value.shape[0]
        # if dimension not aligned
        if rewards.ndim == value.ndim-1: rewards = np.expand_dims(rewards, -1)
        # initalize two more tracks
        setattr(self, new_return_name, np.zeros_like(value))
        self.key_dict.append(new_return_name)
        # ------- -------------- -------
        returns = getattr(self, new_return_name)
        boot_strap = 0 if not self.need_reward_bootstrap else self.boot_strap_value['bootstrap_'+value_key]

        # 从后向前递推计算 GAE
        for step in reversed(range(length)):
            if step==(length-1): # 最后一帧
                value_preds_delta = rewards[step] + gamma * boot_strap      - value[step]
                gae = value_preds_delta
            else:
                value_preds_delta = rewards[step] + gamma * value[step + 1] - value[step]
                gae = value_preds_delta + gamma * tau * gae
            returns[step] = gae + value[step]

    def gae_finalize_return_pr(self, reward_key, value_key, new_return_name):
        """使用 GAE 计算策略共振（Policy Resonance）的回报
        
        针对策略共振（多层级值函数）场景的 GAE 实现。
        将奖励扩展到多个精度级别，与多层级价值估计对齐。
        
        参数:
            reward_key (str): 奖励数据的键名
            value_key (str): 多层级价值函数估计值的键名
            new_return_name (str): 回报数据的键名
        """
        # ------- gae parameters -------
        gamma = self.alg_cfg.gamma 
        tau = self.alg_cfg.tau
        # ------- -------------- -------
        BAL_value_all_level = copy.deepcopy(getattr(self, value_key))
        # reshape to (batch, agent*distribution_precision, 1)
        value = my_view(BAL_value_all_level, [0, -1, 1])
        # ------- ------- reshape reward ------- -------
        rewards_cp = copy.deepcopy(getattr(self, reward_key))
        # if dimension not aligned
        if rewards_cp.ndim == value.ndim-1: rewards_cp = np.expand_dims(rewards_cp, -1)
        assert rewards_cp.shape[-1] == 1
        n_agent = rewards_cp.shape[-2]
        assert BAL_value_all_level.shape[-2] == n_agent
        assert BAL_value_all_level.shape[-1] == self.alg_cfg.distribution_precision
        rewards_cp = repeat_at(rewards_cp.squeeze(-1), -1, self.alg_cfg.distribution_precision)
        rewards_cp = my_view(rewards_cp, [0, -1, 1])
        # ------- -------------- -------
        length = rewards_cp.shape[0]
        assert rewards_cp.shape[0]==value.shape[0]
        # ------- -------------- -------
        returns = np.zeros_like(value)
        boot_strap = 0 if not self.need_reward_bootstrap else self.boot_strap_value['bootstrap_'+value_key]
        for step in reversed(range(length)):
            if step==(length-1): # 最后一帧
                value_preds_delta = rewards_cp[step] + gamma * boot_strap      - value[step]
                gae = value_preds_delta
            else:
                value_preds_delta = rewards_cp[step] + gamma * value[step + 1] - value[step]
                gae = value_preds_delta + gamma * tau * gae
            returns[step] = gae + value[step]
        # ------- -------------- -------
        returns = my_view(returns, [0, n_agent, self.alg_cfg.distribution_precision])   # BAL_return_all_level
        setattr(self, new_return_name, returns)
        self.key_dict.append(new_return_name)

        
        def select_value_level(BAL_all_level, randl):
            n_agent = BAL_all_level.shape[1]
            tmp_index = np.expand_dims(repeat_at(randl, -1, n_agent), -1)

            return gather_righthand(src=BAL_all_level, index=tmp_index, check=False)

        self.value_selected = select_value_level(BAL_all_level=self.BAL_value_all_level, randl=self.randl)
        self.return_selected = select_value_level(BAL_all_level=self.BAL_return_all_level, randl=self.randl)


'''
    轨迹池管理
'''

class TrajManagerBase(object):
    """轨迹管理器基类
    
    管理多个环境的实时轨迹（live_trajs）和已完成轨迹池（traj_pool）。
    负责轨迹数据的写入、时间推进和完成轨迹的收集。
    
    关键属性:
        n_env (int): 环境数量
        traj_limit (int): 轨迹长度上限
        update_cnt (int): 更新计数器
        traj_pool (list): 已完成的轨迹列表
        live_trajs (list): 活跃的轨迹对象列表
        registered_keys (list): 已注册的数据键列表
    """
    def __init__(self, n_env, traj_limit, alg_cfg):
        """初始化轨迹管理器基类
        
        参数:
            n_env (int): 环境数量
            traj_limit (int): 轨迹长度上限
            alg_cfg: 算法配置对象
        """
        self.alg_cfg = alg_cfg
        self.n_env = n_env
        self.traj_limit = traj_limit
        self.update_cnt = 0
        self.traj_pool = []
        self.registered_keys = []
        self.live_trajs = [trajectory(self.traj_limit, env_id=i, alg_cfg=self.alg_cfg) for i in range(self.n_env)]
        self.live_traj_frame = [0 for _ in range(self.n_env)]
        self._traj_lock_buf = None
        self.patience = 1000
        pass
    
    def __check_integraty(self, traj_frag):
        """检查轨迹数据完整性
        
        验证每个轨迹片段是否包含所有已注册的数据键。
        
        参数:
            traj_frag (dict): 轨迹数据片段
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
        """批量更新轨迹数据
        
        将一批帧数据分发到对应的活跃轨迹中。
        处理 done/skip/tobs 标志，完成轨迹后自动放入轨迹池。
        
        参数:
            traj_frag (dict): 包含 '_DONE_', '_SKIP_', '_TOBS_' 等标志的轨迹数据片段
        """
        self.__check_integraty(traj_frag)
        done = traj_frag['_DONE_']; traj_frag.pop('_DONE_') # done flag
        skip = traj_frag['_SKIP_']; traj_frag.pop('_SKIP_') # skip/frozen flag
        tobs = traj_frag['_TOBS_']; traj_frag.pop('_TOBS_') # terminal obs
        # single bool to list bool
        if isinstance(done, bool): done = [done for _ in range(self.n_env)]
        if isinstance(skip, bool): skip = [skip for _ in range(self.n_env)]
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
                self.live_trajs[env_index] = trajectory(self.traj_limit, env_id=env_index, alg_cfg=self.alg_cfg)
                self.live_traj_frame[env_index] = 0

    def traj_remember(self, traj, key, content, frag_index, n_active):
        """向轨迹中记录数据
        
        支持嵌套键（使用 > 分隔），递归处理字典类型的内容。
        
        参数:
            traj: 目标轨迹对象
            key (str): 数据键名
            content: 数据内容
            frag_index (int): 片段索引
            n_active (int): 活跃环境数
        """
        if content is None: traj.remember(key, None)
        elif isinstance(content, dict):
            for sub_key in content: 
                self.traj_remember(traj, "".join((key , ">" , sub_key)), content=content[sub_key], frag_index=frag_index, n_active=n_active)
        else:
            assert n_active == len(content), ('length error')
            traj.remember(key, content[frag_index]) # *


class BatchTrajManager(TrajManagerBase):
    """批量轨迹管理器
    
    继承自 TrajManagerBase，提供轨迹投喂和批量训练接口。
    
    关键属性:
        trainer_hook: 训练回调函数
    """
    def __init__(self, n_env, traj_limit, trainer_hook, alg_cfg):
        """初始化批量轨迹管理器
        
        参数:
            n_env (int): 环境数量
            traj_limit (int): 轨迹长度上限
            trainer_hook: 训练回调函数（接收轨迹池和训练标志）
            alg_cfg: 算法配置对象
        """
        super().__init__(n_env, traj_limit, alg_cfg)
        self.trainer_hook = trainer_hook
        self.traj_limit = traj_limit

    # 函数入口
    def feed_traj(self, traj_frag, require_hook=False):
        """投喂轨迹数据
        
        将一帧轨迹数据送入管理器进行批量更新。
        
        参数:
            traj_frag (dict): 轨迹数据片段
            require_hook (bool): 是否需要钩子（已不支持）
        """
        if require_hook:  raise ModuleNotFoundError("not supported anymore")
        assert self._traj_lock_buf is None
        assert '_DONE_' in traj_frag
        assert '_SKIP_' in traj_frag
        self.batch_update(traj_frag=traj_frag)  # call parent's batch_update()
        return

    def train_and_clear_traj_pool(self):
        """执行训练并清空轨迹池
        
        对轨迹池中的所有轨迹进行裁剪和最终化处理，
        然后调用训练回调函数执行训练。
        
        返回:
            int: 更新后的计数器值
        """
        print('do update %d'%self.update_cnt)
        for traj_handle in self.traj_pool:
            traj_handle.cut_tail()
        self.traj_pool = list(filter(lambda traj: not traj.deprecated_flag, self.traj_pool))
        for traj_handle in self.traj_pool: traj_handle.finalize()
        self.trainer_hook(self.traj_pool, 'train')
        self.traj_pool = []
        self.update_cnt += 1
        return self.update_cnt

    def can_exec_training(self):
        """判断是否可以执行训练
        
        检查轨迹池中的轨迹数量是否达到训练所需的最小数量。
        
        返回:
            bool: 是否可以执行训练
        """
        num_traj_needed = self.alg_cfg.train_traj_needed
        if len(self.traj_pool) >= num_traj_needed:  
            return True
        else:  
            return False
 
